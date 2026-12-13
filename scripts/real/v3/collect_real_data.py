import os
import gc
import csv
import sys
import time
import select
import argparse
import threading
import subprocess
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import numpy as np
import cv2
import qwiic

# On the Jetson Nano, importing the JetBot Robot library normally triggers a full I2C bus scan
# across all addresses, which slows down startup by several seconds. Since the Waveshare MotorHAT
# is always located at address 0x60 (96 in decimal), override qwiic.scan to return it immediately
qwiic.scan = lambda: [96]
from jetbot import Robot


# Command-line arguments to separate clockwise (cw) and anticlockwise (ccw) driving sessions
# into distinct folders. This lets us train on one direction and test generalization on the opposite
# direction, or balance both directions evenly during training
parser = argparse.ArgumentParser(description="Collect 96x96 grayscale sequential BC data on physical JetBot.")
parser.add_argument(
    "--dir",
    type=str,
    default="cw",
    choices=["cw", "ccw"],
    help="Track driving direction: 'cw' (clockwise) or 'ccw' (anticlockwise)."
)
args = parser.parse_args()
TRACK_DIRECTION = args.dir

# 96x96 grayscale images instead of 224x224 RGB because 96 is an exact multiple of 32
# (producing a clean 3x3 final feature map in MobileNetV3) while drastically reducing memory bandwidth
# and inference latency on the Jetson Nano. Grayscale also removes color/white-balance shifts
IMG_SIZE = 96

# Capping max speed at 0.14 keeps the robot controllable through tight S-curves while staying
# comfortably above the DC motors' static friction deadband
MAX_SPEED = 0.14
STEER_SENSITIVITY = 0.55

# Hardware calibration parameters to compensate for physical asymmetry between the two DC motors
LEFT_WHEEL_TRIM = 1
LEFT_START_DELAY = 0.0

# Deadzone prevents tiny analog stick drift near zero, while exponential smoothing filters out
# sudden human thumb jerks so the recorded steering labels form smooth trajectories
STICK_DEADZONE = 0.12
STEER_SMOOTHING = 0.25
THROTTLE_SMOOTHING = 0.25

# Loop frequencies: 30 Hz control gives responsive driving, 20 Hz saving matches our target
# inference rate (50 ms per frame), and 15 Hz browser streaming keeps CPU usage low so saving never jitters
CONTROL_HZ = 30.0
SAVE_HZ = 20.0
HUD_HZ = 15.0
PORT = 8080

# Build output dataset paths relative to this script and named after the driving direction
script_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(script_dir, f"dataset_gray_{TRACK_DIRECTION}")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")

# Differential drive mixer shared between data collection and autonomous evaluation so the
# physical kinematics match 1:1. During forward turns, we boost the outer wheel (1.4x) and
# reduce the inner wheel (0.6x) rather than reversing the inner wheel, preventing the inner tire
# from stalling or scrubbing on the floor, while gently slowing down in sharp corners
def compute_wheel_commands(steer, throttle, speed_limit=MAX_SPEED):
    corner_brake = 1.0 - 0.30 * abs(steer)
    base_v = throttle * speed_limit * corner_brake
    turn_v = steer * STEER_SENSITIVITY * speed_limit

    if base_v > 0.01:
        if turn_v >= 0:
            left_cmd = base_v + 1.4 * turn_v
            right_cmd = base_v - 0.6 * turn_v
        else:
            left_cmd = base_v + 0.6 * turn_v
            right_cmd = base_v - 1.4 * turn_v
    else:
        left_cmd = base_v + turn_v
        right_cmd = base_v - turn_v

    return float(np.clip(left_cmd, -1.0, 1.0)), float(np.clip(right_cmd, -1.0, 1.0))

# Hardware-accelerated CSI camera reader using GStreamer. We lock the exposure time range
# between 5 ms and 33.3 ms (33333333 ns) so the camera sensor never increases shutter time
# in dimly lit room corners, which would otherwise drop the frame rate from 30 FPS to 15 FPS
# and break the fixed 50 ms temporal spacing required by our sequential model
class SimpleGrayCamera:
    def __init__(self, width=IMG_SIZE, height=IMG_SIZE, fps=30):
        self.width = width
        self.height = height
        self.frame_size = width * height

        # nvvidconv resizes and converts NV12 directly to single-channel GRAY8 on the Jetson GPU
        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc",
            'exposuretimerange="5000000 33333333"',
            'gainrange="1 16"',
            'ispdigitalgainrange="1 8"', "!",
            f"video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate={fps}/1", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={width},height={height},format=GRAY8", "!",
            "fdsink", "fd=1"
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.frame_size * 2)

        # Read one initial frame synchronously to verify the camera daemon started properly
        raw = self.proc.stdout.read(self.frame_size)
        if len(raw) != self.frame_size:
            self.stop()
            raise RuntimeError("Camera failed to start. Run: sudo systemctl restart nvargus-daemon")

        self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy()
        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()

    # Background thread continuously drains the pipe so self.frame always holds the newest image
    def _read_loop(self):
        while self.running:
            raw = self.proc.stdout.read(self.frame_size)
            if len(raw) != self.frame_size:
                break
            self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width)).copy()

    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=2)


# Thread-safe shared variables between the background HTTP web server and the main control loop
latest_jpeg = None
jpeg_lock = threading.Lock()

cmd_lock = threading.Lock()
joy_throttle = 0.0
joy_steering = 0.0
joy_boost = False
joy_last_seen = 0.0

recording_on = False
recovery_tag = False
undo_flag = False
new_episode_flag = False

# Embedded HTML/JavaScript dashboard served directly by the JetBot.
# Instead of pairing a Bluetooth controller directly to the Jetson Nano (which often suffers from
# driver drops), we read the gamepad in the PC browser via the HTML5 Gamepad API and send
# lightweight HTTP GET requests over Wi-Fi while viewing the live MJPEG camera stream
WEB_PAGE = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>JetBot 96x96 Grayscale Data Collection ({TRACK_DIRECTION.upper()})</title></head>
<body style="background:#141414;color:#eee;font-family:sans-serif;text-align:center;margin-top:20px;">
  <h3>JetBot 96x96 Grayscale Data Collection — Direction: <span style="color:#00ff78;">{TRACK_DIRECTION.upper()}</span></h3>
  <img src="/stream.mjpg" style="border:2px solid #333;border-radius:6px;"/>
  <div style="margin-top:14px;">
    <button onclick="fetch('/toggle_rec')" style="padding:10px 18px;font-size:14px;font-weight:bold;background:#e53935;color:#fff;border:none;border-radius:5px;cursor:pointer;">
      Start/Pause REC (Gamepad A / R)
    </button>
    <button onclick="fetch('/toggle_recovery')" style="padding:10px 18px;font-size:14px;font-weight:bold;background:#1e88e5;color:#fff;border:none;border-radius:5px;cursor:pointer;margin-left:8px;">
      Recovery Tag (Gamepad Y / C)
    </button>
    <button onclick="fetch('/undo')" style="padding:10px 18px;font-size:14px;font-weight:bold;background:#fb8c00;color:#111;border:none;border-radius:5px;cursor:pointer;margin-left:8px;">
      Undo 1.5s (Gamepad B / Z)
    </button>
  </div>
  <div id="status" style="margin-top:12px;font-size:15px;color:#f0ad4e;">Press any button on your PC gamepad...</div>
  <p style="color:#888;font-size:13px;">Keep track edge near/below dashed yellow line | A: REC | Y: Recovery | B: Undo | Q: Quit</p>
<script>
const DEADZONE = {STICK_DEADZONE};
let busy = false, prevA = false, prevB = false, prevY = false;

function cleanStick(v) {{
  if (Math.abs(v) < DEADZONE) return 0.0;
  return Math.sign(v) * (Math.abs(v) - DEADZONE) / (1.0 - DEADZONE);
}}

window.addEventListener("gamepadconnected", (e) => {{
  const el = document.getElementById("status");
  el.textContent = "Gamepad connected: " + e.gamepad.id;
  el.style.color = "#00ff78";
}});

setInterval(() => {{
  const gp = (navigator.getGamepads ? navigator.getGamepads() : []).find(g => g);
  if (!gp) return;

  const a = gp.buttons[0]?.pressed, b = gp.buttons[1]?.pressed, y = gp.buttons[3]?.pressed;
  if (a && !prevA) fetch("/toggle_rec").catch(() => {{}});
  if (b && !prevB) fetch("/undo").catch(() => {{}});
  if (y && !prevY) fetch("/toggle_recovery").catch(() => {{}});
  prevA = a; prevB = b; prevY = y;

  if (busy) return;
  let steer = cleanStick(gp.axes[0] || 0);
  let throt = -cleanStick(gp.axes[1] || 0);
  if (Math.abs(steer) > 0.80 && Math.abs(throt) < 0.10) throt = 0.0;

  if (gp.buttons[12]?.pressed) throt = 1.0;
  if (gp.buttons[13]?.pressed) throt = -1.0;
  if (gp.buttons[14]?.pressed) steer = -1.0;
  if (gp.buttons[15]?.pressed) steer = 1.0;

  const boost = gp.buttons[2]?.pressed ? 1 : 0;
  busy = true;
  fetch(`/cmd?thr=${{throt.toFixed(3)}}&str=${{steer.toFixed(3)}}&boost=${{boost}}`).finally(() => busy = false);
}}, 33);
</script>
</body>
</html>
""".encode("utf-8")

# Multi-threaded HTTP server so the MJPEG video stream and incoming gamepad commands
# can run concurrently without blocking each other
class ThreadedServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

# Handles browser requests: serves the HTML UI, MJPEG camera stream, and gamepad control endpoints
class WebHandler(BaseHTTPRequestHandler):
    # Suppress standard HTTP request logging so the terminal status line stays clean
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global joy_throttle, joy_steering, joy_boost, joy_last_seen
        global recording_on, recovery_tag, undo_flag, new_episode_flag
        path = urlparse(self.path).path

        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(WEB_PAGE)

        elif path == "/toggle_rec":
            recording_on = not recording_on
            # Every time recording starts or pauses, increment episode_id so sequential training
            # never stitches together non-consecutive frames across pauses
            new_episode_flag = True
            # Temporarily disable Python garbage collection during active recording to eliminate
            # random GC pauses and maintain steady 20 Hz frame timing
            if recording_on:
                gc.disable()
            else:
                gc.enable()
                gc.collect()
            print(f"\nRecording: {'ON' if recording_on else 'PAUSED'}")
            self.send_response(204)
            self.end_headers()

        elif path == "/toggle_recovery":
            recovery_tag = not recovery_tag
            # Start a new episode when switching between nominal and recovery driving
            new_episode_flag = True
            print(f"\nRecovery Tag: {'ON (1)' if recovery_tag else 'OFF (0)'}")
            self.send_response(204)
            self.end_headers()

        elif path == "/undo":
            undo_flag = True
            self.send_response(204)
            self.end_headers()

        elif path == "/cmd":
            qs = parse_qs(urlparse(self.path).query)
            with cmd_lock:
                joy_throttle = float(np.clip(float(qs.get("thr", [0])[0]), -1.0, 1.0))
                joy_steering = float(np.clip(float(qs.get("str", [0])[0]), -1.0, 1.0))
                joy_boost = qs.get("boost", ["0"])[0] == "1"
                # Record timestamp so the robot stops automatically if Wi-Fi connection drops
                joy_last_seen = time.perf_counter()
            self.send_response(204)
            self.end_headers()

        elif path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with jpeg_lock:
                        jpg = latest_jpeg
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1.0 / HUD_HZ)
            except (BrokenPipeError, ConnectionResetError):
                pass

# Episode-aware dataset manager: tracks episode_id and frame_idx so the sequential trainer
# knows which frames belong to continuous driving segments, and supports undoing mistakes
class DatasetSaver:
    CSV_HEADER = [
        "episode_id", "frame_idx", "direction", "image_path",
        "steering", "throttle", "left_speed", "right_speed", "is_recovery"
    ]

    def __init__(self, dataset_dir, images_dir, csv_path, direction):
        self.dataset_dir = dataset_dir
        self.images_dir = images_dir
        self.csv_path = csv_path
        self.direction = direction
        os.makedirs(images_dir, exist_ok=True)

        # Resume from an existing labels.csv if present, continuing from the next episode_id
        self.rows = []
        if os.path.exists(csv_path):
            with open(csv_path, "r", newline="") as f:
                reader = csv.reader(f)
                next(reader, None)
                self.rows = [r for r in reader if r]
        else:
            self.save_csv()

        max_ep = -1
        for r in self.rows:
            if r[0].isdigit():
                max_ep = max(max_ep, int(r[0]))
        self.episode_id = max_ep + 1
        self.frame_idx = 0

    def start_new_episode(self):
        if self.frame_idx > 0:
            self.episode_id += 1
            self.frame_idx = 0

    def save_csv(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.CSV_HEADER)
            writer.writerows(self.rows)

    def add_sample(self, frame_gray, steer, throttle, left_speed, right_speed, is_recovery):
        filename = f"ep{self.episode_id:04d}_f{self.frame_idx:05d}.jpg"
        rel_path = f"images/{filename}"
        # Save JPEG at 95% quality to preserve crisp road-edge gradients with minimal disk footprint
        cv2.imwrite(os.path.join(self.images_dir, filename), frame_gray, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        self.rows.append([
            f"{self.episode_id}",
            f"{self.frame_idx}",
            self.direction,
            rel_path,
            f"{steer:.5f}",
            f"{throttle:.5f}",
            f"{left_speed:.5f}",
            f"{right_speed:.5f}",
            f"{int(is_recovery)}"
        ])
        self.frame_idx += 1

        # Periodically flush CSV rows to disk every 20 frames (1 second)
        if len(self.rows) % 20 == 0:
            self.save_csv()

    # Deletes the last N recorded frames and CSV entries when the driver makes a mistake
    # (such as hitting a wall), then starts a fresh episode so the sequence stays unbroken
    def undo_last(self, count=30):
        removed = 0
        for _ in range(min(count, len(self.rows))):
            row = self.rows.pop()
            img_file = os.path.join(self.dataset_dir, row[3])
            if os.path.exists(img_file):
                os.remove(img_file)
            removed += 1

        self.start_new_episode()
        self.save_csv()
        return removed


# Main real-time control, recording, and web HUD streaming loop
def main():
    global latest_jpeg, recording_on, recovery_tag, undo_flag, new_episode_flag

    saver = DatasetSaver(DATASET_DIR, IMAGES_DIR, CSV_PATH, TRACK_DIRECTION)
    robot = Robot()
    camera = SimpleGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)

    server = ThreadedServer(("0.0.0.0", PORT), WebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"\nGRAYSCALE {IMG_SIZE}x{IMG_SIZE} Mode | Direction: {TRACK_DIRECTION.upper()} | Speed: {MAX_SPEED} | Saving to: {DATASET_DIR} (Samples: {len(saver.rows)})")
    print(f"HUD & Gamepad ready at: (ip of the Jetbot Oled):{PORT}")
    print("Controls: Left Stick = Drive | A / R = REC | Y / C = Recovery Tag | B / Z = Undo | Q = Quit\n")

    # Configure non-blocking raw terminal input (cbreak mode) so single keypresses work over SSH
    # without needing to press Enter
    has_tty = sys.stdin.isatty()
    if has_tty:
        import termios, tty
        old_tty = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    smooth_throttle = 0.0
    smooth_steer = 0.0
    dt = 1.0 / CONTROL_HZ
    save_interval = 1.0 / SAVE_HZ
    hud_interval = 1.0 / HUD_HZ
    last_save = 0.0
    last_hud = 0.0
    last_key = None
    last_key_time = 0.0
    was_moving = False
    left_start_time = None

    try:
        while True:
            t0 = time.perf_counter()
            throttle, steering, boost = 0.0, 0.0, False

            # Watchdog safety timeout: if no gamepad packet arrived in the last 350 ms,
            # automatically zero out commands so the robot stops safely on Wi-Fi lag
            with cmd_lock:
                if (t0 - joy_last_seen) < 0.35:
                    throttle, steering, boost = joy_throttle, joy_steering, joy_boost

            # Non-blocking SSH keyboard fallback controls
            if has_tty and select.select([sys.stdin], [], [], 0.0)[0]:
                last_key = sys.stdin.read(1).lower()
                last_key_time = t0
            if last_key and (t0 - last_key_time) < 0.18:
                if last_key == "i": throttle = 1.0
                elif last_key == "k": throttle = -1.0
                elif last_key == "j": steering = -1.0
                elif last_key == "l": steering = 1.0
                elif last_key == "r":
                    recording_on = not recording_on
                    new_episode_flag = True
                    if recording_on:
                        gc.disable()
                    else:
                        gc.enable()
                        gc.collect()
                    last_key = None
                    print(f"\nRecording: {'ON' if recording_on else 'PAUSED'}")
                elif last_key == "c":
                    recovery_tag = not recovery_tag
                    new_episode_flag = True
                    last_key = None
                    print(f"\nRecovery Tag: {'ON (1)' if recovery_tag else 'OFF (0)'}")
                elif last_key == "z":
                    undo_flag = True
                    last_key = None
                elif last_key == " ":
                    throttle = steering = smooth_throttle = smooth_steer = 0.0
                elif last_key == "q":
                    print("\nQuitting...")
                    break

            if new_episode_flag:
                new_episode_flag = False
                saver.start_new_episode()

            if undo_flag:
                undo_flag = False
                recording_on = False
                gc.enable()
                deleted = saver.undo_last(int(SAVE_HZ * 1.5))
                print(f"\nDeleted last {deleted} samples (PAUSED). Total: {len(saver.rows)}")

            # Square the steering input (preserving sign) for finer sensitivity near center,
            # then apply exponential moving average smoothing to both steering and throttle
            target_steer = float(np.sign(steering) * (abs(steering) ** 2.0))
            smooth_throttle += THROTTLE_SMOOTHING * (throttle - smooth_throttle)
            smooth_steer += STEER_SMOOTHING * (target_steer - smooth_steer)
            if abs(smooth_throttle) < 0.01: smooth_throttle = 0.0
            if abs(smooth_steer) < 0.01: smooth_steer = 0.0

            speed = min(MAX_SPEED * (2.0 if boost else 1.0), 1.0)
            left_cmd, right_cmd = compute_wheel_commands(smooth_steer, smooth_throttle, speed_limit=speed)

            # Optional startup delay for the left motor if one wheel overcomes static friction faster
            if abs(left_cmd) > 1e-4:
                if left_start_time is None:
                    left_start_time = t0
                if (t0 - left_start_time) < LEFT_START_DELAY:
                    left_cmd = 0.0
            else:
                left_start_time = None

            robot.set_motors(left_cmd, right_cmd)

            frame_gray = camera.frame
            moving_forward = smooth_throttle > 0.05

            # If the driver stops moving mid-recording, split into a new episode so the model
            # never learns across stationary gaps
            if recording_on and was_moving and not moving_forward:
                saver.start_new_episode()
            was_moving = moving_forward

            # Save clean grayscale frames and labels at exactly 20 Hz while moving forward
            if frame_gray is not None and recording_on and moving_forward and (t0 - last_save) >= save_interval:
                saver.add_sample(frame_gray, smooth_steer, smooth_throttle, left_cmd, right_cmd, recovery_tag)
                last_save = t0

            # Build and JPEG-encode the browser HUD at 15 Hz so encoding overhead never interferes
            # with the 20 Hz dataset capture loop
            if frame_gray is not None and (t0 - last_hud) >= hud_interval:
                last_hud = t0
                hud_gray = cv2.resize(frame_gray, (288, 288), interpolation=cv2.INTER_NEAREST)
                hud = cv2.cvtColor(hud_gray, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(hud, (0, 0), (288, 50), (20, 20, 20), -1)

                # Dashed yellow horizon guide line to help keep physical camera tilt consistent
                for x in range(0, 288, 16):
                    cv2.line(hud, (x, 62), (x + 8, 62), (0, 220, 255), 1)

                rec_label = " [RECOV]" if recovery_tag else ""
                if recording_on and moving_forward:
                    status = f"96G {TRACK_DIRECTION.upper()}{rec_label} | Ep:{saver.episode_id} N:{len(saver.rows)}"
                    color = (255, 160, 0) if recovery_tag else (60, 60, 255)
                    cv2.circle(hud, (272, 15), 6, color, -1)
                elif recording_on:
                    status = f"WAIT {TRACK_DIRECTION.upper()}{rec_label} | Ep:{saver.episode_id} N:{len(saver.rows)}"
                    color = (0, 200, 255)
                else:
                    status = f"PAUSE {TRACK_DIRECTION.upper()}{rec_label} | Ep:{saver.episode_id} N:{len(saver.rows)}"
                    color = (160, 160, 160)

                cv2.putText(hud, status, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 2)
                telem = f"Str:{smooth_steer:+.2f} Thr:{smooth_throttle:+.2f} L/R:{left_cmd:+.2f}/{right_cmd:+.2f}"
                cv2.putText(hud, telem, (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1)

                # Live steering indicator bar at the bottom of the browser preview
                steer_x = int(144 + smooth_steer * 105)
                cv2.line(hud, (144, 268), (steer_x, 268), (0, 255, 120), 5)
                cv2.circle(hud, (144, 268), 4, (255, 255, 255), -1)

                ok, jpg = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    with jpeg_lock:
                        latest_jpeg = jpg.tobytes()

            flag = "REC" if (recording_on and moving_forward) else ("WAIT" if recording_on else "PAUSE")
            print(f"\r[{flag} | {TRACK_DIRECTION.upper()}] Ep:{saver.episode_id:02d} N:{len(saver.rows):04d} | Str:{smooth_steer:+.2f} | L/R:{left_cmd:+.2f}/{right_cmd:+.2f}   ", end="")

            # Sleep for the remaining time in the 30 Hz control period
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        # Always re-enable GC, restore terminal settings, stop motors/camera, and save CSV on exit
        gc.enable()
        if has_tty:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        robot.stop()
        camera.stop()
        server.shutdown()
        saver.save_csv()
        print(f"Done. Total saved samples in '{DATASET_DIR}': {len(saver.rows)}")


if __name__ == "__main__":
    main()

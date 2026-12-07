import sys
import time
import select
import threading
import subprocess
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import numpy as np
import cv2
import qwiic

# Importing the JetBot Robot library normally scans the entire I2C bus across all addresses,
# adding several seconds to startup. Since the Waveshare MotorHAT is always located at
# address 0x60 (96 in decimal), we override qwiic.scan to return it immediately
qwiic.scan = lambda: [96]
from jetbot import Robot

# Base driving speed is kept low (16%) so the physical robot remains controllable on a compact
# 120x80 cm indoor track while staying above the DC motors' static friction stall threshold
MAX_SPEED = 0.16

# Steering sensitivity is matched to the exact value used during data collection and evaluation
STEER_SENSITIVITY = 0.55

# Deadzone filters out small analog stick drift near zero, while exponential smoothing filters
# abrupt thumb movements to produce smooth trajectories and avoid wheel slip
STICK_DEADZONE = 0.12
STEER_SMOOTHING = 0.25
THROTTLE_SMOOTHING = 0.25

# Running the main control loop at 30 Hz ensures responsive manual steering over Wi-Fi
CONTROL_HZ = 30.0
PORT = 8080


# Hardware-accelerated CSI camera reader using GStreamer.
# Launching gst-launch-1.0 as an external process avoids OpenCV GStreamer build issues on
# Jetson Nano and uses NVIDIA GPU hardware (nvarguscamerasrc and nvvidconv) to capture
# 720p frames and resize them directly to 224x224 BGR
class SimpleCamera:
    def __init__(self, width=224, height=224, fps=30):
        self.width = width
        self.height = height
        # Calculate exact byte size per frame (3 bytes per pixel for BGR color channels)
        self.frame_size = width * height * 3

        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc", "!",
            f"video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate={fps}/1", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={width},height={height},format=BGRx", "!",
            "videoconvert", "!",
            "video/x-raw,format=BGR", "!",
            "fdsink", "fd=1"
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.frame_size * 2)

        # Read one initial frame synchronously to verify the camera daemon initialized properly
        raw = self.proc.stdout.read(self.frame_size)
        if len(raw) != self.frame_size:
            self.stop()
            raise RuntimeError("Camera failed to start. Run: sudo systemctl restart nvargus-daemon")

        self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
        self.running = True
        # Run the pipe reader in a background daemon thread so reading camera frames never blocks
        # the main motor control loop, and terminates automatically on exit
        threading.Thread(target=self._read_loop, daemon=True).start()

    # Continuously drains the GStreamer stdout pipe so self.frame always holds the newest image
    def _read_loop(self):
        while self.running:
            raw = self.proc.stdout.read(self.frame_size)
            if len(raw) != self.frame_size:
                break
            self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    # Cleanly stops the background reader and terminates GStreamer so the CSI camera is released
    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=2)


# Thread-safe shared state between the background HTTP server threads and the main control loop
latest_jpeg = None
jpeg_lock = threading.Lock()

cmd_lock = threading.Lock()
joy_throttle = 0.0
joy_steering = 0.0
joy_boost = False
joy_last_seen = 0.0

# Embedded HTML/JavaScript web interface hosted directly by the JetBot.
# Instead of pairing a Bluetooth gamepad directly to the Jetson Nano (which often suffers from
# driver drops), we read the gamepad in the PC browser via the HTML5 Gamepad API and send
# lightweight HTTP GET requests over Wi-Fi while watching the live MJPEG camera feed
WEB_PAGE = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>JetBot Manual Control</title></head>
<body style="background:#141414;color:#eee;font-family:sans-serif;text-align:center;margin-top:20px;">
  <h3>JetBot Manual Control (224x224 HUD)</h3>
  <img src="/stream.mjpg" style="border:2px solid #333;border-radius:6px;"/>
  <div id="status" style="margin-top:12px;font-size:15px;color:#f0ad4e;">Press any button on your PC gamepad...</div>
  <p style="color:#888;font-size:13px;">Left Stick / D-Pad: Drive | Hold X: 2x Speed | SSH Keys: I/J/K/L | Space: Stop | Q: Quit</p>
<script>
const DEADZONE = {STICK_DEADZONE};
let busy = false;

function cleanStick(v) {{
  if (Math.abs(v) < DEADZONE) return 0.0;
  return Math.sign(v) * (Math.abs(v) - DEADZONE) / (1.0 - DEADZONE);
}}

window.addEventListener("gamepadconnected", (e) => {{
  const el = document.getElementById("status");
  el.textContent = "Gamepad connected: " + e.gamepad.id;
  el.style.color = "#00ff78";
}});

window.addEventListener("gamepaddisconnected", () => {{
  const el = document.getElementById("status");
  el.textContent = "Gamepad disconnected. Press any button to reconnect...";
  el.style.color = "#ff5555";
  fetch("/cmd?thr=0&str=0&boost=0").catch(() => {{}});
}});

setInterval(() => {{
  const gp = (navigator.getGamepads ? navigator.getGamepads() : []).find(g => g);
  if (!gp || busy) return;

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


# Multi-threaded HTTP server so the MJPEG video stream and incoming gamepad requests
# execute concurrently without blocking one another
class ThreadedServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# Handles browser requests: serves the HTML UI, incoming gamepad commands, and MJPEG stream
class WebHandler(BaseHTTPRequestHandler):
    # Suppress default HTTP access logs so the terminal telemetry line stays clean
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global joy_throttle, joy_steering, joy_boost, joy_last_seen
        path = urlparse(self.path).path

        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(WEB_PAGE)

        elif path == "/cmd":
            qs = parse_qs(urlparse(self.path).query)
            with cmd_lock:
                joy_throttle = float(np.clip(float(qs.get("thr", [0])[0]), -1.0, 1.0))
                joy_steering = float(np.clip(float(qs.get("str", [0])[0]), -1.0, 1.0))
                joy_boost = qs.get("boost", ["0"])[0] == "1"
                # Store timestamp so the robot stops safely if Wi-Fi connection drops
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
                    time.sleep(1.0 / CONTROL_HZ)
            except (BrokenPipeError, ConnectionResetError):
                pass


# Main manual teleoperation loop for testing motors, camera alignment, and track grip
def main():
    global latest_jpeg

    robot = Robot()
    camera = SimpleCamera(width=224, height=224, fps=30)

    # Start the HTTP server in a background daemon thread
    server = ThreadedServer(("0.0.0.0", PORT), WebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"\nHUD & Gamepad ready at: http://192.168.1.64:{PORT}")
    print("Controls: PC Gamepad (hold X for 2x speed) OR I/J/K/L keys | Space: Stop | Q: Quit\n")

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
    last_key = None
    last_key_time = 0.0

    try:
        while True:
            t0 = time.perf_counter()
            throttle, steering, boost = 0.0, 0.0, False

            # Watchdog safety check: if no gamepad packet arrived in the last 350 ms,
            # automatically zero out commands so the robot stops safely during Wi-Fi lag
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
                elif last_key == " ":
                    throttle = steering = smooth_throttle = smooth_steer = 0.0
                elif last_key == "q":
                    print("\nQuitting...")
                    break

            # Apply a quadratic response curve (preserving sign) for finer low-angle steering control,
            # followed by exponential moving average filtering to avoid jerky wheel commands
            target_steer = float(np.sign(steering) * (abs(steering) ** 2.0))
            smooth_throttle += THROTTLE_SMOOTHING * (throttle - smooth_throttle)
            smooth_steer += STEER_SMOOTHING * (target_steer - smooth_steer)
            if abs(smooth_throttle) < 0.01: smooth_throttle = 0.0
            if abs(smooth_steer) < 0.01: smooth_steer = 0.0

            # Differential drive kinematics: automatically reduce forward speed in sharp turns
            speed = min(MAX_SPEED * (2.0 if boost else 1.0), 1.0)
            corner_brake = 1.0 - 0.30 * abs(smooth_steer)
            base_v = smooth_throttle * speed * corner_brake
            turn_v = smooth_steer * STEER_SENSITIVITY * speed

            if base_v > 0.01:
                # During forward turns, boost the outer wheel (1.4x) and slow the inner wheel (0.6x)
                # instead of reversing the inner wheel, preventing the inner motor from stalling
                if turn_v >= 0:
                    left_cmd = base_v + 1.4 * turn_v
                    right_cmd = base_v - 0.6 * turn_v
                else:
                    left_cmd = base_v + 0.6 * turn_v
                    right_cmd = base_v - 1.4 * turn_v
            else:
                # During stationary pivot turns or reverse driving, apply symmetric wheel commands
                left_cmd = base_v + turn_v
                right_cmd = base_v - turn_v

            left_cmd = float(np.clip(left_cmd, -1.0, 1.0))
            right_cmd = float(np.clip(right_cmd, -1.0, 1.0))
            robot.set_motors(left_cmd, right_cmd)

            # Upscale camera preview to 336x336, overlay live telemetry HUD, and JPEG-encode for streaming
            boost_tag = " [2X]" if boost else ""
            frame = camera.frame
            if frame is not None:
                hud = cv2.resize(frame, (336, 336), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(hud, (0, 0), (336, 36), (20, 20, 20), -1)
                telem = f"Thr:{smooth_throttle:+.2f} Str:{smooth_steer:+.2f} L/R:{left_cmd:+.2f}/{right_cmd:+.2f}{boost_tag}"
                cv2.putText(hud, telem, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

                # Visual steering bar at the bottom of the browser preview
                steer_x = int(168 + smooth_steer * 120)
                cv2.line(hud, (168, 315), (steer_x, 315), (0, 255, 120), 6)
                cv2.circle(hud, (168, 315), 4, (255, 255, 255), -1)

                ok, jpg = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with jpeg_lock:
                        latest_jpeg = jpg.tobytes()

            print(f"\rThr:{smooth_throttle:+.2f} | Str:{smooth_steer:+.2f} | L/R:{left_cmd:+.2f}/{right_cmd:+.2f}{boost_tag}   ", end="")

            # Sleep for the remaining time in the 30 Hz control period
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        # Always restore terminal settings, stop the motors, release the camera, and shut down the server
        if has_tty:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        robot.stop()
        camera.stop()
        server.shutdown()
        print("Motors stopped and camera released.")


if __name__ == "__main__":
    main()
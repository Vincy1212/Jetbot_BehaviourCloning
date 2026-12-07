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

# Skip slow I2C bus scan on startup (Waveshare MotorHAT is always at address 0x60 = 96)
qwiic.scan = lambda: [96]
from jetbot import Robot

# --- 1. MAIN SETTINGS ---
MAX_SPEED = 0.16            # Base driving speed for the 120x80 cm track
STEER_SENSITIVITY = 0.55    # How sharply the robot turns (matched to data collection & eval)
STICK_DEADZONE = 0.12       # Ignores tiny joystick drift near center
STEER_SMOOTHING = 0.25      # Smooths sudden steering jumps
THROTTLE_SMOOTHING = 0.25   # Smooths acceleration and braking
CONTROL_HZ = 30.0           # Main control loop speed (30 times per second)
PORT = 8080                 # Web browser HUD & gamepad port


# --- 2. CSI CAMERA READER (GSTREAMER) ---
class SimpleCamera:
    def __init__(self, width=224, height=224, fps=30):
        self.width = width
        self.height = height
        self.frame_size = width * height * 3

        # Hardware pipeline: grab 1280x720 from CSI camera and shrink to 224x224 BGR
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

        # Read the first frame to verify the camera is working
        raw = self.proc.stdout.read(self.frame_size)
        if len(raw) != self.frame_size:
            self.stop()
            raise RuntimeError("Camera failed to start. Run: sudo systemctl restart nvargus-daemon")

        self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
        self.running = True
        threading.Thread(target=self._read_loop, daemon=True).start()

    def _read_loop(self):
        # Continuously grab the latest frame in the background
        while self.running:
            raw = self.proc.stdout.read(self.frame_size)
            if len(raw) != self.frame_size:
                break
            self.frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=2)


# --- 3. WEB BROWSER HUD & GAMEPAD BRIDGE ---
latest_jpeg = None
jpeg_lock = threading.Lock()

cmd_lock = threading.Lock()
joy_throttle = 0.0
joy_steering = 0.0
joy_boost = False
joy_last_seen = 0.0

# Simple web page that streams the camera and sends PC USB gamepad inputs to the JetBot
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

  // D-Pad fallback
  if (gp.buttons[12]?.pressed) throt = 1.0;
  if (gp.buttons[13]?.pressed) throt = -1.0;
  if (gp.buttons[14]?.pressed) steer = -1.0;
  if (gp.buttons[15]?.pressed) steer = 1.0;

  const boost = gp.buttons[2]?.pressed ? 1 : 0;  // Hold X for 2x speed
  busy = true;
  fetch(`/cmd?thr=${{throt.toFixed(3)}}&str=${{steer.toFixed(3)}}&boost=${{boost}}`).finally(() => busy = false);
}}, 33);
</script>
</body>
</html>
""".encode("utf-8")


class ThreadedServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Silence noisy HTTP logs in terminal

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


# --- 4. MAIN MANUAL DRIVING LOOP ---
def main():
    global latest_jpeg

    robot = Robot()
    camera = SimpleCamera(width=224, height=224, fps=30)

    # Start web HUD server in the background
    server = ThreadedServer(("0.0.0.0", PORT), WebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"\nHUD & Gamepad ready at: http://192.168.1.64:{PORT}")
    print("Controls: PC Gamepad (hold X for 2x speed) OR I/J/K/L keys | Space: Stop | Q: Quit\n")

    # Put SSH terminal in non-blocking key mode if available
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

            # 1. Read gamepad commands from browser (auto-stop if no signal for > 0.35s)
            with cmd_lock:
                if (t0 - joy_last_seen) < 0.35:
                    throttle, steering, boost = joy_throttle, joy_steering, joy_boost

            # 2. Read optional SSH keyboard controls (I/J/K/L/Space/Q)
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

            # 3. Apply progressive stick curve and smooth out sudden movements
            target_steer = float(np.sign(steering) * (abs(steering) ** 2.0))
            smooth_throttle += THROTTLE_SMOOTHING * (throttle - smooth_throttle)
            smooth_steer += STEER_SMOOTHING * (target_steer - smooth_steer)
            if abs(smooth_throttle) < 0.01: smooth_throttle = 0.0
            if abs(smooth_steer) < 0.01: smooth_steer = 0.0

            # 4. Convert throttle + steering into left/right motor speeds
            speed = min(MAX_SPEED * (2.0 if boost else 1.0), 1.0)
            corner_brake = 1.0 - 0.30 * abs(smooth_steer)
            base_v = smooth_throttle * speed * corner_brake
            turn_v = smooth_steer * STEER_SENSITIVITY * speed

            if base_v > 0.01:
                # Forward driving: boost outer wheel (1.4x) so inner wheel doesn't stall in turns
                if turn_v >= 0:  # Turning right
                    left_cmd = base_v + 1.4 * turn_v
                    right_cmd = base_v - 0.6 * turn_v
                else:            # Turning left
                    left_cmd = base_v + 0.6 * turn_v
                    right_cmd = base_v - 1.4 * turn_v
            else:
                # Stationary pivot or reverse driving: symmetric wheel speeds
                left_cmd = base_v + turn_v
                right_cmd = base_v - turn_v

            left_cmd = float(np.clip(left_cmd, -1.0, 1.0))
            right_cmd = float(np.clip(right_cmd, -1.0, 1.0))
            robot.set_motors(left_cmd, right_cmd)

            # 5. Render 336x336 HUD preview for the browser
            boost_tag = " [2X]" if boost else ""
            frame = camera.frame
            if frame is not None:
                hud = cv2.resize(frame, (336, 336), interpolation=cv2.INTER_NEAREST)
                cv2.rectangle(hud, (0, 0), (336, 36), (20, 20, 20), -1)
                telem = f"Thr:{smooth_throttle:+.2f} Str:{smooth_steer:+.2f} L/R:{left_cmd:+.2f}/{right_cmd:+.2f}{boost_tag}"
                cv2.putText(hud, telem, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

                # Green steering indicator bar at bottom
                steer_x = int(168 + smooth_steer * 120)
                cv2.line(hud, (168, 315), (steer_x, 315), (0, 255, 120), 6)
                cv2.circle(hud, (168, 315), 4, (255, 255, 255), -1)

                ok, jpg = cv2.imencode(".jpg", hud, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with jpeg_lock:
                        latest_jpeg = jpg.tobytes()

            print(f"\rThr:{smooth_throttle:+.2f} | Str:{smooth_steer:+.2f} | L/R:{left_cmd:+.2f}/{right_cmd:+.2f}{boost_tag}   ", end="")

            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if has_tty:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_tty)
        robot.stop()
        camera.stop()
        server.shutdown()
        print("Motors stopped and camera released.")


if __name__ == "__main__":
    main()
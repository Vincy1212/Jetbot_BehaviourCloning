import os
import gc
import sys
import json
import time
import threading
import subprocess
from urllib.parse import urlparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import numpy as np
import traitlets
import qwiic

# Importing the JetBot Robot library normally triggers a slow I2C bus scan across all addresses.
# Because the Waveshare MotorHAT is always fixed at address 0x60 (96 in decimal), we override
# qwiic.scan to return it immediately and save several seconds at startup
qwiic.scan = lambda: [96]
from jetbot import Robot
from bc_controller import JetBotBCController

# Use 96x96 grayscale input because 96 is an exact multiple of 32 (yielding a clean 3x3 final
# feature map in MobileNetV3) while minimizing memory bandwidth and inference latency on Jetson Nano.
# All speed and steering constants match collect_real_data.py 1:1 to avoid any kinematic mismatch
IMG_SIZE = 96
MAX_SPEED = 0.14
STEER_SENSITIVITY = 0.55

# Keep steering gain at 1.0 so the robot executes the exact steering magnitude learned from the dataset
STEER_GAIN = 1.0

# High smoothing factor (0.85) applies only light filtering to suppress single-frame jitter without
# introducing phase lag, since the training labels were already smoothed during data collection
STEER_SMOOTHING = 0.85

# Enforce a minimum forward throttle of 0.05 matching the dataset filter threshold so the robot
# never stalls on carpet or slight floor unevenness
MIN_THROTTLE = 0.05

# Run the control and inference loop at exactly 20 Hz (50 ms period) to match the dataset capture rate,
# preserving the exact temporal spacing between consecutive frames in the 4-frame sequence
CONTROL_HZ = 20.0
STREAM_PORT = 8080

# Resolve the trained MobileNetV3 sequential weights relative to this script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_bc_mobilenetv3_seq96.pth")

# Differential drive mixer identical to collect_real_data.py so predicted actions produce the exact
# same physical turning radius. During forward turns, boost the outer wheel (1.4x) and reduce
# the inner wheel (0.6x) rather than reversing it, preventing the inner motor from stalling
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

# Hardware-accelerated GStreamer CSI camera reader producing 96x96 single-channel grayscale frames.
# Locking exposure time between 5 ms and 33.3 ms (33333333 ns) prevents the camera sensor from
# increasing shutter duration in shadows, which would drop the frame rate to 15 FPS and distort
# the temporal spacing of our sequential model
class GstPipeGrayCamera(traitlets.HasTraits):
    value = traitlets.Any()

    def __init__(self, width=IMG_SIZE, height=IMG_SIZE, fps=30):
        super().__init__()
        self.width = width
        self.height = height
        self.frame_bytes = width * height

        # nvvidconv scales 720p NV12 frames down to 96x96 GRAY8 directly on the Jetson GPU
        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc", 'exposuretimerange="5000000 33333333"', "!",
            f"video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate={fps}/1", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={width},height={height},format=GRAY8", "!",
            "fdsink", "fd=1"
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 2
        )

        # Read the first frame synchronously to verify the camera hardware initialized properly
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            self.stop()
            raise RuntimeError("No frames received from CSI camera (run: sudo systemctl restart nvargus-daemon).")

        self.value = np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy()
        self.running = True
        # Continuously drain the pipe in a background daemon thread so self.value always holds
        # the freshest camera frame without blocking neural network inference
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) != self.frame_bytes:
                break
            self.value = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width)).copy()

    # Cleanly stop the reader thread and terminate GStreamer so the camera resource is freed
    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()

# Thread-safe telemetry state shared with the web dashboard. Video streaming is intentionally omitted
# during evaluation so JPEG encoding never consumes CPU cycles or causes jitter in the 20 Hz loop
state_lock = threading.Lock()
telemetry_state = {
    "active": False,
    "hz": 0.0,
    "inf_ms": 0.0,
    "steer": 0.0,
    "throttle": 0.0,
    "recov": 0.0,
    "left": 0.0,
    "right": 0.0,
}
autopilot_active = False
reset_buffer_flag = False

# Lightweight HTML/JavaScript dashboard that polls JSON telemetry every 350 ms and provides
# remote browser buttons to pause, resume, or emergency-stop the robot over Wi-Fi
HTML_PAGE = b"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>JetBot BC Telemetry & Controls (No Video)</title>
  <style>
    body { background:#141414; color:#eee; font-family:monospace,sans-serif; text-align:center; margin-top:28px; }
    .card { display:inline-block; background:#1e1e1e; border:1px solid #333; border-radius:8px; padding:20px 28px; min-width:340px; }
    .badge { font-size:20px; font-weight:bold; padding:6px 14px; border-radius:5px; margin-bottom:14px; display:inline-block; }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:10px 20px; text-align:left; font-size:15px; margin:14px 0; }
    .val { color:#00ff78; font-weight:bold; text-align:right; }
    .bar-wrap { position:relative; width:100%; height:14px; background:#2c2c2c; border-radius:7px; margin:14px 0 20px; overflow:hidden; }
    .bar-center { position:absolute; left:50%; top:0; width:2px; height:100%; background:#888; }
    .bar-fill { position:absolute; top:0; height:100%; background:#00ff78; transition:all 0.08s linear; }
    button { padding:11px 20px; font-size:15px; font-weight:bold; border:none; border-radius:5px; cursor:pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h3 style="margin-top:0;">JetBot 96x96 Grayscale (1:1 Neutral Setup)</h3>
    <div id="badge" class="badge" style="background:#333;color:#00c8ff;">PAUSED</div>
    <div class="grid">
      <div>Loop Rate:</div><div id="hz" class="val">0.0 Hz</div>
      <div>Inference:</div><div id="inf" class="val">0.0 ms</div>
      <div>Steering:</div><div id="steer" class="val">+0.00</div>
      <div>Throttle:</div><div id="throt" class="val">0.00</div>
      <div>Recovery Prob:</div><div id="recov" class="val">0%</div>
      <div>Motors L / R:</div><div id="motors" class="val">+0.00 / +0.00</div>
    </div>
    <div class="bar-wrap">
      <div class="bar-center"></div>
      <div id="sbar" class="bar-fill" style="left:50%;width:0%;"></div>
    </div>
    <div>
      <button onclick="fetch('/toggle')" style="background:#00c853;color:#111;">Pause / Resume (Space)</button>
      <button onclick="fetch('/stop')" style="background:#ff5252;color:#fff;margin-left:8px;">Stop</button>
    </div>
    <p style="color:#888;font-size:12px;margin-bottom:0;margin-top:14px;">Video stream disabled for max loop speed | Q in terminal: Quit</p>
  </div>
<script>
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); fetch("/toggle"); }
});
setInterval(async () => {
  try {
    const r = await fetch("/state");
    const d = await r.json();
    const badge = document.getElementById("badge");
    badge.textContent = d.active ? "AUTOPILOT ACTIVE" : "PAUSED";
    badge.style.color = d.active ? "#00ff78" : "#00c8ff";
    document.getElementById("hz").textContent = d.hz.toFixed(1) + " Hz";
    document.getElementById("inf").textContent = d.inf_ms.toFixed(1) + " ms";
    document.getElementById("steer").textContent = (d.steer >= 0 ? "+" : "") + d.steer.toFixed(3);
    document.getElementById("throt").textContent = d.throttle.toFixed(3);
    document.getElementById("recov").textContent = Math.round(d.recov * 100) + "%";
    document.getElementById("motors").textContent =
      (d.left >= 0 ? "+" : "") + d.left.toFixed(3) + " / " + (d.right >= 0 ? "+" : "") + d.right.toFixed(3);
    const bar = document.getElementById("sbar");
    const pct = Math.min(Math.abs(d.steer) * 50, 50);
    bar.style.left = (d.steer >= 0 ? 50 : 50 - pct) + "%";
    bar.style.width = pct + "%";
    bar.style.background = d.recov > 0.5 ? "#ffa726" : "#00ff78";
  } catch (e) {}
}, 350);
</script>
</body>
</html>
"""

# Multi-threaded HTTP server so browser requests never block the real-time inference loop
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

# Serves the web dashboard, JSON telemetry state, and remote start/stop endpoints
class EvalWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global autopilot_active, reset_buffer_flag
        parsed = urlparse(self.path)

        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML_PAGE)))
            self.end_headers()
            self.wfile.write(HTML_PAGE)

        elif parsed.path == "/state":
            with state_lock:
                payload = json.dumps(telemetry_state).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        elif parsed.path == "/toggle":
            autopilot_active = not autopilot_active
            # Flag a buffer reset whenever toggling autopilot so stale frames from before a pause
            # are cleared before autonomous driving resumes
            reset_buffer_flag = True
            print(f"\nAutopilot: {'ACTIVE' if autopilot_active else 'PAUSED'}")
            self.send_response(204)
            self.end_headers()

        elif parsed.path == "/stop":
            autopilot_active = False
            reset_buffer_flag = True
            print("\nAutopilot: PAUSED (Emergency Stop)")
            self.send_response(204)
            self.end_headers()


def start_web_server(port=STREAM_PORT):
    server = ThreadedHTTPServer(("0.0.0.0", port), EvalWebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

# Context manager that puts the SSH terminal into non-blocking cbreak mode for single-keypress
# control without Enter, and guarantees terminal settings are restored even if an exception occurs
class NonBlockingTerminalKey:
    def __init__(self):
        self.enabled = sys.stdin.isatty()
        self.old_settings = None

    def __enter__(self):
        if self.enabled:
            import termios
            import tty
            self.old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled and self.old_settings is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.old_settings)

    def read_key(self):
        if not self.enabled:
            return None
        import select
        if select.select([sys.stdin], [], [], 0.0)[0]:
            return sys.stdin.read(1).lower()
        return None

# Main autonomous evaluation loop running MobileNetV3-Small on live 96x96 grayscale sequences
def main():
    global autopilot_active, reset_buffer_flag

    # Load the 4-frame sequential neural network controller onto the Jetson GPU
    controller = JetBotBCController(checkpoint_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=4)
    print(f"Loaded MobileNetV3SmallSequentialBC ({IMG_SIZE}x{IMG_SIZE}) on device: {controller.device}")

    robot = Robot()
    camera = GstPipeGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)
    web_server = start_web_server(STREAM_PORT)

    print("\n=== MOBILENETV3-SMALL 96x96 EVALUATION (NO VIDEO | 1:1 NEUTRAL SETUP) ===")
    print(f"  Web Controls & Telemetry : (ip of the Jetbot Oled):{STREAM_PORT}")
    print("  Space                    : Pause / Resume autonomous driving (starts PAUSED)")
    print("  Key Q / Ctrl+C           : Quit evaluation\n")

    dt = 1.0 / CONTROL_HZ
    last_infer_time = time.perf_counter() - dt
    smooth_steer = 0.0
    prev_left = None
    prev_right = None
    step_count = 0

    with NonBlockingTerminalKey() as term_key:
        try:
            while True:
                t0 = time.perf_counter()
                infer_fps = 1.0 / max(t0 - last_infer_time, 1e-6)
                last_infer_time = t0

                # Check for Space (pause/resume) or Q (quit) in the SSH terminal
                key = term_key.read_key()
                if key == " ":
                    autopilot_active = not autopilot_active
                    reset_buffer_flag = True
                    print(f"\nAutopilot: {'ACTIVE' if autopilot_active else 'PAUSED'}")
                elif key == "q":
                    print("\nQuit requested.")
                    break

                # When resuming or pausing, clear the 4-frame temporal buffer and toggle Python GC
                # so garbage collection pauses never cause latency spikes during autonomous laps
                if reset_buffer_flag:
                    reset_buffer_flag = False
                    smooth_steer = 0.0
                    prev_left = None
                    prev_right = None
                    controller.reset()
                    if autopilot_active:
                        gc.disable()
                    else:
                        gc.enable()
                        gc.collect()

                frame_gray = camera.value
                if frame_gray is None:
                    continue

                # Run neural network forward pass and measure inference latency in milliseconds
                t_inf0 = time.perf_counter()
                pred = controller.predict(frame_gray)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                # Extract predicted steering, throttle, and recovery probability
                raw_steer = float(np.clip(pred[0] * STEER_GAIN, -1.0, 1.0))
                smooth_steer += STEER_SMOOTHING * (raw_steer - smooth_steer)
                pred_throttle = float(np.clip(pred[1], MIN_THROTTLE, 1.0))
                recov_prob = float(pred[4])

                raw_left, raw_right = compute_wheel_commands(smooth_steer, pred_throttle, speed_limit=MAX_SPEED)

                if autopilot_active:
                    left_cmd = raw_left
                    right_cmd = raw_right
                else:
                    left_cmd = 0.0
                    right_cmd = 0.0

                # Send I2C motor commands only when wheel speeds actually change, reducing I2C bus traffic
                if (
                    prev_left is None
                    or abs(left_cmd - prev_left) > 1e-4
                    or abs(right_cmd - prev_right) > 1e-4
                ):
                    robot.set_motors(left_cmd, right_cmd)
                    prev_left = left_cmd
                    prev_right = right_cmd

                # Update thread-safe telemetry dictionary for the web dashboard
                with state_lock:
                    telemetry_state["active"] = autopilot_active
                    telemetry_state["hz"] = infer_fps
                    telemetry_state["inf_ms"] = inf_ms
                    telemetry_state["steer"] = smooth_steer
                    telemetry_state["throttle"] = pred_throttle
                    telemetry_state["recov"] = recov_prob
                    telemetry_state["left"] = left_cmd
                    telemetry_state["right"] = right_cmd

                # Print live console telemetry every 4 steps (~5 Hz) to avoid terminal I/O overhead
                step_count += 1
                if step_count % 4 == 0:
                    print(
                        f"\r[{'RUN' if autopilot_active else 'PAUSE'}] "
                        f"Str:{smooth_steer:+.2f} Thr:{pred_throttle:.2f} Rec:{recov_prob:.2f} | "
                        f"{infer_fps:.1f}Hz (Inf:{inf_ms:.0f}ms)   ",
                        end=""
                    )

                # Sleep for the remainder of the 50 ms period to maintain a steady 20 Hz loop rate
                elapsed = time.perf_counter() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user.")
        finally:
            # Always re-enable GC, stop motors, release the camera, and shut down the web server
            gc.enable()
            robot.stop()
            camera.stop()
            web_server.shutdown()
            print("Motors stopped and camera released.")


if __name__ == "__main__":
    main()

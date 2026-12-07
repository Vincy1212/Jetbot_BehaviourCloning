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

# Bypass slow I2C bus scan on startup because the Waveshare MotorHAT is always at address 0x60 (96)
qwiic.scan = lambda: [96]
from jetbot import Robot
from bc_controller import JetBotBCController


# Exact 1:1 setup matched to collect_real_data.py and control_real.py (neutral wheels)
IMG_SIZE = 96               # 96x96 grayscale native input
MAX_SPEED = 0.14            # Identical base speed used during data collection
STEER_SENSITIVITY = 0.55    # Identical differential turning sharpness
STEER_GAIN = 1.0            # Exact 1:1 steering output (no artificial gain boost)
STEER_SMOOTHING = 0.85      # Light smoothing without phase lag (dataset labels are already smoothed)
MIN_THROTTLE = 0.05         # Identical moving threshold (throttle > 0.05) used in dataset filtering
CONTROL_HZ = 20.0           # Target 20 Hz inference & motor loop (matching SAVE_HZ = 20.0)
STREAM_PORT = 8080          # Web browser controls & lightweight telemetry port

script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_bc_mobilenetv3_seq96.pth")


def compute_wheel_commands(steer, throttle, speed_limit=MAX_SPEED):
    """Symmetric 1:1 differential drive mixer identical to collect_real_data.py and control_real.py."""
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


# Hardware-accelerated 96x96 Grayscale CSI Camera reader (1:1 sensor mode & exposure)
class GstPipeGrayCamera(traitlets.HasTraits):
    value = traitlets.Any()

    def __init__(self, width=IMG_SIZE, height=IMG_SIZE, fps=30):
        super().__init__()
        self.width = width
        self.height = height
        self.frame_bytes = width * height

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

        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            self.stop()
            raise RuntimeError("No frames received from CSI camera (run: sudo systemctl restart nvargus-daemon).")

        self.value = np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            raw = self.proc.stdout.read(self.frame_bytes)
            if len(raw) != self.frame_bytes:
                break
            self.value = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width)).copy()

    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# Lightweight telemetry dictionary (no video encoding or image buffers)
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


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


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


def main():
    global autopilot_active, reset_buffer_flag

    controller = JetBotBCController(checkpoint_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=4)
    print(f"Loaded MobileNetV3SmallSequentialBC ({IMG_SIZE}x{IMG_SIZE}) on device: {controller.device}")

    robot = Robot()
    camera = GstPipeGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)
    web_server = start_web_server(STREAM_PORT)

    print("\n=== MOBILENETV3-SMALL 96x96 EVALUATION (NO VIDEO | 1:1 NEUTRAL SETUP) ===")
    print(f"  Web Controls & Telemetry : http://192.168.1.64:{STREAM_PORT}")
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

                key = term_key.read_key()
                if key == " ":
                    autopilot_active = not autopilot_active
                    reset_buffer_flag = True
                    print(f"\nAutopilot: {'ACTIVE' if autopilot_active else 'PAUSED'}")
                elif key == "q":
                    print("\nQuit requested.")
                    break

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

                t_inf0 = time.perf_counter()
                pred = controller.predict(frame_gray)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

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

                if (
                    prev_left is None
                    or abs(left_cmd - prev_left) > 1e-4
                    or abs(right_cmd - prev_right) > 1e-4
                ):
                    robot.set_motors(left_cmd, right_cmd)
                    prev_left = left_cmd
                    prev_right = right_cmd

                with state_lock:
                    telemetry_state["active"] = autopilot_active
                    telemetry_state["hz"] = infer_fps
                    telemetry_state["inf_ms"] = inf_ms
                    telemetry_state["steer"] = smooth_steer
                    telemetry_state["throttle"] = pred_throttle
                    telemetry_state["recov"] = recov_prob
                    telemetry_state["left"] = left_cmd
                    telemetry_state["right"] = right_cmd

                step_count += 1
                if step_count % 4 == 0:
                    print(
                        f"\r[{'RUN' if autopilot_active else 'PAUSE'}] "
                        f"Str:{smooth_steer:+.2f} Thr:{pred_throttle:.2f} Rec:{recov_prob:.2f} | "
                        f"{infer_fps:.1f}Hz (Inf:{inf_ms:.0f}ms)   ",
                        end=""
                    )

                elapsed = time.perf_counter() - t0
                if elapsed < dt:
                    time.sleep(dt - elapsed)

        except KeyboardInterrupt:
            print("\nEvaluation interrupted by user.")
        finally:
            gc.enable()
            robot.stop()
            camera.stop()
            web_server.shutdown()
            print("Motors stopped and camera released.")


if __name__ == "__main__":
    main()
import os
import gc
import sys
import json
import time
import threading
import subprocess
from collections import deque
from urllib.parse import urlparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import numpy as np
import cv2
import torch
import torch.nn as nn
import traitlets
import qwiic

# Skip the slow full I2C bus scan since the Waveshare MotorHAT is always fixed at 0x60 (96)
qwiic.scan = lambda: [96]
from jetbot import Robot

# Control and image parameters aligned 1:1 with collect_shadow_data.py and train_bc_real_sun.py
IMG_SIZE = 96                   # 96x96 grayscale yields a clean 3x3 MobileNetV3 spatial grid
SEQ_LEN = 4
MAX_SPEED = 0.14
STEER_SENSITIVITY = 0.55
STEER_GAIN = 1.0
STEER_SMOOTHING = 0.85          # Light filtering suppresses single-frame jitter without phase lag
MIN_THROTTLE = 0.05
CHICANE_MAX_SLOWDOWN = 0.25     # Max automatic slowdown when lookahead detects a chicane reversal

CONTROL_HZ = 20.0               # Matches the 20 Hz dataset capture rate (50 ms frame spacing)
STREAM_PORT = 8080

script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_bc_mobilenetv3_seq96_v3_sun.pth")


# Rounds channel counts to the nearest multiple of 8 matching torchvision's MobileNetV3 builder
def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# Standard Conv2d + BatchNorm2d + Activation block matching torchvision state_dict keys (0, 1, 2)
class Conv2dNormActivation(nn.Sequential):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, groups=1, activation_layer=nn.ReLU):
        padding = (kernel_size - 1) // 2
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_c, eps=0.001, momentum=0.01),
        ]
        if activation_layer is not None:
            layers.append(activation_layer(inplace=True))
        super().__init__(*layers)


# Squeeze-and-Excitation channel attention module matching torchvision's fc1/fc2 parameter names
class SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv2d(squeeze_channels, input_channels, 1)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Hardsigmoid()

    def forward(self, x):
        scale = self.avgpool(x)
        scale = self.fc1(scale)
        scale = self.activation(scale)
        scale = self.fc2(scale)
        scale = self.scale_activation(scale)
        return x * scale


# MobileNetV3 inverted residual bottleneck compatible with older Jetson PyTorch/torchvision builds
class InvertedResidual(nn.Module):
    def __init__(self, in_c, kernel, exp_c, out_c, use_se, nl, stride):
        super().__init__()
        self.use_res_connect = (stride == 1 and in_c == out_c)
        act = nn.Hardswish if nl == "HS" else nn.ReLU
        layers = []

        if exp_c != in_c:
            layers.append(Conv2dNormActivation(in_c, exp_c, kernel_size=1, activation_layer=act))
        layers.append(
            Conv2dNormActivation(exp_c, exp_c, kernel_size=kernel, stride=stride, groups=exp_c, activation_layer=act)
        )
        if use_se:
            squeeze_c = _make_divisible(exp_c // 4, 8)
            layers.append(SqueezeExcitation(exp_c, squeeze_c))
        layers.append(Conv2dNormActivation(exp_c, out_c, kernel_size=1, activation_layer=None))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return out + x if self.use_res_connect else out


# Builds the exact 13-stage MobileNetV3-Small backbone without relying on torchvision.models
def build_mobilenet_v3_small_features(in_channels=SEQ_LEN):
    cfg = [
        # in_c, kernel, exp_c, out_c, use_se, nl, stride
        (16, 3, 16, 16, True, "RE", 2),
        (16, 3, 72, 24, False, "RE", 2),
        (24, 3, 88, 24, False, "RE", 1),
        (24, 5, 96, 40, True, "HS", 2),
        (40, 5, 240, 40, True, "HS", 1),
        (40, 5, 240, 40, True, "HS", 1),
        (40, 5, 120, 48, True, "HS", 1),
        (48, 5, 144, 48, True, "HS", 1),
        (48, 5, 288, 96, True, "HS", 2),
        (96, 5, 576, 96, True, "HS", 1),
        (96, 5, 576, 96, True, "HS", 1),
    ]
    layers = [Conv2dNormActivation(in_channels, 16, kernel_size=3, stride=2, activation_layer=nn.Hardswish)]
    for in_c, k, exp_c, out_c, se, nl, s in cfg:
        layers.append(InvertedResidual(in_c, k, exp_c, out_c, se, nl, s))
    layers.append(Conv2dNormActivation(96, 576, kernel_size=1, activation_layer=nn.Hardswish))
    return nn.Sequential(*layers)


# Spatio-temporal MobileNetV3-Small with 3x3 CoordConv neck and multi-horizon lookahead head (t+2, t+4)
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        self.visual_features = build_mobilenet_v3_small_features(in_channels=seq_len)

        # Omit indexing="ij" for compatibility with older PyTorch versions on Jetson Nano
        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 3), torch.linspace(-1.0, 1.0, 3))
        self.register_buffer("coord_grid", torch.stack([gy, gx], dim=0).unsqueeze(0))

        self.spatial_neck = nn.Sequential(
            nn.Conv2d(576 + 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 2),
        )

    def forward(self, stacked_frames):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))
        raw_out = self.head(spatial_feats)

        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        future_steer = torch.tanh(self.future_head(spatial_feats))
        return torch.cat([steering, throttle, wheels, recov_logit, future_steer], dim=1)


# Real-time inference wrapper managing the 4-frame buffer and checkpoint Light HE settings
class SpatialJetBotSunBCController:
    def __init__(self, ckpt_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.seq_len = seq_len
        self.frame_buffer = deque(maxlen=seq_len)

        self.model = MobileNetV3SmallSequentialBC(seq_len=seq_len).to(self.device)
        checkpoint = torch.load(ckpt_path, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

        # Restore Light Histogram Equalization parameters saved during training
        self.use_clahe = bool(checkpoint.get("use_clahe", False)) if isinstance(checkpoint, dict) else False
        self.he_blend_alpha = float(checkpoint.get("he_blend_alpha", 0.25)) if isinstance(checkpoint, dict) else 0.25
        if self.use_clahe:
            self.clip_limit = float(checkpoint.get("clahe_clip_limit", 1.2)) if isinstance(checkpoint, dict) else 1.2
            self.tile_grid = tuple(checkpoint.get("clahe_tile_grid", (4, 4))) if isinstance(checkpoint, dict) else (4, 4)
            self.clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid)
        else:
            self.clip_limit = 0.0
            self.tile_grid = (0, 0)
            self.clahe = None

        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def reset(self):
        self.frame_buffer.clear()

    @torch.no_grad()
    def predict(self, frame_gray):
        if self.clahe is not None:
            frame_gray = self.clahe.apply(frame_gray)
        if self.he_blend_alpha > 0.0:
            eq = cv2.equalizeHist(frame_gray)
            frame_gray = cv2.addWeighted(eq, self.he_blend_alpha, frame_gray, 1.0 - self.he_blend_alpha, 0)

        frame_t = torch.from_numpy(frame_gray).to(self.device, dtype=torch.float32).div_(255.0)
        frame_t = (frame_t - 0.449) / 0.226

        if not self.frame_buffer:
            self.frame_buffer.extend([frame_t] * self.seq_len)
        else:
            self.frame_buffer.append(frame_t)

        seq_tensor = torch.stack(list(self.frame_buffer), dim=0).unsqueeze(0)
        out = self.model(seq_tensor)[0].clone()
        out[4] = torch.sigmoid(out[4])  # Convert raw recovery logit to [0, 1] probability
        return out.cpu().numpy()


# Differential drive mixer identical to collect_shadow_data.py
def compute_wheel_commands(steer, throttle, speed_limit=MAX_SPEED):
    base_v = throttle * speed_limit * (1.0 - 0.30 * abs(steer))
    turn_v = steer * STEER_SENSITIVITY * speed_limit

    if base_v > 0.01:
        outer, inner = (1.4, 0.6) if turn_v >= 0 else (0.6, 1.4)
        left_cmd = base_v + outer * turn_v
        right_cmd = base_v - inner * turn_v
    else:
        left_cmd = base_v + turn_v
        right_cmd = base_v - turn_v

    return float(np.clip(left_cmd, -1.0, 1.0)), float(np.clip(right_cmd, -1.0, 1.0))


# Hardware-accelerated GStreamer CSI camera reader outputting 96x96 GRAY8 at 30 FPS
class GstPipeGrayCamera(traitlets.HasTraits):
    value = traitlets.Any()

    def __init__(self, width=IMG_SIZE, height=IMG_SIZE, fps=30):
        super().__init__()
        self.width = width
        self.height = height
        self.frame_bytes = width * height

        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc",
            'exposuretimerange="5000000 33333333"',
            'gainrange="1 16"',
            'ispdigitalgainrange="1 8"', "!",
            f"video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate={fps}/1", "!",
            "nvvidconv", "!",
            f"video/x-raw,width={width},height={height},format=GRAY8", "!",
            "fdsink", "fd=1",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 2,
        )

        # Read the first frame synchronously to fail fast if nvargus-daemon is stuck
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


# Thread-safe telemetry state shared with the web dashboard (video streaming omitted for max loop speed)
state_lock = threading.Lock()
telemetry_state = {
    "active": False,
    "hz": 0.0,
    "inf_ms": 0.0,
    "steer": 0.0,
    "fut_steer": 0.0,
    "throttle": 0.0,
    "recov": 0.0,
    "speed_scale": 1.0,
    "left": 0.0,
    "right": 0.0,
}
autopilot_active = False
reset_buffer_flag = False

HTML_PAGE = b"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>JetBot V3-Sun Telemetry & Controls (No Video)</title>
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
    <h3 style="margin-top:0;">JetBot V3-Sun Lookahead Control (Light HE)</h3>
    <div id="badge" class="badge" style="background:#333;color:#00c8ff;">PAUSED</div>
    <div class="grid">
      <div>Loop Rate:</div><div id="hz" class="val">0.0 Hz</div>
      <div>Inference:</div><div id="inf" class="val">0.0 ms</div>
      <div>Steering / Fut:</div><div id="steer" class="val">+0.00 / +0.00</div>
      <div>Speed Scale:</div><div id="sscale" class="val">100%</div>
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
    document.getElementById("steer").textContent =
      (d.steer >= 0 ? "+" : "") + d.steer.toFixed(2) + " / " + (d.fut_steer >= 0 ? "+" : "") + d.fut_steer.toFixed(2);
    document.getElementById("sscale").textContent = Math.round(d.speed_scale * 100) + "%";
    document.getElementById("recov").textContent = Math.round(d.recov * 100) + "%";
    document.getElementById("motors").textContent =
      (d.left >= 0 ? "+" : "") + d.left.toFixed(3) + " / " + (d.right >= 0 ? "+" : "") + d.right.toFixed(3);
    const bar = document.getElementById("sbar");
    const pct = Math.min(Math.abs(d.steer) * 50, 50);
    bar.style.left = (d.steer >= 0 ? 50 : 50 - pct) + "%";
    bar.style.width = pct + "%";
    bar.style.background = d.speed_scale < 0.92 ? "#ffa726" : "#00ff78";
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


# Context manager putting the SSH terminal in non-blocking cbreak mode for instant keypress reads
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

    controller = SpatialJetBotSunBCController(checkpoint_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN)
    print(
        f"Loaded V3-Sun Controller ({IMG_SIZE}x{IMG_SIZE}) on {controller.device} | "
        f"LightHE_Alpha={controller.he_blend_alpha} | USE_CLAHE={controller.use_clahe}"
    )

    robot = Robot()
    camera = GstPipeGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)
    web_server = start_web_server(STREAM_PORT)

    print("\n=== V3-SUN SPATIAL-COORDCONV EVALUATION (LIGHT HISTOGRAM EQUALIZATION) ===")
    print(f"  Web Controls & Telemetry : http://<jetbot_ip>:{STREAM_PORT}")
    print("  Space                    : Pause / Resume autonomous driving (starts PAUSED)")
    print("  Key Q / Ctrl+C           : Quit evaluation\n")

    dt = 1.0 / CONTROL_HZ
    last_infer_time = time.perf_counter() - dt
    smooth_steer = chicane_hold = 0.0
    prev_left = prev_right = None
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

                # Clear temporal buffer and disable Python GC while running to avoid latency spikes
                if reset_buffer_flag:
                    reset_buffer_flag = False
                    smooth_steer = chicane_hold = 0.0
                    prev_left = prev_right = None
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

                raw_steer_pred = float(pred[0])
                recov_prob = float(pred[4])
                fut_t2 = float(pred[5])
                fut_t4 = float(pred[6])

                # Detect upcoming chicane S-reversals from lookahead steering deltas or sign flips
                max_delta = max(abs(fut_t2 - raw_steer_pred), abs(fut_t4 - raw_steer_pred))
                sign_flip = (raw_steer_pred * fut_t4 < -0.08) or (raw_steer_pred * fut_t2 < -0.08)
                instant_chicane = np.clip((max_delta - 0.35) / 0.90, 0.0, 1.0)
                if sign_flip:
                    instant_chicane = max(instant_chicane, 0.75)

                chicane_hold = max(instant_chicane, chicane_hold * 0.75)

                recov_factor = np.clip((recov_prob - 0.50) * 2.0, 0.0, 1.0)
                active_gain = STEER_GAIN * (1.0 + 0.15 * recov_factor)

                speed_scale = 1.0 - max(CHICANE_MAX_SLOWDOWN * chicane_hold, 0.25 * recov_factor)
                active_speed = MAX_SPEED * speed_scale

                raw_steer = float(np.clip(raw_steer_pred * active_gain, -1.0, 1.0))
                smooth_steer += STEER_SMOOTHING * (raw_steer - smooth_steer)
                pred_throttle = float(np.clip(pred[1], MIN_THROTTLE, 1.0))

                raw_left, raw_right = compute_wheel_commands(smooth_steer, pred_throttle, speed_limit=active_speed)
                left_cmd, right_cmd = (raw_left, raw_right) if autopilot_active else (0.0, 0.0)

                # Skip redundant I2C writes when motor commands are unchanged
                if (
                    prev_left is None
                    or abs(left_cmd - prev_left) > 1e-4
                    or abs(right_cmd - prev_right) > 1e-4
                ):
                    robot.set_motors(left_cmd, right_cmd)
                    prev_left, prev_right = left_cmd, right_cmd

                with state_lock:
                    telemetry_state.update({
                        "active": autopilot_active,
                        "hz": infer_fps,
                        "inf_ms": inf_ms,
                        "steer": smooth_steer,
                        "fut_steer": fut_t4,
                        "throttle": pred_throttle,
                        "recov": recov_prob,
                        "speed_scale": speed_scale,
                        "left": left_cmd,
                        "right": right_cmd,
                    })

                step_count += 1
                if step_count % 4 == 0:
                    print(
                        f"\r[{'RUN' if autopilot_active else 'PAUSE'}] "
                        f"Str:{smooth_steer:+.2f} Fut:{fut_t4:+.2f} Spd:{speed_scale * 100:3.0f}% "
                        f"Rec:{recov_prob:.2f} | {infer_fps:.1f}Hz (Inf:{inf_ms:.0f}ms)   ",
                        end="",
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
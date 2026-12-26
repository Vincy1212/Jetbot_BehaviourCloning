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
import torch
import torch.nn as nn
import qwiic

# Importing the JetBot Robot library normally triggers a slow I2C bus scan across all addresses.
# Because the Waveshare MotorHAT is always fixed at address 0x60 (96 in decimal), we override
# qwiic.scan to return it immediately and save several seconds at startup
qwiic.scan = lambda: [96]
from jetbot import Robot

# Use 96x96 grayscale input because 96 is an exact multiple of 32 (yielding a clean 3x3 final
# feature map in MobileNetV3) while minimizing memory bandwidth and inference latency on Jetson Nano.
# All speed and steering constants match collect_real_data.py 1:1 to avoid any kinematic mismatch
IMG_SIZE = 96
SEQ_LEN = 4
MAX_SPEED = 0.14
STEER_SENSITIVITY = 0.55

# Keep steering gain at 1.0 so the robot executes the exact steering magnitude learned from the dataset
STEER_GAIN = 1.0

# High smoothing factor applies only light filtering to suppress single-frame jitter without
# introducing phase lag, since the training labels were already smoothed during data collection
STEER_SMOOTHING = 0.85

# Enforce a minimum forward throttle of 0.05 matching the dataset filter threshold so the robot
# never stalls on carpet or slight floor unevenness
MIN_THROTTLE = 0.05

# Maximum speed reduction applied automatically when the lookahead head detects an upcoming
# chicane reversal, giving the robot extra turning margin on the second corner without stalling
CHICANE_MAX_SLOWDOWN = 0.25

# U-turn maneuver tuning parameters for indoor track width
UTURN_PIVOT_SEC = 0.65
UTURN_PIVOT_SPEED = 0.12
UTURN_ALIGN_SPEED = 0.09
UTURN_MAX_SEC = 3.0

# Run the control and inference loop at exactly 20 Hz to match the dataset capture rate,
# preserving the exact temporal spacing between consecutive frames in the 4-frame sequence
CONTROL_HZ = 20.0
STREAM_PORT = 8080

# Resolve the trained direction-aware v3 weights relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_bc_mobilenetv3_seq96_v3_dir.pth")


# Rounds channel counts to the nearest multiple of 8 matching torchvision's MobileNetV3 builder
def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# Standard Conv2d + BatchNorm2d + Activation block matching torchvision's parameter naming (0, 1, 2)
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


# Squeeze-and-Excitation channel attention module matching torchvision's fc1/fc2 state_dict keys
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


# MobileNetV3 inverted residual bottleneck block compatible with older Jetson PyTorch/torchvision
class InvertedResidual(nn.Module):
    def __init__(self, in_c, kernel, exp_c, out_c, use_se, nl, stride):
        super().__init__()
        self.use_res_connect = (stride == 1 and in_c == out_c)
        act = nn.Hardswish if nl == "HS" else nn.ReLU
        layers = []

        # Expansion 1x1 convolution
        if exp_c != in_c:
            layers.append(Conv2dNormActivation(in_c, exp_c, kernel_size=1, activation_layer=act))

        # Depthwise spatial convolution
        layers.append(
            Conv2dNormActivation(exp_c, exp_c, kernel_size=kernel, stride=stride, groups=exp_c, activation_layer=act)
        )

        # Optional Squeeze-and-Excitation attention
        if use_se:
            layers.append(SqueezeExcitation(exp_c, _make_divisible(exp_c // 4, 8)))

        # Linear projection 1x1 convolution
        layers.append(Conv2dNormActivation(exp_c, out_c, kernel_size=1, activation_layer=None))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_res_connect:
            out = out + x
        return out


# Builds the exact 13-stage MobileNetV3-Small feature extractor without relying on torchvision.models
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


# Exact v3 Spatial-CoordConv + Lookahead + Spatial CW/CCW Direction architecture
class MobileNetV3SmallDirectionalBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        self.visual_features = build_mobilenet_v3_small_features(in_channels=seq_len)

        # Normalized 2D coordinate grid (y_horizon, x_lateral) in [-1, 1] concatenated to the 3x3 map
        # (omit indexing="ij" for compatibility with older PyTorch versions on Jetson Nano)
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 3),
            torch.linspace(-1.0, 1.0, 3),
        )
        self.register_buffer("coord_grid", torch.stack([gy, gx], dim=0).unsqueeze(0))

        # Compress 576+2 channels across the 3x3 grid into 64x3x3 = 576 spatially-explicit features
        self.spatial_neck = nn.Sequential(
            nn.Conv2d(576 + 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
        )

        # Primary control head predicting [steering, throttle, left_wheel, right_wheel, recovery_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

        # Auxiliary multi-horizon lookahead head predicting future steering at [t+2, t+4]
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, 2),
        )

        # Supervised spatial classifier reading the 3x3 feature map to distinguish CW (1) vs CCW (0)
        self.dir_head = nn.Sequential(
            nn.Conv2d(576, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 3 * 3, 1),
        )

    def forward(self, stacked_frames):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))

        # Bound outputs to valid physical ranges: steering/wheels in [-1, 1], throttle in [0, 1]
        raw_out = self.head(spatial_feats)
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        future_steer = torch.tanh(self.future_head(spatial_feats))
        dir_logit = self.dir_head(fmap)

        # Output layout (8 dims): [steer, throttle, left, right, recov_logit, fut_t2, fut_t4, dir_logit]
        return torch.cat([steering, throttle, wheels, recov_logit, future_steer, dir_logit], dim=1)


# Real-time inference wrapper managing the 4-frame sliding buffer on Jetson Nano GPU
class SpatialJetBotBCDirectionalController:
    def __init__(self, ckpt_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.seq_len = seq_len
        self.frame_buffer = deque(maxlen=seq_len)

        checkpoint = torch.load(ckpt_path, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        self.model = MobileNetV3SmallDirectionalBC(seq_len=seq_len).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    # Clears stale frames whenever autonomous driving is paused, resumed, or performing a U-turn
    def reset(self):
        self.frame_buffer.clear()

    # Normalizes a 96x96 uint8 grayscale frame, updates the 4-frame temporal queue, and runs inference
    def predict(self, frame_gray):
        frame_t = torch.from_numpy(frame_gray).to(self.device, dtype=torch.float32).div_(255.0)
        frame_t = (frame_t - 0.449) / 0.226

        # On the first frame after a reset, replicate it across the 4 slots to initialize the sequence
        if len(self.frame_buffer) == 0:
            for _ in range(self.seq_len):
                self.frame_buffer.append(frame_t)
        else:
            self.frame_buffer.append(frame_t)

        seq_tensor = torch.stack(list(self.frame_buffer), dim=0).unsqueeze(0)  # Shape: (1, 4, 96, 96)
        with torch.no_grad():
            out = self.model(seq_tensor)[0].clone()
            out[4] = torch.sigmoid(out[4])  # Recovery probability
            out[7] = torch.sigmoid(out[7])  # CW probability (1=CW, 0=CCW)
        return out.cpu().numpy()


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
# Locking exposure time between 5 ms and 33.3 ms prevents shutter slowdown in shadows
class GstPipeGrayCamera:
    def __init__(self, width=IMG_SIZE, height=IMG_SIZE, fps=30):
        self.width = width
        self.height = height
        self.frame_bytes = width * height

        # nvvidconv scales 720p NV12 frames down to 96x96 GRAY8 directly on the Jetson GPU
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

        # Read the first frame synchronously to verify the camera hardware initialized properly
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

    # Cleanly stop the reader thread and terminate GStreamer so the camera resource is freed
    def stop(self):
        self.running = False
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# Thread-safe telemetry state shared with the web dashboard (video disabled for max loop speed)
state_lock = threading.Lock()
telemetry_state = {
    "active": False,
    "fsm_state": "PAUSED",
    "target_dir": "CW",
    "detected_dir": "UNCERTAIN",
    "cw_prob": 0.5,
    "hz": 0.0,
    "inf_ms": 0.0,
    "steer": 0.0,
    "fut_steer": 0.0,
    "speed_scale": 1.0,
    "throttle": 0.0,
    "recov": 0.0,
    "left": 0.0,
    "right": 0.0,
}

autopilot_active = False
reset_buffer_flag = False
direction_changed_flag = False
target_direction = "CW"
robot_ref = None

# Lightweight HTML/JavaScript dashboard to switch CW/CCW direction, pause/resume, and inspect telemetry
HTML_PAGE = b"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>JetBot v3 Visual Direction Controller (CW / CCW)</title>
  <style>
    body { background:#141414; color:#eee; font-family:monospace,sans-serif; text-align:center; margin-top:24px; }
    .card { display:inline-block; background:#1e1e1e; border:1px solid #333; border-radius:8px; padding:20px 26px; min-width:380px; }
    .badge { font-size:18px; font-weight:bold; padding:6px 14px; border-radius:5px; margin-bottom:14px; display:inline-block; }
    .dir-row { display:flex; gap:10px; justify-content:center; margin:12px 0 18px; }
    .dir-btn { flex:1; padding:12px 10px; font-size:15px; font-weight:bold; border:2px solid #444; border-radius:6px; cursor:pointer; background:#252525; color:#bbb; }
    .dir-btn.selected { border-color:#00ff78; background:#0d3321; color:#00ff78; }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:9px 18px; text-align:left; font-size:14px; margin:12px 0; }
    .val { color:#00ff78; font-weight:bold; text-align:right; }
    .bar-wrap { position:relative; width:100%; height:14px; background:#2c2c2c; border-radius:7px; margin:12px 0 18px; overflow:hidden; }
    .bar-center { position:absolute; left:50%; top:0; width:2px; height:100%; background:#888; }
    .bar-fill { position:absolute; top:0; height:100%; background:#00ff78; transition:all 0.08s linear; }
    .ctrl-btn { padding:11px 18px; font-size:14px; font-weight:bold; border:none; border-radius:5px; cursor:pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h3 style="margin-top:0;">JetBot v3 Visual CW / CCW + Lookahead</h3>
    <div id="badge" class="badge" style="background:#333;color:#00c8ff;">PAUSED</div>

    <div class="dir-row">
      <button id="btn-cw" class="dir-btn selected" onclick="fetch('/dir/cw', {cache:'no-store'})">GO CW (Orario)</button>
      <button id="btn-ccw" class="dir-btn" onclick="fetch('/dir/ccw', {cache:'no-store'})">GO CCW (Antiorario)</button>
    </div>

    <div class="grid">
      <div>FSM State:</div><div id="fsm" class="val">PAUSED</div>
      <div>Target Direction:</div><div id="tdir" class="val">CW</div>
      <div>Visual Detected:</div><div id="ddir" class="val">UNCERTAIN</div>
      <div>Visual CW Prob:</div><div id="cwp" class="val">50%</div>
      <div>Loop / Inf:</div><div id="hz" class="val">0.0 Hz (0 ms)</div>
      <div>Steer / Fut:</div><div id="steer" class="val">+0.00 / +0.00</div>
      <div>Speed Scale:</div><div id="sscale" class="val">100%</div>
      <div>Motors L / R:</div><div id="motors" class="val">+0.00 / +0.00</div>
    </div>

    <div class="bar-wrap">
      <div class="bar-center"></div>
      <div id="sbar" class="bar-fill" style="left:50%;width:0%;"></div>
    </div>

    <div>
      <button class="ctrl-btn" onclick="fetch('/toggle', {cache:'no-store'})" style="background:#00c853;color:#111;">Pause / Resume (Space)</button>
      <button class="ctrl-btn" onclick="fetch('/stop', {cache:'no-store'})" style="background:#ff5252;color:#fff;margin-left:8px;">Stop Now</button>
    </div>
    <p style="color:#888;font-size:12px;margin-bottom:0;margin-top:14px;">Keys: [C] CW | [V] CCW | [Space] Pause/Resume | [Q] Quit</p>
  </div>

<script>
window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); fetch("/toggle", {cache:"no-store"}); }
  else if (e.key === "c" || e.key === "C") { fetch("/dir/cw", {cache:"no-store"}); }
  else if (e.key === "v" || e.key === "V") { fetch("/dir/ccw", {cache:"no-store"}); }
});
setInterval(async () => {
  try {
    const d = await (await fetch("/state", {cache:"no-store"})).json();
    const badge = document.getElementById("badge");
    badge.textContent = d.active ? ("ACTIVE - " + d.fsm_state) : "PAUSED";
    badge.style.color = !d.active ? "#00c8ff" : (d.fsm_state === "FOLLOWING" ? "#00ff78" : "#ffa726");

    document.getElementById("btn-cw").className = "dir-btn" + (d.target_dir === "CW" ? " selected" : "");
    document.getElementById("btn-ccw").className = "dir-btn" + (d.target_dir === "CCW" ? " selected" : "");

    document.getElementById("fsm").textContent = d.fsm_state;
    document.getElementById("tdir").textContent = d.target_dir;
    const ddirEl = document.getElementById("ddir");
    ddirEl.textContent = d.detected_dir;
    ddirEl.style.color = (d.detected_dir === d.target_dir) ? "#00ff78" : "#ffa726";

    document.getElementById("cwp").textContent = Math.round(d.cw_prob * 100) + "%";
    document.getElementById("hz").textContent = d.hz.toFixed(1) + " Hz (" + d.inf_ms.toFixed(0) + " ms)";
    document.getElementById("steer").textContent =
      (d.steer >= 0 ? "+" : "") + d.steer.toFixed(2) + " / " + (d.fut_steer >= 0 ? "+" : "") + d.fut_steer.toFixed(2);
    document.getElementById("sscale").textContent = Math.round(d.speed_scale * 100) + "%";
    document.getElementById("motors").textContent =
      (d.left >= 0 ? "+" : "") + d.left.toFixed(3) + " / " + (d.right >= 0 ? "+" : "") + d.right.toFixed(3);

    const bar = document.getElementById("sbar");
    const pct = Math.min(Math.abs(d.steer) * 50, 50);
    bar.style.left = (d.steer >= 0 ? 50 : 50 - pct) + "%";
    bar.style.width = pct + "%";
    bar.style.background = d.speed_scale < 0.92 ? "#ffa726" : "#00ff78";
  } catch (e) {}
}, 300);
</script>
</body>
</html>
"""


# Multi-threaded HTTP server so browser requests never block the real-time inference loop
class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# Serves the web dashboard, JSON telemetry state, and CW/CCW direction control endpoints
class DirectionWebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global autopilot_active, reset_buffer_flag, direction_changed_flag, target_direction
        path = urlparse(self.path).path

        if path == "/":
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML_PAGE)))
            self.end_headers()
            self.wfile.write(HTML_PAGE)

        elif path == "/state":
            with state_lock:
                payload = json.dumps(telemetry_state).encode("utf-8")
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        elif path in ("/dir/cw", "/dir/ccw"):
            target_direction = "CW" if path == "/dir/cw" else "CCW"
            direction_changed_flag = True
            print(f"\nTarget Direction set to: {target_direction}")
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        elif path == "/toggle":
            autopilot_active = not autopilot_active
            reset_buffer_flag = True
            if not autopilot_active and robot_ref is not None:
                robot_ref.stop()
            print(f"\nAutopilot: {'ACTIVE' if autopilot_active else 'PAUSED'}")
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        elif path == "/stop":
            autopilot_active = False
            reset_buffer_flag = True
            if robot_ref is not None:
                robot_ref.stop()
            print("\nAutopilot: PAUSED (Immediate Hardware Stop)")
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()


def start_web_server(port=STREAM_PORT):
    server = ThreadedHTTPServer(("0.0.0.0", port), DirectionWebHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# Context manager putting the SSH terminal into non-blocking cbreak mode for single-keypress control
class NonBlockingTerminalKey:
    def __init__(self):
        self.enabled = sys.stdin.isatty()
        self.old_settings = None

    def __enter__(self):
        if self.enabled:
            import termios
            import tty
            self.old_settings = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.enabled and self.old_settings is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old_settings)

    def read_key(self):
        if not self.enabled:
            return None
        import select
        # Read directly from OS file descriptor to avoid Python stdin buffering lag
        if select.select([sys.stdin.fileno()], [], [], 0.0)[0]:
            return os.read(sys.stdin.fileno(), 1).decode("utf-8", errors="ignore").lower()
        return None


# Main autonomous evaluation loop combining v3 lane following, lookahead speed modulation, and CW/CCW U-turns
def main():
    global autopilot_active, reset_buffer_flag, direction_changed_flag, target_direction, robot_ref

    controller = SpatialJetBotBCDirectionalController(checkpoint_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN)
    print(f"Loaded MobileNetV3SmallDirectionalBC v3 ({IMG_SIZE}x{IMG_SIZE}) on device: {controller.device}")

    robot = Robot()
    robot_ref = robot
    camera = GstPipeGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)
    web_server = start_web_server(STREAM_PORT)

    print("\n=== JETBOT v3 VISUAL CW / CCW NAVIGATION + LOOKAHEAD CONTROLLER ===")
    print(f"  Web Controls & Telemetry : (ip of the Jetbot Oled):{STREAM_PORT}")
    print("  Space                    : Pause / Resume (starts PAUSED)")
    print("  C / V                    : Set Target Direction CW / CCW")
    print("  Q / Ctrl+C               : Quit evaluation\n")

    dt = 1.0 / CONTROL_HZ
    last_infer_time = time.perf_counter() - dt
    smooth_steer = 0.0
    chicane_hold = 0.0
    smooth_cw_prob = 0.5
    uturn_start_time = 0.0
    uturn_turn_sign = 1.0
    fsm_state = "FOLLOWING"
    prev_left = None
    prev_right = None
    step_count = 0

    with NonBlockingTerminalKey() as term_key:
        try:
            while True:
                t0 = time.perf_counter()
                infer_fps = 1.0 / max(t0 - last_infer_time, 1e-6)
                last_infer_time = t0

                # Check for Space (pause/resume), C/V (direction), or Q (quit) in the SSH terminal
                key = term_key.read_key()
                if key == " ":
                    autopilot_active = not autopilot_active
                    reset_buffer_flag = True
                    if not autopilot_active:
                        robot.stop()
                    print(f"\nAutopilot: {'ACTIVE' if autopilot_active else 'PAUSED'}")
                elif key in ("c", "v"):
                    target_direction = "CW" if key == "c" else "CCW"
                    direction_changed_flag = True
                    print(f"\nTarget Direction set to: {target_direction}")
                elif key == "q":
                    print("\nQuit requested.")
                    break

                # Cancel any ongoing U-turn cleanly if the user switches target direction
                if direction_changed_flag:
                    direction_changed_flag = False
                    if fsm_state != "PAUSED":
                        fsm_state = "FOLLOWING"

                # Reset temporal buffer and toggle Python GC when pausing or resuming
                if reset_buffer_flag:
                    reset_buffer_flag = False
                    smooth_steer = 0.0
                    chicane_hold = 0.0
                    smooth_cw_prob = 0.5
                    prev_left = None
                    prev_right = None
                    fsm_state = "FOLLOWING"
                    controller.reset()
                    if autopilot_active:
                        gc.disable()
                    else:
                        gc.enable()
                        gc.collect()

                frame_gray = camera.value
                if frame_gray is None:
                    continue

                # Forward pass: [0:steer, 1:throttle, 2:left, 3:right, 4:recov_prob, 5:fut_t2, 6:fut_t4, 7:cw_prob]
                t_inf0 = time.perf_counter()
                pred = controller.predict(frame_gray)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                raw_steer_pred = float(pred[0])
                pred_throttle = float(np.clip(pred[1], MIN_THROTTLE, 1.0))
                recov_prob = float(pred[4])
                fut_t2 = float(pred[5])
                fut_t4 = float(pred[6])
                raw_cw_prob = float(pred[7])

                # Detect upcoming chicane S-reversals using t+2 and t+4 lookahead predictions
                max_delta = max(abs(fut_t2 - raw_steer_pred), abs(fut_t4 - raw_steer_pred))
                sign_flip = (raw_steer_pred * fut_t4 < -0.08) or (raw_steer_pred * fut_t2 < -0.08)
                instant_chicane = float(np.clip((max_delta - 0.35) / 0.90, 0.0, 1.0))
                if sign_flip:
                    instant_chicane = max(instant_chicane, 0.75)

                chicane_hold = max(instant_chicane, chicane_hold * 0.75)
                recov_factor = float(np.clip((recov_prob - 0.50) * 2.0, 0.0, 1.0))
                active_gain = STEER_GAIN * (1.0 + 0.15 * recov_factor)
                speed_scale = 1.0 - max(CHICANE_MAX_SLOWDOWN * chicane_hold, 0.25 * recov_factor)
                active_speed = MAX_SPEED * speed_scale

                raw_steer = float(np.clip(raw_steer_pred * active_gain, -1.0, 1.0))
                smooth_steer += STEER_SMOOTHING * (raw_steer - smooth_steer)

                # Smooth visual direction probability over ~5 frames (0.25 s) with safe uncertainty band
                smooth_cw_prob += 0.35 * (raw_cw_prob - smooth_cw_prob)
                detected_dir = "CW" if smooth_cw_prob > 0.78 else ("CCW" if smooth_cw_prob < 0.22 else "UNCERTAIN")

                # Finite state machine handling normal lane following and two-stage U-turns
                if not autopilot_active:
                    fsm_state = "PAUSED"
                    left_cmd, right_cmd = 0.0, 0.0
                else:
                    if fsm_state == "PAUSED":
                        fsm_state = "FOLLOWING"

                    if fsm_state == "FOLLOWING":
                        if detected_dir in ("CW", "CCW") and detected_dir != target_direction:
                            uturn_turn_sign = -1.0 if detected_dir == "CW" else 1.0
                            uturn_start_time = t0
                            chicane_hold = 0.0
                            fsm_state = "U_TURN_PIVOT"
                            controller.reset()
                            print(f"\n[U-TURN] Detected {detected_dir}, target is {target_direction} -> Turning around!")
                            left_cmd = uturn_turn_sign * UTURN_PIVOT_SPEED
                            right_cmd = -uturn_turn_sign * UTURN_PIVOT_SPEED
                        else:
                            left_cmd, right_cmd = compute_wheel_commands(smooth_steer, pred_throttle, speed_limit=active_speed)

                    elif fsm_state == "U_TURN_PIVOT":
                        if (t0 - uturn_start_time) >= UTURN_PIVOT_SEC:
                            controller.reset()
                            fsm_state = "U_TURN_ALIGN"
                        left_cmd = uturn_turn_sign * UTURN_PIVOT_SPEED
                        right_cmd = -uturn_turn_sign * UTURN_PIVOT_SPEED

                    else:
                        # U_TURN_ALIGN: spin slowly until target direction and centered lane are confirmed
                        aligned = (detected_dir == target_direction) and (abs(raw_steer_pred) < 0.38) and (recov_prob < 0.55)
                        if aligned or (t0 - uturn_start_time) >= UTURN_MAX_SEC:
                            controller.reset()
                            smooth_steer = raw_steer_pred
                            chicane_hold = 0.0
                            fsm_state = "FOLLOWING"
                            print(f"\n[U-TURN] Completed -> Resuming {target_direction} lane following.")
                            left_cmd, right_cmd = compute_wheel_commands(raw_steer_pred, pred_throttle, speed_limit=active_speed)
                        else:
                            left_cmd = uturn_turn_sign * UTURN_ALIGN_SPEED
                            right_cmd = -uturn_turn_sign * UTURN_ALIGN_SPEED

                # Send I2C motor commands only when wheel speeds actually change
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
                    telemetry_state["fsm_state"] = fsm_state
                    telemetry_state["target_dir"] = target_direction
                    telemetry_state["detected_dir"] = detected_dir
                    telemetry_state["cw_prob"] = smooth_cw_prob
                    telemetry_state["hz"] = infer_fps
                    telemetry_state["inf_ms"] = inf_ms
                    telemetry_state["steer"] = smooth_steer
                    telemetry_state["fut_steer"] = fut_t4
                    telemetry_state["speed_scale"] = speed_scale
                    telemetry_state["throttle"] = pred_throttle
                    telemetry_state["recov"] = recov_prob
                    telemetry_state["left"] = left_cmd
                    telemetry_state["right"] = right_cmd

                # Print live console telemetry every 4 steps (~5 Hz) to minimize terminal I/O overhead
                step_count += 1
                if step_count % 4 == 0:
                    print(
                        f"\r[{fsm_state:12s}] Tgt:{target_direction:3s} Det:{detected_dir:9s} "
                        f"(CW:{smooth_cw_prob * 100:4.0f}%) | Str:{smooth_steer:+.2f} Fut:{fut_t4:+.2f} "
                        f"Spd:{speed_scale * 100:3.0f}% | {infer_fps:.1f}Hz (Inf:{inf_ms:.0f}ms)   ",
                        end="",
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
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
import traitlets
import qwiic

# Importing the JetBot Robot library normally triggers a slow I2C bus scan across all addresses.
# Because the Waveshare MotorHAT is always fixed at address 0x60 (96 in decimal), we override
# qwiic.scan to return it immediately and save several seconds at startup
qwiic.scan = lambda: [96]
from jetbot import Robot

# Use 96x96 grayscale input because 96 is an exact multiple of 32 (yielding a clean 3x3 final
# feature map in MobileNetV3) while minimizing memory bandwidth and inference latency on Jetson Nano.
# With FRAME_STRIDE = 2, the 4 input slots sample [t-6, t-4, t-2, t], spanning 300 ms at 20 Hz
# with the exact same GPU inference cost as 4 consecutive frames
IMG_SIZE = 96
SEQ_LEN = 4
FRAME_STRIDE = 2

# All speed and steering constants match collect_real_data.py 1:1 to avoid any kinematic mismatch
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

# Run the control and inference loop at exactly 20 Hz to match the dataset capture rate,
# preserving the exact temporal spacing between frames inside the dilated ring buffer
CONTROL_HZ = 20.0
STREAM_PORT = 8080

# Resolve the trained V4 Dilated-Window Spatial MobileNetV3 weights relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
checkpoint_path = os.path.join(script_dir, "best_bc_mobilenetv3_seq96_v4.pth")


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
            squeeze_c = _make_divisible(exp_c // 4, 8)
            layers.append(SqueezeExcitation(exp_c, squeeze_c))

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


# Spatio-temporal Behavioral Cloning network preserving the 3x3 spatial feature grid (CoordConv)
# and including future_head (t+2, t+4) to anticipate chicane reversals and modulate entry speed
class MobileNetV3SmallSequentialBC(nn.Module):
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

    def forward(self, stacked_frames):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))
        raw_out = self.head(spatial_feats)

        # Bound outputs to valid physical ranges: steering/wheels in [-1, 1], throttle in [0, 1]
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        future_steer = torch.tanh(self.future_head(spatial_feats))
        return torch.cat([steering, throttle, wheels, recov_logit, future_steer], dim=1)


# Real-time inference wrapper managing the 7-frame ring buffer [t-6..t] and sampling
# 4 strided frames [t-6, t-4, t-2, t] on every 50 ms tick
class SpatialJetBotBCController:
    def __init__(self, ckpt_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN, frame_stride=FRAME_STRIDE):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size

        checkpoint = torch.load(ckpt_path, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint

        # Read seq_len and frame_stride from checkpoint metadata when present so inference matches training
        if isinstance(checkpoint, dict):
            self.seq_len = int(checkpoint.get("seq_len", seq_len))
            self.frame_stride = int(checkpoint.get("frame_stride", frame_stride))
        else:
            self.seq_len = seq_len
            self.frame_stride = frame_stride

        # Buffer stores (seq_len - 1) * frame_stride + 1 = 7 frames [t-6, ..., t]
        self.buffer_len = (self.seq_len - 1) * self.frame_stride + 1
        self.frame_buffer = deque(maxlen=self.buffer_len)

        self.model = MobileNetV3SmallSequentialBC(seq_len=self.seq_len).to(self.device)
        # Load all trained weights including future_head with strict=True verification
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    # Clears stale frames whenever autonomous driving is paused or resumed
    def reset(self):
        self.frame_buffer.clear()

    # Normalizes a 96x96 uint8 grayscale frame, updates the ring buffer, and runs strided inference
    def predict(self, frame_gray):
        frame_t = torch.from_numpy(frame_gray).to(self.device, dtype=torch.float32).div_(255.0)
        frame_t = (frame_t - 0.449) / 0.226

        # On the first frame after a reset, replicate it across all buffer slots to initialize the sequence
        if len(self.frame_buffer) == 0:
            for _ in range(self.buffer_len):
                self.frame_buffer.append(frame_t)
        else:
            self.frame_buffer.append(frame_t)

        # Slice indices [0, 2, 4, 6] -> [t-6, t-4, t-2, t] in chronological order
        buf_list = list(self.frame_buffer)
        strided_frames = [buf_list[i * self.frame_stride] for i in range(self.seq_len)]
        seq_tensor = torch.stack(strided_frames, dim=0).unsqueeze(0)  # Shape: (1, 4, 96, 96)

        with torch.no_grad():
            out = self.model(seq_tensor)[0]
            # Convert raw recovery logit into a [0, 1] probability matching the telemetry dashboard
            out_prob = out.clone()
            out_prob[4] = torch.sigmoid(out[4])

        return out_prob.cpu().numpy()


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
# Locking exposure time between 5 ms and 33.3 ms prevents the camera sensor from
# increasing shutter duration in shadows, which would drop the frame rate to 15 FPS and distort
# the temporal spacing inside our dilated ring buffer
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
    "fut_steer": 0.0,
    "throttle": 0.0,
    "recov": 0.0,
    "speed_scale": 1.0,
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
  <title>JetBot V4 Telemetry & Controls (No Video)</title>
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
    <h3 style="margin-top:0;">JetBot V4 Dilated-Window Control</h3>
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


# Main autonomous evaluation loop running V4 Dilated-Window MobileNetV3-Small on live 96x96 frames
def main():
    global autopilot_active, reset_buffer_flag

    # Load the 4-frame strided spatial neural network controller onto the Jetson GPU
    controller = SpatialJetBotBCController(
        checkpoint_path, img_size=(IMG_SIZE, IMG_SIZE), seq_len=SEQ_LEN, frame_stride=FRAME_STRIDE
    )
    span_ms = (controller.seq_len - 1) * controller.frame_stride * int(1000 / CONTROL_HZ)
    print(
        f"Loaded V4 Dilated Controller ({controller.seq_len}x{IMG_SIZE}x{IMG_SIZE}, "
        f"stride={controller.frame_stride}, span={span_ms}ms) on device: {controller.device}"
    )

    robot = Robot()
    camera = GstPipeGrayCamera(width=IMG_SIZE, height=IMG_SIZE, fps=30)
    web_server = start_web_server(STREAM_PORT)

    print("\n=== V4 DILATED-WINDOW MOBILENETV3-SMALL 96x96 EVALUATION (LOOKAHEAD SPEED CONTROL) ===")
    print(f"  Web Controls & Telemetry : (ip of the Jetbot Oled):{STREAM_PORT}")
    print("  Space                    : Pause / Resume autonomous driving (starts PAUSED)")
    print("  Key Q / Ctrl+C           : Quit evaluation\n")

    dt = 1.0 / CONTROL_HZ
    last_infer_time = time.perf_counter() - dt
    smooth_steer = 0.0
    chicane_hold = 0.0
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

                # When resuming or pausing, clear the 7-frame ring buffer and toggle Python GC
                # so garbage collection pauses never cause latency spikes during autonomous laps
                if reset_buffer_flag:
                    reset_buffer_flag = False
                    smooth_steer = 0.0
                    chicane_hold = 0.0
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

                # Run neural network forward pass on [t-6, t-4, t-2, t] and measure latency
                t_inf0 = time.perf_counter()
                pred = controller.predict(frame_gray)
                inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                raw_steer_pred = float(pred[0])
                recov_prob = float(pred[4])
                fut_t2 = float(pred[5])
                fut_t4 = float(pred[6])

                # Detect upcoming chicane S-reversals using the t+2 and t+4 lookahead predictions:
                # large steering delta or opposite sign between current and future steering triggers
                # a smooth speed reduction before entering the second chicane corner
                delta_t2 = abs(fut_t2 - raw_steer_pred)
                delta_t4 = abs(fut_t4 - raw_steer_pred)
                max_delta = max(delta_t2, delta_t4)
                sign_flip = (raw_steer_pred * fut_t4 < -0.08) or (raw_steer_pred * fut_t2 < -0.08)

                instant_chicane = np.clip((max_delta - 0.35) / 0.90, 0.0, 1.0)
                if sign_flip:
                    instant_chicane = max(instant_chicane, 0.75)

                # Attack immediately when a chicane reversal is spotted, decay smoothly over ~4 frames
                # so the robot does not accelerate prematurely mid-chicane
                chicane_hold = max(instant_chicane, chicane_hold * 0.75)

                recov_factor = np.clip((recov_prob - 0.50) * 2.0, 0.0, 1.0)
                active_gain = STEER_GAIN * (1.0 + 0.15 * recov_factor)

                speed_scale = 1.0 - max(CHICANE_MAX_SLOWDOWN * chicane_hold, 0.25 * recov_factor)
                active_speed = MAX_SPEED * speed_scale

                raw_steer = float(np.clip(raw_steer_pred * active_gain, -1.0, 1.0))
                smooth_steer += STEER_SMOOTHING * (raw_steer - smooth_steer)
                pred_throttle = float(np.clip(pred[1], MIN_THROTTLE, 1.0))

                raw_left, raw_right = compute_wheel_commands(smooth_steer, pred_throttle, speed_limit=active_speed)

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
                    telemetry_state["fut_steer"] = fut_t4
                    telemetry_state["throttle"] = pred_throttle
                    telemetry_state["recov"] = recov_prob
                    telemetry_state["speed_scale"] = speed_scale
                    telemetry_state["left"] = left_cmd
                    telemetry_state["right"] = right_cmd

                # Print live console telemetry every 4 steps (~5 Hz) to avoid terminal I/O overhead
                step_count += 1
                if step_count % 4 == 0:
                    print(
                        f"\r[{'RUN' if autopilot_active else 'PAUSE'}] "
                        f"Str:{smooth_steer:+.2f} Fut:{fut_t4:+.2f} Spd:{speed_scale*100:3.0f}% Rec:{recov_prob:.2f} | "
                        f"{infer_fps:.1f}Hz (Inf:{inf_ms:.0f}ms)   ",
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
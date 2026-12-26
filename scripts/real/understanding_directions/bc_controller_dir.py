from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Prevent OpenCV and PyTorch from competing for the 4 ARM cores on Jetson Nano
cv2.setNumThreads(0)
torch.set_num_threads(2)


# Custom Hardswish activation compatible with older PyTorch versions on Jetson Nano
class _Hardswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3.0, inplace=True) / 6.0


# Rounds channel counts to the nearest multiple of 8 matching torchvision's MobileNetV3 builder
def _make_divisible(v, divisor=8):
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# Standard Conv2d + BatchNorm2d + Activation block matching the v3 backbone state_dict keys (0, 1, 2)
class Conv2dNormActivation(nn.Sequential):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, groups=1, activation_layer=nn.ReLU):
        padding = (kernel_size - 1) // 2
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_c, eps=0.001, momentum=0.01),
        ]
        if activation_layer is not None:
            layers.append(activation_layer())
        super().__init__(*layers)


# Squeeze-and-Excitation channel attention module matching torchvision's fc1/fc2 state_dict keys
class SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv2d(squeeze_channels, input_channels, 1)

    def forward(self, x):
        scale = F.relu(self.fc1(self.avgpool(x)), inplace=True)
        if hasattr(F, "hardsigmoid"):
            scale = F.hardsigmoid(self.fc2(scale))
        else:
            scale = F.relu6(self.fc2(scale) + 3.0) / 6.0
        return x * scale


# MobileNetV3 inverted residual bottleneck block compatible with older Jetson PyTorch/torchvision
class InvertedResidual(nn.Module):
    def __init__(self, in_c, kernel, exp_c, out_c, use_se, nl, stride):
        super().__init__()
        self.use_res_connect = (stride == 1 and in_c == out_c)
        act = _Hardswish if nl == "HS" else nn.ReLU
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
def build_mobilenet_v3_small_features(in_channels=4):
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
    layers = [Conv2dNormActivation(in_channels, 16, kernel_size=3, stride=2, activation_layer=_Hardswish)]
    for in_c, k, exp_c, out_c, se, nl, s in cfg:
        layers.append(InvertedResidual(in_c, k, exp_c, out_c, se, nl, s))
    layers.append(Conv2dNormActivation(96, 576, kernel_size=1, activation_layer=_Hardswish))
    return nn.Sequential(*layers)


# Spatio-temporal MobileNetV3-Small v3 network with CoordConv, Lookahead, and CW/CCW Direction Head
class MobileNetV3SmallDirectionalBC(nn.Module):
    def __init__(self, seq_len=4):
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
            _Hardswish(),
            nn.Flatten(),
        )

        # Primary control head predicting [steering, throttle, left_wheel, right_wheel, recovery_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            _Hardswish(),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

        # Auxiliary multi-horizon lookahead head predicting future steering at [t+2, t+4]
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            _Hardswish(),
            nn.Linear(96, 2),
        )

        # Supervised spatial classifier reading the 3x3 feature map to distinguish CW (1) vs CCW (0)
        self.dir_head = nn.Sequential(
            nn.Conv2d(576, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            _Hardswish(),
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


# Real-time inference controller managing the 4-frame buffer and returning driving commands plus CW probability
class JetBotBCDirectionalController:
    def __init__(self, checkpoint_path="best_bc_mobilenetv3_seq96_v3_dir.pth", img_size=(96, 96), seq_len=4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.seq_len = seq_len
        self.frame_buffer = deque(maxlen=seq_len)

        # Pre-allocate stacked buffer and grayscale ImageNet normalization constants (mean=0.449, std=0.226)
        self.stacked_np = np.zeros((seq_len, img_size[1], img_size[0]), dtype=np.float32)
        self.inv_std = np.float32(1.0 / (255.0 * 0.226))
        self.mean_over_std = np.float32(0.449 / 0.226)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        self.model = MobileNetV3SmallDirectionalBC(seq_len=seq_len).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        torch.backends.cudnn.benchmark = False

        # Warm up CUDA kernels so the first autonomous frame does not stall
        with torch.no_grad():
            self.model(torch.zeros(1, seq_len, img_size[1], img_size[0], device=self.device))

    # Clears stale frames whenever autonomous driving is paused, resumed, or performing a U-turn
    def reset(self):
        self.frame_buffer.clear()

    # Converts a raw frame into normalized 96x96 float32 grayscale, updates the buffer, and runs inference
    def predict(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if (gray.shape[1], gray.shape[0]) != self.img_size:
            gray = cv2.resize(gray, self.img_size)
        norm_gray = gray.astype(np.float32) * self.inv_std - self.mean_over_std

        # On the first frame after a reset, replicate it across all 4 slots to initialize the sequence
        if len(self.frame_buffer) == 0:
            for _ in range(self.seq_len):
                self.frame_buffer.append(norm_gray)
        else:
            self.frame_buffer.append(norm_gray)

        np.stack(self.frame_buffer, axis=0, out=self.stacked_np)
        frames_tensor = torch.from_numpy(self.stacked_np).unsqueeze(0).to(self.device)

        with torch.no_grad():
            raw_out = self.model(frames_tensor).squeeze(0).cpu().numpy()

        # Convert raw recovery and direction logits into [0, 1] probabilities via sigmoid
        out = raw_out.astype(np.float32, copy=True)
        out[4] = 1.0 / (1.0 + np.exp(-raw_out[4]))
        out[7] = 1.0 / (1.0 + np.exp(-raw_out[7]))
        return out
from collections import deque
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Prevent OpenCV and PyTorch from fighting over the 4 ARM cores on Jetson Nano
cv2.setNumThreads(0)
torch.set_num_threads(2)


class _Hardswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3.0, inplace=True) / 6.0


def _make_divisible(v, divisor=8):
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class _ConvBNAct(nn.Sequential):
    def __init__(self, in_c, out_c, kernel_size=3, stride=1, groups=1, act="RE"):
        padding = (kernel_size - 1) // 2
        layers = [
            nn.Conv2d(in_c, out_c, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_c, eps=0.001, momentum=0.01),
        ]
        if act == "RE":
            layers.append(nn.ReLU(inplace=True))
        elif act == "HS":
            layers.append(_Hardswish())
        super().__init__(*layers)


class _SqueezeExcitation(nn.Module):
    def __init__(self, input_channels, squeeze_factor=4):
        super().__init__()
        squeeze_channels = _make_divisible(input_channels // squeeze_factor, 8)
        self.fc1 = nn.Conv2d(input_channels, squeeze_channels, 1)
        self.fc2 = nn.Conv2d(squeeze_channels, input_channels, 1)

    def forward(self, x):
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale), inplace=True)
        scale = F.hardsigmoid(self.fc2(scale)) if hasattr(F, "hardsigmoid") else (F.relu6(self.fc2(scale) + 3.0) / 6.0)
        return x * scale


class _InvertedResidual(nn.Module):
    def __init__(self, in_c, exp_c, out_c, k, s, use_se, act):
        super().__init__()
        self.use_res_connect = (s == 1 and in_c == out_c)
        layers = []
        if exp_c != in_c:
            layers.append(_ConvBNAct(in_c, exp_c, kernel_size=1, act=act))
        layers.append(_ConvBNAct(exp_c, exp_c, kernel_size=k, stride=s, groups=exp_c, act=act))
        if use_se:
            layers.append(_SqueezeExcitation(exp_c))
        layers.append(_ConvBNAct(exp_c, out_c, kernel_size=1, act=None))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res_connect else out


class _FallbackMobileNetV3Small(nn.Module):
    def __init__(self, in_channels=4):
        super().__init__()
        cfg = [
            (16, 16, 16, 3, 2, True, "RE"),
            (16, 72, 24, 3, 2, False, "RE"),
            (24, 88, 24, 3, 1, False, "RE"),
            (24, 96, 40, 5, 2, True, "HS"),
            (40, 240, 40, 5, 1, True, "HS"),
            (40, 240, 40, 5, 1, True, "HS"),
            (40, 120, 48, 5, 1, True, "HS"),
            (48, 144, 48, 5, 1, True, "HS"),
            (48, 288, 96, 5, 2, True, "HS"),
            (96, 576, 96, 5, 1, True, "HS"),
            (96, 576, 96, 5, 1, True, "HS"),
        ]
        layers = [_ConvBNAct(in_channels, 16, kernel_size=3, stride=2, act="HS")]
        for in_c, exp_c, out_c, k, s, use_se, act in cfg:
            layers.append(_InvertedResidual(in_c, exp_c, out_c, k, s, use_se, act))
        layers.append(_ConvBNAct(96, 576, kernel_size=1, stride=1, act="HS"))

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Identity()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=4):
        super().__init__()
        from torchvision import models

        if hasattr(models, "mobilenet_v3_small"):
            try:
                backbone = models.mobilenet_v3_small(weights=None)
            except TypeError:
                backbone = models.mobilenet_v3_small(pretrained=False)

            old_conv = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(
                in_channels=seq_len,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )
            feat_dim = backbone.classifier[0].in_features
            backbone.classifier = nn.Identity()
            self.visual_encoder = backbone
        else:
            self.visual_encoder = _FallbackMobileNetV3Small(in_channels=seq_len)
            feat_dim = 576

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            _Hardswish(),
            nn.Dropout(0.30),
            nn.Linear(128, 5),
        )

    def forward(self, stacked_frames):
        feats = self.visual_encoder(stacked_frames)
        raw_out = self.head(feats)

        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        return torch.cat([steering, throttle, wheels, recov_logit], dim=1)


class JetBotBCController:
    def __init__(self, checkpoint_path="best_bc_mobilenetv3_seq.pth", img_size=(224, 224), seq_len=4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.seq_len = seq_len
        self.frame_buffer = deque(maxlen=self.seq_len)

        # Pre-allocate stacked buffer to avoid repeated per-frame memory allocations
        self.stacked_np = np.zeros((self.seq_len, img_size[1], img_size[0]), dtype=np.float32)

        self.inv_std = np.float32(1.0 / (255.0 * 0.226))
        self.mean_over_std = np.float32(0.449 / 0.226)

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        weights = checkpoint.get("model_state_dict", checkpoint)

        self.model = MobileNetV3SmallSequentialBC(seq_len=self.seq_len)
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device)
        self.model.eval()

        torch.backends.cudnn.benchmark = False

        # Warm up CUDA kernels before autonomous driving starts
        with torch.no_grad():
            warmup = torch.zeros(1, self.seq_len, img_size[1], img_size[0], device=self.device)
            self.model(warmup)

        self.reset()

    def reset(self):
        self.frame_buffer.clear()

    def _preprocess_frame(self, frame):
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        if (gray.shape[1], gray.shape[0]) != self.img_size:
            gray = cv2.resize(gray, self.img_size)

        return gray.astype(np.float32) * self.inv_std - self.mean_over_std

    @torch.no_grad()
    def predict(self, frame):
        norm_gray = self._preprocess_frame(frame)

        if len(self.frame_buffer) == 0:
            for _ in range(self.seq_len):
                self.frame_buffer.append(norm_gray)
        else:
            self.frame_buffer.append(norm_gray)

        for i, f in enumerate(self.frame_buffer):
            self.stacked_np[i] = f

        frames_tensor = torch.from_numpy(self.stacked_np).unsqueeze(0).to(self.device)
        raw_out = self.model(frames_tensor).squeeze(0).cpu().numpy()
        recov_prob = float(1.0 / (1.0 + np.exp(-raw_out[4])))

        return np.array([
            float(raw_out[0]),
            float(raw_out[1]),
            float(raw_out[2]),
            float(raw_out[3]),
            recov_prob,
        ], dtype=np.float32)
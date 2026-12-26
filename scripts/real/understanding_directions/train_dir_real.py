import os
import math
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

# Training hyperparameters for the supervised CW/CCW visual direction classifier head on top of v3.
# All v3 driving and lookahead weights remain frozen so driving behavior is completely preserved
SEED = 42
IMG_SIZE = 96
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 2e-3
VAL_SPLIT = 0.20

SEQ_LEN = 4
LABEL_SMOOTHING = 0.03
SKIP_EPISODES = {"cw": set(), "ccw": {32, 33}}

# Resolve dataset directories and checkpoint paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(SCRIPT_DIR, "dataset_gray_cw"),
    os.path.join(SCRIPT_DIR, "dataset_gray_ccw"),
    os.path.join(SCRIPT_DIR, "dataset_gray_shadows_cw"),
    os.path.join(SCRIPT_DIR, "dataset_gray_shadows_ccw"),
]
BASE_MODEL_PATH = os.path.join(SCRIPT_DIR, "best_bc_mobilenetv3_seq96_v3.pth")
DIR_MODEL_PATH = os.path.join(SCRIPT_DIR, "best_bc_mobilenetv3_seq96_v3_dir.pth")
PLOT_PATH = os.path.join(SCRIPT_DIR, "training_curve_direction_head_v3.png")


# Seeds all random number generators for reproducible training and validation splits
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Rounds channel counts to the nearest multiple of 8 matching torchvision's MobileNetV3 builder
def _make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# Standard Conv2d + BatchNorm2d + Activation block matching torchvision's state_dict keys (0, 1, 2)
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


# MobileNetV3 inverted residual bottleneck block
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
            layers.append(SqueezeExcitation(exp_c, _make_divisible(exp_c // 4, 8)))
        layers.append(Conv2dNormActivation(exp_c, out_c, kernel_size=1, activation_layer=None))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_res_connect:
            out = out + x
        return out


# Builds the exact 13-stage MobileNetV3-Small feature extractor matching the v3 checkpoint
def build_mobilenet_v3_small_features(in_channels=SEQ_LEN):
    cfg = [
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


# Exact v3 Spatial-CoordConv + Multi-Horizon Lookahead architecture extended with a
# dedicated spatial CW/CCW direction classifier head reading the (B, 576, 3, 3) feature grid
class MobileNetV3SmallDirectionalBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        self.visual_features = build_mobilenet_v3_small_features(in_channels=seq_len)

        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 3),
            torch.linspace(-1.0, 1.0, 3),
        )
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
        # Supervised CW (1) vs CCW (0) spatial classifier reading the 3x3 feature grid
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

        raw_out = self.head(spatial_feats)
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        future_steer = torch.tanh(self.future_head(spatial_feats))
        dir_logit = self.dir_head(fmap)

        # Output layout (8 dims): [steer, throttle, left, right, recov_logit, fut_t2, fut_t4, dir_logit]
        return torch.cat([steering, throttle, wheels, recov_logit, future_steer, dir_logit], dim=1)


# Lightweight dataset serving 4-frame uint8 grayscale sequences from RAM cache
class JetBotFastDirectionDataset(Dataset):
    def __init__(self, samples, img_cache):
        self.samples = samples
        self.img_cache = img_cache

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        seq_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        return seq_u8, torch.tensor(sample["is_clockwise"], dtype=torch.float32)


# Applies batched GPU photometric and small affine augmentations (no horizontal flip so CW/CCW stays true)
@torch.no_grad()
def gpu_augment_and_normalize(seq_u8, is_train=True):
    seq = seq_u8.float().div_(255.0)
    bsz, _, h, w = seq.shape
    device = seq.device

    if is_train:
        b = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.75, 1.25)
        c = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.75, 1.25)
        gamma = torch.empty((bsz, 1, 1, 1), device=device).uniform_(0.85, 1.15)

        seq = (seq * b).clamp_(0.0, 1.0)
        mean = seq.mean(dim=(2, 3), keepdim=True)
        seq = ((seq - mean) * c + mean).clamp_(0.0, 1.0).pow(gamma)

        angles = torch.empty(bsz, device=device).uniform_(-2.5, 2.5) * (math.pi / 180.0)
        inv_scales = 1.0 / torch.empty(bsz, device=device).uniform_(0.97, 1.03)
        tx = torch.empty(bsz, device=device).uniform_(-2.5, 2.5) * (2.0 / float(w))
        ty = torch.empty(bsz, device=device).uniform_(-2.5, 2.5) * (2.0 / float(h))

        cos_a, sin_a = torch.cos(angles) * inv_scales, torch.sin(angles) * inv_scales
        theta = torch.zeros((bsz, 2, 3), device=device, dtype=seq.dtype)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos_a, -sin_a, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin_a, cos_a, ty

        grid = F.affine_grid(theta, seq.size(), align_corners=False)
        seq = F.grid_sample(seq - 0.45, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.45

    return (seq - 0.449) / 0.226


# Builds contiguous 4-frame sliding windows across all datasets, caches unique frames in RAM,
# and splits episodes (or contiguous tail blocks for short folders) into train and validation sets
def build_direction_samples(dataset_dirs):
    episodes_by_stratum = {}
    img_cache = {}

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"Skipping missing dataset: {d_dir}")
            continue

        is_shadow_ds = "shadows" in os.path.basename(d_dir).lower()
        df = pd.read_csv(csv_file)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            dir_str = str(direction).strip().lower()
            if not is_shadow_ds and int(ep_id) in SKIP_EPISODES.get(dir_str, set()):
                continue

            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN:
                continue

            is_cw = 1.0 if dir_str == "cw" else 0.0
            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group)):
                if int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"]) > SEQ_LEN + 1:
                    continue

                img_paths = []
                for k in range(t - SEQ_LEN + 1, t + 1):
                    full_path = os.path.join(d_dir, group.loc[k, "image_path"])
                    img_paths.append(full_path)
                    if full_path not in img_cache:
                        img = Image.open(full_path).convert("L")
                        if img.size != (IMG_SIZE, IMG_SIZE):
                            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
                        img_cache[full_path] = torch.from_numpy(np.array(img, dtype=np.uint8))

                ep_windows.append({"img_paths": img_paths, "is_clockwise": is_cw})

            if ep_windows:
                episodes_by_stratum.setdefault((os.path.basename(d_dir), dir_str), []).append(ep_windows)

    if not episodes_by_stratum:
        raise RuntimeError("No valid sequence episodes found! Check dataset folders.")

    rng = random.Random(SEED)
    train_samples, val_samples = [], []
    purge_gap = 15

    for _, ep_list in sorted(episodes_by_stratum.items()):
        if len(ep_list) >= 3:
            rng.shuffle(ep_list)
            n_val_ep = max(1, int(len(ep_list) * VAL_SPLIT))
            val_samples.extend([w for ep in ep_list[:n_val_ep] for w in ep])
            train_samples.extend([w for ep in ep_list[n_val_ep:] for w in ep])
        else:
            # Contiguous block split with purge gap when a folder has only 1-2 long episodes
            for ep in ep_list:
                split_idx = int(len(ep) * (1.0 - VAL_SPLIT))
                if split_idx > purge_gap + 10:
                    train_samples.extend(ep[: split_idx - purge_gap])
                    val_samples.extend(ep[split_idx:])
                else:
                    train_samples.extend(ep)

    rng.shuffle(train_samples)
    cw_train = sum(1 for w in train_samples if w["is_clockwise"] > 0.5)
    print(f"Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames in RAM.")
    print(f"Train windows: {len(train_samples)} ({cw_train} CW / {len(train_samples) - cw_train} CCW) | Val windows: {len(val_samples)}")
    return train_samples, val_samples, img_cache


# Main training entry point that freezes v3 driving weights and trains only dir_head
def train():
    set_seed(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.backends.cudnn.benchmark = use_cuda
    print(f"Training v3 Spatial Visual CW/CCW Direction Head on: {device}")

    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(f"Base v3 driving checkpoint not found: {BASE_MODEL_PATH}")

    train_samples, val_samples, img_cache = build_direction_samples(DATASET_DIRS)
    train_loader = DataLoader(JetBotFastDirectionDataset(train_samples, img_cache), batch_size=BATCH_SIZE, shuffle=True, pin_memory=use_cuda)
    val_loader = DataLoader(JetBotFastDirectionDataset(val_samples, img_cache), batch_size=BATCH_SIZE, shuffle=False, pin_memory=use_cuda)

    base_ckpt = torch.load(BASE_MODEL_PATH, map_location=device, weights_only=False)
    model = MobileNetV3SmallDirectionalBC(seq_len=SEQ_LEN).to(device)
    missing, unexpected = model.load_state_dict(base_ckpt.get("model_state_dict", base_ckpt), strict=False)
    non_dir_missing = [k for k in missing if not k.startswith("dir_head.")]
    if non_dir_missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch! Missing: {non_dir_missing}, Unexpected: {unexpected}")

    # Freeze all v3 driving & lookahead modules so driving behavior remains 100% unchanged
    for module in (model.visual_features, model.spatial_neck, model.head, model.future_head):
        for param in module.parameters():
            param.requires_grad = False

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.dir_head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_val_acc = 0.0
    val_acc_hist = []

    for epoch in range(1, EPOCHS + 1):
        model.visual_features.eval()
        model.spatial_neck.eval()
        model.head.eval()
        model.future_head.eval()
        model.dir_head.train()

        train_loss_sum = 0.0
        for seq_u8, targets in train_loader:
            seq_u8 = seq_u8.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            frames = gpu_augment_and_normalize(seq_u8, is_train=True)
            smooth_targets = targets * (1.0 - 2.0 * LABEL_SMOOTHING) + LABEL_SMOOTHING

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                with torch.no_grad():
                    fmap = model.visual_features(frames)
                loss = criterion(model.dir_head(fmap).squeeze(1), smooth_targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += loss.item() * frames.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)

        # Evaluate validation BCE loss and CW/CCW classification accuracy
        model.eval()
        val_loss_sum = 0.0
        correct = 0
        with torch.no_grad():
            for seq_u8, targets in val_loader:
                seq_u8 = seq_u8.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                preds = model(gpu_augment_and_normalize(seq_u8, is_train=False))
                val_loss_sum += criterion(preds[:, 7], targets).item() * seq_u8.size(0)
                correct += ((torch.sigmoid(preds[:, 7]) > 0.5).float() == targets).sum().item()

        n_val = len(val_loader.dataset)
        val_loss = val_loss_sum / n_val
        val_acc = correct / n_val
        scheduler.step()
        val_acc_hist.append(val_acc * 100.0)

        saved_tag = ""
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "seq_len": SEQ_LEN,
                "img_size": IMG_SIZE,
                "arch": "mobilenet_v3_small_spatial3x3_gray_dir",
                "model_state_dict": model.state_dict(),
                "dir_val_acc": val_acc,
            }, DIR_MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Train BCE: {train_loss:.4f} | "
            f"Val BCE: {val_loss:.4f} | Dir Val Acc: {val_acc * 100:.2f}%{saved_tag}"
        )

    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), val_acc_hist, label="Validation CW/CCW Accuracy (%)", color="#00aa55", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Supervised v3 Spatial Visual Direction Head (CW=1 vs CCW=0) Accuracy")
    plt.ylim(50, 102)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Direction-aware v3 checkpoint saved to: {DIR_MODEL_PATH}")


if __name__ == "__main__":
    train()
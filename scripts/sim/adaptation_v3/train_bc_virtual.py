import os
import random
import argparse
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torchvision.transforms.functional as TF

# Command-line argument to train on CW, CCW, or both virtual datasets
parser = argparse.ArgumentParser(description="Train virtual MobileNetV3-Small v3 (Spatial + Lookahead) BC model.")
parser.add_argument(
    "--dir",
    type=str,
    default="both",
    choices=["cw", "ccw", "both"],
    help="Which dataset(s) to train on: 'cw', 'ccw', or 'both' (default).",
)
args = parser.parse_args()
TRAIN_DIR_MODE = args.dir

# Main training hyperparameters aligned with train_bc_real.py (v3)
SEED = 42
IMG_SIZE = 96
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 2.0e-4
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 1.5e-3
VAL_SPLIT = 0.20

SEQ_LEN = 4
TEMPORAL_INERTIA_DROP = 0.30    # Applied ONLY on steady/straight segments to prevent straight-line weaving
LOOKAHEAD_STEPS = (2, 4)        # Auxiliary future steering targets at t+2 (100 ms) and t+4 (200 ms) at 20 Hz
LABEL_SMOOTHING = 0.05

# Resolve dataset directories and output artifacts relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
if TRAIN_DIR_MODE == "both":
    DATASET_DIRS = [
        os.path.join(script_dir, "bc_dataset_gray_cw"),
        os.path.join(script_dir, "bc_dataset_gray_ccw"),
    ]
else:
    DATASET_DIRS = [os.path.join(script_dir, f"bc_dataset_gray_{TRAIN_DIR_MODE}")]

MODEL_PATH = os.path.join(script_dir, f"best_bc_mobilenetv3_seq96_virtual_v3_{TRAIN_DIR_MODE}.pth")
PLOT_PATH = os.path.join(script_dir, f"training_curve_virtual_v3_{TRAIN_DIR_MODE}.png")


# Fixes RNG seeds and enables TF32/cuDNN benchmarking for fast, reproducible runs
def configure_runtime(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


# Dataset serving 4-frame grayscale sequences, current targets, and multi-horizon lookahead steering
class JetBotGraySequenceDataset(Dataset):
    def __init__(self, samples, img_cache, device, is_train=True):
        self.samples = samples
        self.img_cache = img_cache
        self.device = device
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    # Samples one set of photometric and affine parameters shared across all 4 frames in the sequence
    def _get_consistent_aug_params(self):
        brightness = random.uniform(0.75, 1.25)
        contrast = random.uniform(0.75, 1.25)
        gamma = random.uniform(0.85, 1.15)
        angle = random.uniform(-2.5, 2.5)
        tx = random.uniform(-2.5, 2.5)
        ty = random.uniform(-2.5, 2.5)
        scale = random.uniform(0.97, 1.03)
        return brightness, contrast, gamma, angle, (tx, ty), scale

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target = sample["target"].copy()
        future_steer = sample["future_steer"].copy()

        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked_frames = frames_u8.float().div_(255.0)

        if self.is_train:
            # Break temporal inertia ONLY on steady straights/curves (steer change < 0.35)
            steer_change = abs(float(target[0]) - sample["start_steer"])
            if steer_change < 0.35 and random.random() < TEMPORAL_INERTIA_DROP:
                stacked_frames = stacked_frames[-1:].repeat(SEQ_LEN, 1, 1)

            brightness, contrast, gamma, angle, translate, scale = self._get_consistent_aug_params()

            # Apply identical transforms across the temporal stack to preserve inter-frame motion cues
            seq_4d = stacked_frames.unsqueeze(1)
            seq_4d = TF.adjust_brightness(seq_4d, brightness)
            seq_4d = TF.adjust_contrast(seq_4d, contrast)
            seq_4d = TF.adjust_gamma(seq_4d, gamma=gamma)
            seq_4d = TF.affine(
                seq_4d,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                fill=0.45,
            )

            # Horizontal mirror balances left/right turns and flips both current and lookahead targets
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]                   # Invert current steering
                target[2], target[3] = target[3], target[2]  # Swap left/right wheel speeds
                future_steer = -future_steer             # Invert future lookahead steering

            stacked_frames = seq_4d.squeeze(1)

        # Normalize using ImageNet grayscale-equivalent statistics matching test_virtual_v3.py
        stacked_frames = (stacked_frames - 0.449) / 0.226
        return (
            stacked_frames,
            torch.from_numpy(target).to(self.device),
            torch.from_numpy(future_steer).to(self.device),
        )


# Spatio-temporal MobileNetV3-Small with 3x3 CoordConv neck and multi-horizon lookahead head (t+2, t+4)
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        # Replace the 3-channel RGB stem with a seq_len grayscale stem initialized from averaged RGB weights
        old_conv = backbone.features[0][0]
        new_conv = nn.Conv2d(
            in_channels=seq_len,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False,
        )
        with torch.no_grad():
            gray_weight = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(gray_weight.repeat(1, seq_len, 1, 1) * (3.0 / float(seq_len)))
        backbone.features[0][0] = new_conv

        self.visual_features = backbone.features

        # Normalized 2D coordinate grid (y_horizon, x_lateral) preserving spatial awareness on the 3x3 map
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 3),
            torch.linspace(-1.0, 1.0, 3),
            indexing="ij",
        )
        self.register_buffer("coord_grid", torch.stack([gy, gx], dim=0).unsqueeze(0))

        self.spatial_neck = nn.Sequential(
            nn.Conv2d(576 + 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
        )

        # Primary control head: [steering, throttle, left_wheel, right_wheel, recovery_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

        # Auxiliary multi-horizon lookahead head: [steer_{t+2}, steer_{t+4}]
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, len(LOOKAHEAD_STEPS)),
        )

    def forward(self, stacked_frames, return_aux=False):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))

        raw_out = self.head(spatial_feats)
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        out = torch.cat([steering, throttle, wheels, recov_logit], dim=1)

        if return_aux:
            future_steer = torch.tanh(self.future_head(spatial_feats))
            return out, future_steer
        return out


# Builds contiguous sequence+lookahead windows, caches uint8 frames in VRAM, and splits stratified by (dir, recovery)
def build_sequence_samples(dataset_dirs, device):
    episodes_by_stratum = {}
    img_cache = {}
    max_future = max(LOOKAHEAD_STEPS)

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"[WARNING] '{csv_file}' not found, skipping.")
            continue

        df = pd.read_csv(csv_file)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)
        print(f"Loaded {len(df)} active rows from: {csv_file}")

        for (direction, _), group in df.groupby(["direction", "episode_id"], sort=False):
            dir_key = str(direction).strip().lower()
            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN + max_future:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group) - max_future):
                # Reject windows spanning dropped/paused frames to keep temporal spacing uniform
                hist_span = int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"])
                fut_span = int(group.loc[t + max_future, "frame_idx"] - group.loc[t, "frame_idx"])
                if hist_span > SEQ_LEN + 1 or fut_span > max_future + 2:
                    continue

                img_paths = []
                for k in range(t - SEQ_LEN + 1, t + 1):
                    full_path = os.path.join(d_dir, group.loc[k, "image_path"])
                    img_paths.append(full_path)

                    if full_path not in img_cache:
                        img = Image.open(full_path).convert("L")
                        if img.size != (IMG_SIZE, IMG_SIZE):
                            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
                        img_cache[full_path] = torch.from_numpy(np.array(img, dtype=np.uint8)).to(device)

                target = group.loc[
                    t,
                    ["steering", "throttle", "left_speed", "right_speed", "is_recovery"],
                ].to_numpy(dtype=np.float32)

                start_steer = float(group.loc[t - SEQ_LEN + 1, "steering"])
                future_steer = np.array(
                    [float(group.loc[t + step, "steering"]) for step in LOOKAHEAD_STEPS],
                    dtype=np.float32,
                )

                ep_windows.append({
                    "img_paths": img_paths,
                    "target": target,
                    "start_steer": start_steer,
                    "future_steer": future_steer,
                })

            if ep_windows:
                is_recov_ep = int(group["is_recovery"].mean() > 0.5)
                stratum = (dir_key, is_recov_ep)
                episodes_by_stratum.setdefault(stratum, []).append(ep_windows)

    if not episodes_by_stratum:
        raise RuntimeError(f"No valid sequence episodes found in: {dataset_dirs}")

    # Stratified episode-level split prevents leakage while balancing CW/CCW and normal/recovery episodes
    rng = random.Random(SEED)
    train_episodes, val_episodes = [], []
    for _, ep_list in sorted(episodes_by_stratum.items()):
        rng.shuffle(ep_list)
        if len(ep_list) == 1:
            train_episodes.extend(ep_list)
        else:
            n_val_ep = max(1, int(len(ep_list) * VAL_SPLIT))
            val_episodes.extend(ep_list[:n_val_ep])
            train_episodes.extend(ep_list[n_val_ep:])

    # Fallback contiguous split if no stratum had more than one episode
    if not val_episodes:
        ep = train_episodes.pop()
        split_idx = int(len(ep) * (1.0 - VAL_SPLIT))
        train_samples = [w for e in train_episodes for w in e] + ep[:split_idx]
        val_samples = ep[split_idx:]
    else:
        train_samples = [w for ep in train_episodes for w in ep]
        val_samples = [w for ep in val_episodes for w in ep]

    rng.shuffle(train_samples)
    total_episodes = len(train_episodes) + len(val_episodes)
    vram_mb = (len(img_cache) * IMG_SIZE * IMG_SIZE) / (1024.0 * 1024.0)
    print(f"Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames in VRAM ({vram_mb:.1f} MB).")
    print(f"Episodes loaded: {total_episodes} ({len(train_episodes)} train / {len(val_episodes)} val)")
    print(f"Train windows: {len(train_samples)} | Val windows: {len(val_samples)}")
    return train_samples, val_samples, img_cache


# Multi-task loss upweighting steering and lookahead predictions during sharp chicane transitions
class MultiTaskBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        self.smooth_l1_elem = nn.SmoothL1Loss(beta=0.045, reduction="none")
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.045)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = label_smoothing

    def forward(self, preds, targets, future_preds, future_targets):
        # Upweight samples where steering changes sharply in the near future (t+2)
        upcoming_jerk = torch.abs(future_targets[:, 0] - targets[:, 0])
        chicane_weight = 1.0 + 2.0 * torch.clamp(upcoming_jerk, 0.0, 1.75)

        raw_steer_loss = self.smooth_l1_elem(preds[:, 0], targets[:, 0])
        loss_steer = torch.mean(raw_steer_loss * chicane_weight)

        raw_fut_loss = self.smooth_l1_elem(future_preds, future_targets).mean(dim=1)
        loss_future = torch.mean(raw_fut_loss * chicane_weight)

        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])

        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)

        return (
            (2.5 * loss_steer)
            + (1.0 * loss_future)
            + (0.5 * loss_throt)
            + (0.6 * loss_wheels)
            + (0.3 * loss_recov)
        )


def train():
    configure_runtime(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Training Virtual v3 Spatial MobileNetV3-Small (4x{IMG_SIZE}x{IMG_SIZE} Gray | {TRAIN_DIR_MODE.upper()}) on: {gpu_name}")

    train_samples, val_samples, img_cache = build_sequence_samples(DATASET_DIRS, device)
    train_loader = DataLoader(
        JetBotGraySequenceDataset(train_samples, img_cache, device=device, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        JetBotGraySequenceDataset(val_samples, img_cache, device=device, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(device)
    criterion = MultiTaskBCLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    # Linear warmup followed by cosine decay down to 1e-6
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6),
        ],
        milestones=[WARMUP_EPOCHS],
    )

    best_control_metric = float("inf")
    train_history, val_history = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_train = 0.0
        for frames, targets, future_targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                preds, future_preds = model(frames, return_aux=True)
                loss = criterion(preds, targets, future_preds, future_targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_train += loss.item() * frames.size(0)

        epoch_train_loss = running_train / len(train_loader.dataset)

        # Evaluate validation loss, physical control MAEs, and recovery classification accuracy in FP32
        model.eval()
        running_val = running_steer_mae = running_fut_mae = running_throt_mae = 0.0
        running_recov_correct = 0
        with torch.no_grad():
            for frames, targets, future_targets in val_loader:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    preds, future_preds = model(frames, return_aux=True)
                    loss = criterion(preds, targets, future_preds, future_targets)
                running_val += loss.item() * frames.size(0)
                running_steer_mae += torch.abs(preds[:, 0].float() - targets[:, 0]).sum().item()
                running_fut_mae += torch.abs(future_preds.float() - future_targets).mean(dim=1).sum().item()
                running_throt_mae += torch.abs(preds[:, 1].float() - targets[:, 1]).sum().item()
                recov_pred = (torch.sigmoid(preds[:, 4].float()) > 0.5).float()
                running_recov_correct += (recov_pred == targets[:, 4]).sum().item()

        n_val = len(val_loader.dataset)
        epoch_val_loss = running_val / n_val
        steer_mae = running_steer_mae / n_val
        fut_mae = running_fut_mae / n_val
        throt_mae = running_throt_mae / n_val
        recov_acc = running_recov_correct / n_val

        # Weighted checkpoint metric prioritizing steering accuracy alongside lookahead and throttle
        control_metric = steer_mae + 0.30 * fut_mae + 0.50 * throt_mae
        scheduler.step()

        train_history.append(epoch_train_loss)
        val_history.append(epoch_val_loss)

        saved_tag = ""
        if control_metric < best_control_metric:
            best_control_metric = control_metric
            torch.save({
                "epoch": epoch,
                "seq_len": SEQ_LEN,
                "img_size": IMG_SIZE,
                "dir_mode": TRAIN_DIR_MODE,
                "arch": "mobilenet_v3_small_spatial3x3_gray_v3",
                "model_state_dict": model.state_dict(),
                "val_loss": epoch_val_loss,
                "steer_mae": steer_mae,
                "fut_mae": fut_mae,
                "throt_mae": throt_mae,
                "recov_acc": recov_acc,
            }, MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
            f"Train: {epoch_train_loss:.4f} | "
            f"Val: {epoch_val_loss:.4f} | "
            f"Steer MAE: {steer_mae:.4f} | "
            f"Fut MAE: {fut_mae:.4f} | "
            f"Throt MAE: {throt_mae:.4f} | "
            f"RecAcc: {recov_acc * 100:.1f}%{saved_tag}"
        )

    # Save training and validation loss curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), train_history, label="Train Multi-Task Loss", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), val_history, label="Val Multi-Task Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Virtual v3 MobileNetV3-Small (4x{IMG_SIZE}x{IMG_SIZE} Gray | {TRAIN_DIR_MODE.upper()})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
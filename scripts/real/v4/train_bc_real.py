import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torchvision.transforms.functional as TF

# Core training hyperparameters for the V4 dilated-window Behavioral Cloning model.
# Using 96x96 grayscale input yields a clean 3x3 spatial grid while maximizing GPU throughput
SEED = 42
IMG_SIZE = 96
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 2.0e-4
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 1.5e-3
VAL_SPLIT = 0.20

# Temporal skip stride samples [t-6, t-4, t-2, t] across a 300 ms window at 20 Hz.
# Inertia drop is applied only on steady segments so rapid chicane reversals preserve angular velocity
SEQ_LEN = 4
FRAME_STRIDE = 2
TEMPORAL_INERTIA_DROP = 0.30
LOOKAHEAD_STEPS = (2, 4)
LABEL_SMOOTHING = 0.05

# Exclude CCW episodes 32 and 33 because over 81% of their frames have zero steering
SKIP_EPISODES = {"cw": set(), "ccw": {32, 33}}

# Resolve dataset directories and output artifacts relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(SCRIPT_DIR, "dataset_gray_cw"),
    os.path.join(SCRIPT_DIR, "dataset_gray_ccw"),
]
MODEL_PATH = os.path.join(SCRIPT_DIR, "best_bc_mobilenetv3_seq96_v4.pth")
PLOT_PATH = os.path.join(SCRIPT_DIR, "training_curve_mobilenetv3_seq96_v4.png")


# Seeds all random number generators and enables cuDNN/TF32 acceleration on CUDA GPUs
def configure_runtime(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


# PyTorch Dataset reading 4-frame dilated uint8 grayscale sequences directly from VRAM cache
# and applying temporally consistent photometric and geometric augmentations on GPU
class JetBotGraySequenceDataset(Dataset):
    def __init__(self, samples, img_cache, device, is_train=True):
        self.samples = samples
        self.img_cache = img_cache
        self.device = device
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target = sample["target"].copy()
        future_steer = sample["future_steer"].copy()

        # Stack the 4 strided VRAM-cached uint8 frames [t-6, t-4, t-2, t] and scale to [0, 1]
        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked_frames = frames_u8.float().div_(255.0)

        if self.is_train:
            # Break temporal inertia ONLY on steady straights/curves (steer delta < 0.35 over 300 ms)
            if abs(float(target[0]) - sample["start_steer"]) < 0.35 and random.random() < TEMPORAL_INERTIA_DROP:
                stacked_frames = stacked_frames[-1:].repeat(SEQ_LEN, 1, 1)

            # Sample one set of illumination and camera-vibration parameters for the whole 4-frame window
            b = random.uniform(0.75, 1.25)
            c = random.uniform(0.75, 1.25)
            gamma = random.uniform(0.85, 1.15)
            angle = random.uniform(-2.5, 2.5)
            translate = (random.uniform(-2.5, 2.5), random.uniform(-2.5, 2.5))
            scale = random.uniform(0.97, 1.03)

            # Reshape (4, H, W) -> (4, 1, H, W) so torchvision treats frames as single-channel images
            seq_4d = stacked_frames.unsqueeze(1)
            seq_4d = TF.adjust_brightness(seq_4d, b)
            seq_4d = TF.adjust_contrast(seq_4d, c)
            seq_4d = TF.adjust_gamma(seq_4d, gamma=gamma)
            # Fill affine borders with neutral mid-gray (0.45) so padding is never mistaken for track edges
            seq_4d = TF.affine(seq_4d, angle=angle, translate=translate, scale=scale, shear=[0.0, 0.0], fill=0.45)

            # Mirroring horizontally requires negating steering/lookahead targets and swapping wheel speeds
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]
                target[2], target[3] = target[3], target[2]
                future_steer = -future_steer

            stacked_frames = seq_4d.squeeze(1)

        # Normalize pixel intensities using grayscale ImageNet statistics matching eval_bc_real.py
        stacked_frames = (stacked_frames - 0.449) / 0.226
        return (
            stacked_frames,
            torch.from_numpy(target).to(self.device),
            torch.from_numpy(future_steer).to(self.device),
        )


# Spatio-temporal Behavioral Cloning network preserving the 3x3 spatial feature grid (CoordConv)
# instead of destroying left/right and near/far geometry via global average pooling
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        # Adapt the first 3-channel RGB conv layer to seq_len grayscale channels while preserving gain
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

        # Keep the 3x3 spatial feature extractor (row 0 = far horizon, row 2 = near bumper)
        self.visual_features = backbone.features

        # Normalized 2D coordinate grid (y_horizon, x_lateral) in [-1, 1] concatenated to the 3x3 map
        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 3), torch.linspace(-1.0, 1.0, 3), indexing="ij")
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

        # Auxiliary multi-horizon head predicting future steering at [t+2, t+4]
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, len(LOOKAHEAD_STEPS)),
        )

    def forward(self, stacked_frames, return_aux=False):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))

        # Bound outputs to valid physical ranges: steering/wheels in [-1, 1], throttle in [0, 1]
        raw_out = self.head(spatial_feats)
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        out = torch.cat([steering, throttle, wheels, recov_logit], dim=1)

        if return_aux:
            return out, torch.tanh(self.future_head(spatial_feats))
        return out


# Builds all dilated sliding windows [t-6, t-4, t-2, t], caches unique frames in VRAM,
# and performs an episode-level split stratified by driving direction and recovery type
def build_sequence_samples(dataset_dirs, device):
    episodes_by_stratum = {}
    img_cache = {}
    hist_offset = (SEQ_LEN - 1) * FRAME_STRIDE
    max_future = max(LOOKAHEAD_STEPS)

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"Warning: '{csv_file}' not found, skipping.")
            continue

        df = pd.read_csv(csv_file)
        # Filter out stationary frames below the 0.05 throttle deadband
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        # Group strictly by (direction, episode_id) so windows never cross resets or direction changes
        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            dir_key = str(direction).strip().lower()
            if int(ep_id) in SKIP_EPISODES.get(dir_key, set()):
                continue

            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < hist_offset + 1 + max_future:
                continue

            ep_windows = []
            for t in range(hist_offset, len(group) - max_future):
                # Skip windows spanning dropped frames across either history [t-6..t] or lookahead [t..t+4]
                hist_span = int(group.loc[t, "frame_idx"] - group.loc[t - hist_offset, "frame_idx"])
                fut_span = int(group.loc[t + max_future, "frame_idx"] - group.loc[t, "frame_idx"])
                if hist_span > hist_offset + 2 or fut_span > max_future + 2:
                    continue

                # Sample [t-6, t-4, t-2, t] in chronological order (oldest -> newest)
                frame_indices = [t - (SEQ_LEN - 1 - i) * FRAME_STRIDE for i in range(SEQ_LEN)]
                img_paths = [os.path.join(d_dir, group.loc[k, "image_path"]) for k in frame_indices]
                for p in img_paths:
                    if p not in img_cache:
                        img = Image.open(p).convert("L")
                        if img.size != (IMG_SIZE, IMG_SIZE):
                            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
                        img_cache[p] = torch.from_numpy(np.array(img, dtype=np.uint8)).to(device)

                ep_windows.append({
                    "img_paths": img_paths,
                    "target": group.loc[
                        t, ["steering", "throttle", "left_speed", "right_speed", "is_recovery"]
                    ].to_numpy(dtype=np.float32),
                    "start_steer": float(group.loc[t - hist_offset, "steering"]),
                    "future_steer": np.array(
                        [float(group.loc[t + s, "steering"]) for s in LOOKAHEAD_STEPS], dtype=np.float32
                    ),
                })

            if ep_windows:
                stratum = (dir_key, int(group["is_recovery"].mean() > 0.5))
                episodes_by_stratum.setdefault(stratum, []).append(ep_windows)

    if not episodes_by_stratum:
        raise RuntimeError("No valid sequence episodes found! Check dataset_gray_cw and dataset_gray_ccw.")

    # Stratify split by both driving direction AND episode type (normal vs recovery)
    rng = random.Random(SEED)
    train_episodes, val_episodes = [], []
    for _, ep_list in sorted(episodes_by_stratum.items()):
        rng.shuffle(ep_list)
        n_val = max(1, int(len(ep_list) * VAL_SPLIT))
        val_episodes.extend(ep_list[:n_val])
        train_episodes.extend(ep_list[n_val:])

    train_samples = [w for ep in train_episodes for w in ep]
    val_samples = [w for ep in val_episodes for w in ep]
    rng.shuffle(train_samples)

    vram_mb = (len(img_cache) * IMG_SIZE * IMG_SIZE) / (1024.0 * 1024.0)
    span_ms = (SEQ_LEN - 1) * FRAME_STRIDE * 50
    print(f"Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames in VRAM ({vram_mb:.1f} MB).")
    print(f"Episodes: {len(train_episodes) + len(val_episodes)} ({len(train_episodes)} train / {len(val_episodes)} val)")
    print(f"Dilated window: {SEQ_LEN} frames x stride {FRAME_STRIDE} (span = {span_ms} ms)")
    print(f"Train windows: {len(train_samples)} | Val windows: {len(val_samples)}")
    return train_samples, val_samples, img_cache


# Multi-task loss that amplifies gradients up to 4.5x on rapid chicane steering reversals
# (measured via |steer_{t+2} - steer_t|) so counter-steering happens without phase lag
class MultiTaskBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        self.smooth_l1_elem = nn.SmoothL1Loss(beta=0.045, reduction="none")
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.045)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = label_smoothing

    def forward(self, preds, targets, future_preds, future_targets):
        upcoming_jerk = torch.abs(future_targets[:, 0] - targets[:, 0])
        chicane_weight = 1.0 + 2.0 * torch.clamp(upcoming_jerk, 0.0, 1.75)

        loss_steer = torch.mean(self.smooth_l1_elem(preds[:, 0], targets[:, 0]) * chicane_weight)
        loss_future = torch.mean(self.smooth_l1_elem(future_preds, future_targets).mean(dim=1) * chicane_weight)
        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])

        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)

        return (2.5 * loss_steer) + (1.0 * loss_future) + (0.5 * loss_throt) + (0.6 * loss_wheels) + (0.3 * loss_recov)


# Main training entry point running 40 epochs with FP16 AMP, linear warmup, and cosine decay
def train():
    configure_runtime(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Training V4 Dilated Spatial MobileNetV3-Small ({SEQ_LEN}x{IMG_SIZE}x{IMG_SIZE}, stride={FRAME_STRIDE}) on: {gpu_name}")

    train_samples, val_samples, img_cache = build_sequence_samples(DATASET_DIRS, device)
    train_loader = DataLoader(
        JetBotGraySequenceDataset(train_samples, img_cache, device, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        JetBotGraySequenceDataset(val_samples, img_cache, device, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(device)
    criterion = MultiTaskBCLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6),
        ],
        milestones=[WARMUP_EPOCHS],
    )

    best_metric = float("inf")
    train_history, val_history = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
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
            train_loss_sum += loss.item() * frames.size(0)

        scheduler.step()
        train_loss = train_loss_sum / len(train_loader.dataset)

        # Evaluate validation loss and physical control MAEs without gradient tracking
        model.eval()
        val_loss_sum = steer_err = fut_err = throt_err = recov_hits = 0.0
        with torch.no_grad():
            for frames, targets, future_targets in val_loader:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    preds, future_preds = model(frames, return_aux=True)
                    loss = criterion(preds, targets, future_preds, future_targets)

                val_loss_sum += loss.item() * frames.size(0)
                steer_err += torch.abs(preds[:, 0].float() - targets[:, 0]).sum().item()
                fut_err += torch.abs(future_preds.float() - future_targets).mean(dim=1).sum().item()
                throt_err += torch.abs(preds[:, 1].float() - targets[:, 1]).sum().item()
                recov_hits += ((torch.sigmoid(preds[:, 4].float()) > 0.5).float() == targets[:, 4]).sum().item()

        n_val = len(val_loader.dataset)
        val_loss = val_loss_sum / n_val
        steer_mae = steer_err / n_val
        fut_mae = fut_err / n_val
        throt_mae = throt_err / n_val
        recov_acc = recov_hits / n_val

        train_history.append(train_loss)
        val_history.append(val_loss)

        # Composite control metric weighting immediate steering, lookahead accuracy, and throttle
        control_metric = steer_mae + 0.30 * fut_mae + 0.50 * throt_mae
        saved_tag = ""
        if control_metric < best_metric:
            best_metric = control_metric
            torch.save({
                "epoch": epoch,
                "seq_len": SEQ_LEN,
                "frame_stride": FRAME_STRIDE,
                "img_size": IMG_SIZE,
                "arch": "mobilenet_v3_small_spatial3x3_gray_v4",
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "steer_mae": steer_mae,
                "fut_mae": fut_mae,
                "throt_mae": throt_mae,
                "recov_acc": recov_acc,
            }, MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
            f"Steer MAE: {steer_mae:.4f} | Fut MAE: {fut_mae:.4f} | "
            f"Throt MAE: {throt_mae:.4f} | RecAcc: {recov_acc * 100:.1f}%{saved_tag}"
        )

    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), train_history, label="Train Multi-Task Loss", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), val_history, label="Val Multi-Task Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"V4 Dilated Spatial MobileNetV3-Small ({SEQ_LEN}x{IMG_SIZE}x{IMG_SIZE}, stride={FRAME_STRIDE})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Best V4 model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
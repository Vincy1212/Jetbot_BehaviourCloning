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


# Main training hyperparameters for the spatially-aware multi-horizon Behavioral Cloning model
SEED = 42
IMG_SIZE = 96                   # Native 96x96 grayscale resolution (exact 32x multiple -> 3x3 spatial grid)
BATCH_SIZE = 128                # Large mini-batch size maximizes CUDA Tensor Core throughput
EPOCHS = 40                     # 40-epoch schedule with cosine decay for clean spatial-temporal convergence
LEARNING_RATE = 2.0e-4          # Peak LR for fast convergence on the 3x3 CoordConv spatial neck
WARMUP_EPOCHS = 3               # Linear LR warmup stabilizes early updates on the adapted 4-channel stem
WEIGHT_DECAY = 1.5e-3           # Moderate L2 regularization prevents overfitting to background textures
VAL_SPLIT = 0.20                # 20% of whole episodes per (direction, type) held out for validation

SEQ_LEN = 4                     # 4 consecutive grayscale frames [t-3, t-2, t-1, t] stacked as channels
TEMPORAL_INERTIA_DROP = 0.30    # Applied ONLY on steady/straight segments to prevent straight-line weaving
LOOKAHEAD_STEPS = (2, 4)        # Auxiliary future steering targets at t+2 (~130ms) and t+4 (~260ms)
LABEL_SMOOTHING = 0.05          # Softens binary recovery targets (0.05 / 0.95) for smooth boundary transitions

# Folder and output paths (uses the v2 dataset folders and exports the upgraded checkpoint)
script_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(script_dir, "dataset_gray_cw"),
    os.path.join(script_dir, "dataset_gray_ccw"),
]
MODEL_PATH = os.path.join(script_dir, "best_bc_mobilenetv3_seq96.pth")
PLOT_PATH = os.path.join(script_dir, "training_curve_mobilenetv3_seq96.png")


# Seeds all random number generators and enables cuDNN/TF32 hardware acceleration on CUDA GPUs
def configure_runtime(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Enable cuDNN auto-tuner for fixed 96x96 input shapes and TF32 matrix multiplications
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


# PyTorch Dataset that reads 4-frame uint8 grayscale sequences directly from VRAM cache, applies
# temporally consistent GPU augmentations, and selectively drops temporal inertia on steady segments
class JetBotGraySequenceDataset(Dataset):
    def __init__(self, samples, img_cache, device, is_train=True):
        self.samples = samples
        self.img_cache = img_cache
        self.device = device
        self.is_train = is_train

    def __len__(self):
        return len(self.samples)

    # Samples random photometric and geometric augmentation parameters once per 4-frame window
    # so every frame in the sequence undergoes the exact same transformation
    def _get_consistent_aug_params(self):
        # Brightness, contrast, and gamma jitter simulate varying indoor ambient illumination and shadows
        b = random.uniform(0.75, 1.25)
        c = random.uniform(0.75, 1.25)
        gamma = random.uniform(0.85, 1.15)

        # Small rotation, translation (~2.6% of 96 px), and scale jitter simulate camera vibrations
        # and prevent the network from overfitting to static background landmarks
        angle = random.uniform(-2.5, 2.5)
        tx = random.uniform(-2.5, 2.5)
        ty = random.uniform(-2.5, 2.5)
        scale = random.uniform(0.97, 1.03)
        return b, c, gamma, angle, (tx, ty), scale

    def __getitem__(self, idx):
        sample = self.samples[idx]
        # Target vector: [steering, throttle, left_speed, right_speed, is_recovery]
        target = sample["target"].copy()
        # Future steering vector: [steer_{t+2}, steer_{t+4}] for multi-horizon lookahead supervision
        future_steer = sample["future_steer"].copy()

        # Stack the 4 VRAM-cached uint8 grayscale frames -> shape (4, 96, 96) and scale to [0, 1] on GPU
        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked_frames = frames_u8.float().div_(255.0)

        if self.is_train:
            # Break temporal inertia ONLY on steady straights/curves (steer change < 0.35).
            # During fast chicane reversals, always keep the true 4-frame sequence so the network
            # sees the robot's exact angular velocity entering the counter-steer
            steer_change = abs(float(target[0]) - sample["start_steer"])
            if steer_change < 0.35 and random.random() < TEMPORAL_INERTIA_DROP:
                stacked_frames = stacked_frames[-1:].repeat(SEQ_LEN, 1, 1)

            b, c, gamma, angle, translate, scale = self._get_consistent_aug_params()

            # Reshape (4, 96, 96) -> (4, 1, 96, 96) so torchvision treats the 4 temporal frames
            # as a mini-batch of 1-channel grayscale images rather than an invalid 4-channel image
            seq_4d = stacked_frames.unsqueeze(1)
            seq_4d = TF.adjust_brightness(seq_4d, b)
            seq_4d = TF.adjust_contrast(seq_4d, c)
            seq_4d = TF.adjust_gamma(seq_4d, gamma=gamma)

            # Fill rotated/shifted borders with neutral mid-gray (0.45) instead of black (0.0)
            # so border padding is never mistaken for dark track edges
            seq_4d = TF.affine(
                seq_4d,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                fill=0.45,
            )

            # When flipping horizontally, negate current steering, future steering, and swap wheel speeds
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]
                target[2], target[3] = target[3], target[2]
                future_steer = -future_steer

            # Remove the temporary channel dimension to restore the (4, 96, 96) tensor layout
            stacked_frames = seq_4d.squeeze(1)

        # Normalize using grayscale ImageNet mean (0.449) and std (0.226) matching eval_bc_real.py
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

        # Adapt the first convolutional layer from 3 RGB channels to seq_len (4) grayscale channels.
        # We average the pre-trained RGB filter weights across the 3 color channels to get a grayscale
        # filter, replicate it seq_len times, and scale by (3 / seq_len) to preserve activation magnitudes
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

        # Keep the convolutional feature extractor outputting a (B, 576, 3, 3) spatial grid
        # where row 0 = far lookahead horizon (upcoming chicanes) and row 2 = near bumper alignment
        self.visual_features = backbone.features

        # Normalized 2D coordinate grid (y_horizon, x_lateral) in [-1, 1] concatenated to the 3x3 map
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 3),
            torch.linspace(-1.0, 1.0, 3),
            indexing="ij",
        )
        coord_grid = torch.stack([gy, gx], dim=0).unsqueeze(0)  # Shape: (1, 2, 3, 3)
        self.register_buffer("coord_grid", coord_grid)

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

        # Auxiliary multi-horizon head predicting future steering at [t+2, t+4] during training
        self.future_head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 96),
            nn.Hardswish(inplace=True),
            nn.Linear(96, len(LOOKAHEAD_STEPS)),
        )

    def forward(self, stacked_frames, return_aux=False):
        fmap = self.visual_features(stacked_frames)  # (B, 576, 3, 3)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))  # (B, 576)

        raw_out = self.head(spatial_feats)

        # Bound each output to its valid physical range: steering and wheels in [-1, 1] via tanh,
        # forward throttle in [0, 1] via sigmoid, and raw recovery logit for BCEWithLogitsLoss
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        out = torch.cat([steering, throttle, wheels, recov_logit], dim=1)

        if return_aux:
            future_steer = torch.tanh(self.future_head(spatial_feats))
            return out, future_steer
        return out


# Builds contiguous 4-frame sliding windows paired with multi-horizon future targets (t+2, t+4),
# caches all unique frames in GPU VRAM, and splits episodes stratified by (direction, is_recovery)
def build_sequence_samples(dataset_dirs, device):
    episodes_by_stratum = {}
    img_cache = {}
    max_future = max(LOOKAHEAD_STEPS)

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"Warning: '{csv_file}' not found, skipping.")
            continue

        df = pd.read_csv(csv_file)
        # Keep only forward-driving frames (throttle > 0.05)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        # Exclude only CCW 32 & 33 which were >81% zero-steering frames
        SKIP_EPISODES = {
            "cw": set(),
            "ccw": {32, 33},
        }

        # Group strictly by (direction, episode_id) so sliding windows and future lookahead targets
        # never cross pauses, resets, or transitions between clockwise and anticlockwise sessions
        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            dir_key = str(direction).strip().lower()
            if int(ep_id) in SKIP_EPISODES.get(dir_key, set()):
                continue

            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN + max_future:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group) - max_future):
                # Verify contiguous frame indices across both history [t-3..t] and lookahead [t..t+4]
                hist_span = int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"])
                fut_span = int(group.loc[t + max_future, "frame_idx"] - group.loc[t, "frame_idx"])
                if hist_span > SEQ_LEN + 1 or fut_span > max_future + 2:
                    continue

                img_paths = []
                for k in range(t - SEQ_LEN + 1, t + 1):
                    full_path = os.path.join(d_dir, group.loc[k, "image_path"])
                    img_paths.append(full_path)

                    # Cache each unique uint8 grayscale image directly in GPU VRAM
                    if full_path not in img_cache:
                        img = Image.open(full_path).convert("L")
                        if img.size != (IMG_SIZE, IMG_SIZE):
                            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
                        img_cache[full_path] = torch.from_numpy(np.array(img, dtype=np.uint8)).to(device)

                target = group.loc[
                    t,
                    ["steering", "throttle", "left_speed", "right_speed", "is_recovery"]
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
        raise RuntimeError("No valid sequence episodes found! Check dataset_gray_cw and dataset_gray_ccw.")

    # Stratify split by both driving direction AND episode type (normal vs recovery) so the training
    # set is never starved of clean full-lap demonstrations
    rng = random.Random(SEED)
    train_episodes, val_episodes = [], []
    for stratum, ep_list in sorted(episodes_by_stratum.items()):
        rng.shuffle(ep_list)
        n_val_ep = max(1, int(len(ep_list) * VAL_SPLIT))
        val_episodes.extend(ep_list[:n_val_ep])
        train_episodes.extend(ep_list[n_val_ep:])

    train_samples = [w for ep in train_episodes for w in ep]
    val_samples = [w for ep in val_episodes for w in ep]
    rng.shuffle(train_samples)

    total_episodes = len(train_episodes) + len(val_episodes)
    vram_mb = (len(img_cache) * IMG_SIZE * IMG_SIZE) / (1024.0 * 1024.0)
    print(f"Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames in VRAM ({vram_mb:.1f} MB).")
    print(f"Episodes loaded: {total_episodes} ({len(train_episodes)} train / {len(val_episodes)} val)")
    print(f"Train windows: {len(train_samples)} | Val windows: {len(val_samples)}")
    return train_samples, val_samples, img_cache


# Multi-task loss that amplifies gradients up to 4.5x on rapid chicane steering reversals
# (measured via |steer_{t+2} - steer_t|) so counter-steering happens without phase lag
class MultiTaskBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        # Elementwise SmoothL1 allows per-sample weighting on chicane S-inflection frames
        self.smooth_l1_elem = nn.SmoothL1Loss(beta=0.045, reduction="none")
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.045)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = label_smoothing

    def forward(self, preds, targets, future_preds, future_targets):
        # Compute dynamic weight [1.0 .. 4.5] proportional to upcoming steering reversal (t -> t+2):
        # straightaways keep weight ~1.0, while sharp chicane sign-flips get up to 4.5x focus
        upcoming_jerk = torch.abs(future_targets[:, 0] - targets[:, 0])
        chicane_weight = 1.0 + 2.0 * torch.clamp(upcoming_jerk, 0.0, 1.75)

        raw_steer_loss = self.smooth_l1_elem(preds[:, 0], targets[:, 0])
        loss_steer = torch.mean(raw_steer_loss * chicane_weight)

        raw_fut_loss = self.smooth_l1_elem(future_preds, future_targets).mean(dim=1)
        loss_future = torch.mean(raw_fut_loss * chicane_weight)

        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])

        # Apply label smoothing to binary recovery targets (0 -> 0.05, 1 -> 0.95)
        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)

        total = (
            (2.5 * loss_steer)
            + (1.0 * loss_future)
            + (0.5 * loss_throt)
            + (0.6 * loss_wheels)
            + (0.3 * loss_recov)
        )
        return total


# Main training and validation loop using FP16 Mixed Precision (AMP) on CUDA Tensor Cores
def train():
    configure_runtime(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Training Chicane-Weighted Spatial MobileNetV3-Small (Grayscale 4x{IMG_SIZE}x{IMG_SIZE}) on: {gpu_name}")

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

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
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

        model.eval()
        running_val = 0.0
        running_steer_mae = 0.0
        running_fut_mae = 0.0
        running_throt_mae = 0.0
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

        epoch_val_loss = running_val / len(val_loader.dataset)
        steer_mae = running_steer_mae / len(val_loader.dataset)
        fut_mae = running_fut_mae / len(val_loader.dataset)
        throt_mae = running_throt_mae / len(val_loader.dataset)
        recov_acc = running_recov_correct / len(val_loader.dataset)

        control_metric = steer_mae + 0.30 * fut_mae + 0.5 * throt_mae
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
                "arch": "mobilenet_v3_small_spatial3x3_gray",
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

    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), train_history, label="Train Multi-Task Loss", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), val_history, label="Val Multi-Task Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Chicane-Weighted Spatial MobileNetV3-Small (Grayscale 4x{IMG_SIZE}x{IMG_SIZE}) Training Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
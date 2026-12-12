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


# Main training hyperparameters and architectural constants
SEED = 42
IMG_SIZE = 96                   # Native 96x96 grayscale resolution (exact 32x multiple -> 3x3 final feature map)
BATCH_SIZE = 64                 # Stable mini-batch size for smooth gradient estimates across sequential windows
EPOCHS = 45                     # Extended 45-epoch schedule for finer convergence while checkpointing best val MAE
LEARNING_RATE = 1.5e-4          # Slightly gentler peak LR allows higher precision without overshooting minima
WARMUP_EPOCHS = 3               # Linear LR warmup stabilizes early updates on the adapted 4-channel stem layer
WEIGHT_DECAY = 2e-3             # Stronger L2 regularization prevents overfitting during the 45-epoch run
VAL_SPLIT = 0.20                # 20% of whole episodes per direction held out for unbiased sequence validation

SEQ_LEN = 4                     # 4 consecutive grayscale frames [t-3, t-2, t-1, t] stacked as channels
KEEP_STRAIGHT_RATIO = 1.0       # Keeps 100% of pure straights so straight-line tracking stays crisp
RECOVERY_REPEAT = 1             # No artificial oversampling so natural straight/curve/recovery balance is preserved
LABEL_SMOOTHING = 0.05          # Softens binary recovery targets (0.05 / 0.95) for smooth boundary transitions

# Folder and output paths
script_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(script_dir, "dataset_gray_cw"),
    os.path.join(script_dir, "dataset_gray_ccw"),
]
MODEL_PATH = os.path.join(script_dir, "best_bc_mobilenetv3_seq96.pth")
PLOT_PATH = os.path.join(script_dir, "training_curve_mobilenetv3_seq96.png")


# Seeds all random number generators so data splits, augmentations, and weight initialization are repeatable
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# PyTorch Dataset that loads 4-frame grayscale sequences from a RAM cache and applies
# vectorized, temporally consistent augmentations across the entire 4-frame tensor at once
class JetBotGraySequenceDataset(Dataset):
    def __init__(self, samples, img_cache, is_train=True):
        self.samples = samples
        self.img_cache = img_cache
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

        # Stack the 4 cached uint8 grayscale frames -> shape (4, 96, 96) and scale to [0, 1]
        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked_frames = frames_u8.float().div_(255.0)

        # Apply identical augmentations across all 4 frames simultaneously only during training
        if self.is_train:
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

            # When flipping the sequence horizontally, negate the steering angle and swap left/right
            # wheel speeds so the kinematic labels remain physically consistent with the mirrored view
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]
                target[2], target[3] = target[3], target[2]

            # Remove the temporary channel dimension to restore the (4, 96, 96) tensor layout
            stacked_frames = seq_4d.squeeze(1)

        # Normalize using grayscale ImageNet mean (0.449) and std (0.226) matching bc_controller.py
        stacked_frames = (stacked_frames - 0.449) / 0.226
        return stacked_frames, torch.from_numpy(target)


# Spatio-temporal Behavioral Cloning network built on a pre-trained MobileNetV3-Small backbone.
# MobileNetV3-Small uses depthwise separable convolutions and Squeeze-and-Excitation blocks,
# making it ideal for real-time 20 Hz inference on embedded hardware like the NVIDIA Jetson Nano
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

        # Remove the ImageNet classification head and attach our custom multi-task control head
        feat_dim = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        self.visual_encoder = backbone

        # Predict 5 outputs simultaneously: [steering, throttle, left_wheel, right_wheel, recovery_logit]
        # Slightly higher dropout (0.30) keeps the control head regularized over 45 epochs
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.30),
            nn.Linear(128, 5),
        )

    def forward(self, stacked_frames):
        feats = self.visual_encoder(stacked_frames)
        raw_out = self.head(feats)

        # Bound each output to its valid physical range: steering and wheels in [-1, 1] via tanh,
        # forward throttle in [0, 1] via sigmoid, and raw recovery logit for BCEWithLogitsLoss
        steering = torch.tanh(raw_out[:, 0:1])
        throttle = torch.sigmoid(raw_out[:, 1:2])
        wheels = torch.tanh(raw_out[:, 2:4])
        recov_logit = raw_out[:, 4:5]
        return torch.cat([steering, throttle, wheels, recov_logit], dim=1)


# Builds contiguous 4-frame sliding windows grouped by episode, preloads all unique frames into RAM,
# and splits whole episodes stratified by driving direction (CW and CCW) to prevent data leakage
def build_sequence_samples(dataset_dirs):
    episodes_by_dir = {}
    img_cache = {}

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"Warning: '{csv_file}' not found, skipping.")
            continue

        df = pd.read_csv(csv_file)
        # Keep only forward-driving frames (throttle > 0.05)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        # Group strictly by (direction, episode_id) so sliding windows never cross pauses,
        # resets, or transitions between clockwise and anticlockwise sessions
        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group)):
                # Verify there is no large frame index gap inside the 4-frame window
                idx_span = int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"])
                if idx_span > SEQ_LEN + 1:
                    continue

                img_paths = []
                for k in range(t - SEQ_LEN + 1, t + 1):
                    full_path = os.path.join(d_dir, group.loc[k, "image_path"])
                    img_paths.append(full_path)

                    # Cache each unique grayscale image once in RAM to eliminate disk I/O overhead
                    if full_path not in img_cache:
                        img = Image.open(full_path).convert("L")
                        if img.size != (IMG_SIZE, IMG_SIZE):
                            img = TF.resize(img, [IMG_SIZE, IMG_SIZE])
                        img_cache[full_path] = torch.from_numpy(np.array(img, dtype=np.uint8))

                # Pair the 4-frame history ending at time t with the control action executed at time t
                target = group.loc[
                    t,
                    ["steering", "throttle", "left_speed", "right_speed", "is_recovery"]
                ].to_numpy(dtype=np.float32)

                ep_windows.append({
                    "img_paths": img_paths,
                    "target": target,
                })

            if ep_windows:
                episodes_by_dir.setdefault(direction, []).append(ep_windows)

    if not episodes_by_dir:
        raise RuntimeError("No valid sequence episodes found! Check dataset_gray_cw and dataset_gray_ccw.")

    # Split at the episode level stratified by direction (20% CW + 20% CCW) rather than shuffling
    # individual windows, guaranteeing zero temporal overlap and balanced directional evaluation
    rng = random.Random(SEED)
    train_episodes, val_episodes = [], []
    for direction, ep_list in sorted(episodes_by_dir.items()):
        rng.shuffle(ep_list)
        n_val_ep = max(1, int(len(ep_list) * VAL_SPLIT))
        val_episodes.extend(ep_list[:n_val_ep])
        train_episodes.extend(ep_list[n_val_ep:])

    val_samples = [w for ep in val_episodes for w in ep]
    raw_train_samples = [w for ep in train_episodes for w in ep]

    # Balance the training set according to KEEP_STRAIGHT_RATIO and RECOVERY_REPEAT
    balanced_train = []
    for w in raw_train_samples:
        is_recov = w["target"][4] > 0.5
        steer_abs = abs(float(w["target"][0]))

        if is_recov:
            balanced_train.extend([w] * RECOVERY_REPEAT)
        elif steer_abs < 0.05:
            if rng.random() < KEEP_STRAIGHT_RATIO:
                balanced_train.append(w)
        else:
            balanced_train.append(w)

    rng.shuffle(balanced_train)
    recov_count = sum(1 for w in balanced_train if w["target"][4] > 0.5)
    total_episodes = len(train_episodes) + len(val_episodes)
    print(f"Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames in RAM.")
    print(f"Episodes loaded: {total_episodes} ({len(train_episodes)} train / {len(val_episodes)} val)")
    print(f"Train windows: {len(balanced_train)} ({recov_count} recovery) | Val windows: {len(val_samples)}")
    return balanced_train, val_samples, img_cache


# Custom multi-task loss combining tight smooth regression for continuous motor controls with
# label-smoothed binary cross-entropy for recovery state classification
class MultiTaskBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        # Tighter beta (0.04) enforces sharper micro-corrections near straight centerlines
        # while still protecting against occasional human joystick spikes via linear tails
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.04)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = label_smoothing

    def forward(self, preds, targets):
        loss_steer = self.smooth_l1(preds[:, 0], targets[:, 0])
        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])

        # Apply label smoothing to binary recovery targets (0 -> 0.05, 1 -> 0.95)
        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)

        # Weight steering loss highest (2.5x) since lateral trajectory accuracy is the primary control objective
        total = (2.5 * loss_steer) + (0.5 * loss_throt) + (0.5 * loss_wheels) + (0.3 * loss_recov)
        return total


# Main training and validation loop saving the checkpoint with lowest validation control error
def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Sequential MobileNetV3-Small (Grayscale 4x{IMG_SIZE}x{IMG_SIZE}) on: {device}")

    train_samples, val_samples, img_cache = build_sequence_samples(DATASET_DIRS)
    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        JetBotGraySequenceDataset(train_samples, img_cache, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        JetBotGraySequenceDataset(val_samples, img_cache, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(device)
    criterion = MultiTaskBCLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Combine a short linear warmup with cosine annealing down to 1e-6 for smooth fine-grained convergence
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
        # Training phase
        model.train()
        running_train = 0.0
        for frames, targets in train_loader:
            frames = frames.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(frames)
            loss = criterion(preds, targets)
            loss.backward()
            # Clip gradient norms so occasional sharp human steering corrections do not cause update spikes
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_train += loss.item() * frames.size(0)

        epoch_train_loss = running_train / len(train_loader.dataset)

        # Validation phase computing both multi-task loss and physical control MAE metrics
        model.eval()
        running_val = 0.0
        running_steer_mae = 0.0
        running_throt_mae = 0.0
        running_recov_correct = 0
        with torch.no_grad():
            for frames, targets in val_loader:
                frames = frames.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                preds = model(frames)
                loss = criterion(preds, targets)
                running_val += loss.item() * frames.size(0)
                running_steer_mae += torch.abs(preds[:, 0] - targets[:, 0]).sum().item()
                running_throt_mae += torch.abs(preds[:, 1] - targets[:, 1]).sum().item()
                recov_pred = (torch.sigmoid(preds[:, 4]) > 0.5).float()
                running_recov_correct += (recov_pred == targets[:, 4]).sum().item()

        epoch_val_loss = running_val / len(val_loader.dataset)
        steer_mae = running_steer_mae / len(val_loader.dataset)
        throt_mae = running_throt_mae / len(val_loader.dataset)
        recov_acc = running_recov_correct / len(val_loader.dataset)

        # Save checkpoints based on physical control MAE (steering + 0.5 * throttle) rather than raw loss
        control_metric = steer_mae + 0.5 * throt_mae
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
                "arch": "mobilenet_v3_small_gray",
                "model_state_dict": model.state_dict(),
                "val_loss": epoch_val_loss,
                "steer_mae": steer_mae,
                "throt_mae": throt_mae,
                "recov_acc": recov_acc,
            }, MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | "
            f"Train: {epoch_train_loss:.4f} | "
            f"Val: {epoch_val_loss:.4f} | "
            f"Steer MAE: {steer_mae:.4f} | "
            f"Throt MAE: {throt_mae:.4f} | "
            f"RecAcc: {recov_acc * 100:.1f}%{saved_tag}"
        )

    # Save training and validation loss curves for model diagnostics
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), train_history, label="Train Multi-Task Loss", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), val_history, label="Val Multi-Task Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Sequential MobileNetV3-Small (Grayscale 4x{IMG_SIZE}x{IMG_SIZE}) Training Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
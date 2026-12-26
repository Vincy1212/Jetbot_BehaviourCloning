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

# Command-line argument to train on CW, CCW, or both datasets together
parser = argparse.ArgumentParser(description="Train virtual MobileNetV3-Small sequential BC model.")
parser.add_argument(
    "--dir",
    type=str,
    default="both",
    choices=["cw", "ccw", "both"],
    help="Which dataset(s) to train on: 'cw', 'ccw', or 'both' (default).",
)
args = parser.parse_args()
TRAIN_DIR_MODE = args.dir

# Training hyperparameters aligned with the real JetBot v3/v4 architecture (4x96x96 grayscale)
SEED = 42
IMG_SIZE = 96
SEQ_LEN = 4
BATCH_SIZE = 128
EPOCHS = 35
LEARNING_RATE = 2.0e-4
WARMUP_EPOCHS = 3
WEIGHT_DECAY = 1.5e-3
VAL_SPLIT = 0.20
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

MODEL_PATH = os.path.join(script_dir, f"best_bc_mobilenetv3_seq96_virtual_{TRAIN_DIR_MODE}.pth")
PLOT_PATH = os.path.join(script_dir, f"training_curve_virtual_{TRAIN_DIR_MODE}.png")


# Fixes Python, NumPy, and PyTorch RNG seeds for reproducible splits and weight initialization
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


# Dataset serving 4-frame grayscale sequences with temporally consistent augmentations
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

        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked = frames_u8.float().div_(255.0)

        # Apply identical photometric/geometric transforms across all 4 frames to preserve motion cues
        if self.is_train:
            brightness = random.uniform(0.75, 1.25)
            contrast = random.uniform(0.75, 1.25)
            gamma = random.uniform(0.85, 1.15)
            angle = random.uniform(-2.5, 2.5)
            translate = (random.uniform(-2.5, 2.5), random.uniform(-2.5, 2.5))
            scale = random.uniform(0.97, 1.03)

            seq_4d = stacked.unsqueeze(1)
            seq_4d = TF.adjust_brightness(seq_4d, brightness)
            seq_4d = TF.adjust_contrast(seq_4d, contrast)
            seq_4d = TF.adjust_gamma(seq_4d, gamma=gamma)
            seq_4d = TF.affine(seq_4d, angle=angle, translate=translate, scale=scale, shear=[0.0, 0.0], fill=0.45)

            # Horizontal mirror doubles cornering data and balances left vs right turns
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]                   # Invert steering sign
                target[2], target[3] = target[3], target[2]  # Swap left/right wheel speeds

            stacked = seq_4d.squeeze(1)

        # Normalize using ImageNet grayscale-equivalent statistics matching test_virtual.py
        stacked = (stacked - 0.449) / 0.226
        return stacked, torch.from_numpy(target).to(self.device)


# Spatio-temporal MobileNetV3-Small with 3x3 CoordConv neck matching the real JetBot architecture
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
            gray_w = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(gray_w.repeat(1, seq_len, 1, 1) * (3.0 / float(seq_len)))
        backbone.features[0][0] = new_conv

        self.visual_features = backbone.features

        # Normalized 2D coordinate grid (y_horizon, x_lateral) preserving spatial awareness on the 3x3 map
        gy, gx = torch.meshgrid(torch.linspace(-1.0, 1.0, 3), torch.linspace(-1.0, 1.0, 3), indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gy, gx], dim=0).unsqueeze(0))

        self.spatial_neck = nn.Sequential(
            nn.Conv2d(576 + 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(inplace=True),
            nn.Flatten(),
        )

        # Control head: [steering, throttle, left_wheel, right_wheel, recovery_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

    def forward(self, stacked_frames):
        fmap = self.visual_features(stacked_frames)
        coords = self.coord_grid.expand(fmap.size(0), -1, -1, -1)
        spatial_feats = self.spatial_neck(torch.cat([fmap, coords], dim=1))
        raw = self.head(spatial_feats)

        steering = torch.tanh(raw[:, 0:1])
        throttle = torch.sigmoid(raw[:, 1:2])
        wheels = torch.tanh(raw[:, 2:4])
        recov_logit = raw[:, 4:5]
        return torch.cat([steering, throttle, wheels, recov_logit], dim=1)


# Builds contiguous SEQ_LEN-frame windows per episode, caches uint8 images on device, and splits by episode
def build_sequence_samples(device):
    img_cache = {}
    episodes = []

    for ds_dir in DATASET_DIRS:
        csv_path = os.path.join(ds_dir, "labels.csv")
        if not os.path.exists(csv_path):
            print(f"[WARNING] Dataset not found, skipping: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)
        print(f"Loaded {len(df)} active rows from: {csv_path}")

        for _, group in df.groupby("episode_id", sort=False):
            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group)):
                # Skip windows that span dropped/paused frames to keep temporal spacing uniform
                if int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"]) > SEQ_LEN + 1:
                    continue

                img_paths = [os.path.join(ds_dir, group.loc[k, "image_path"]) for k in range(t - SEQ_LEN + 1, t + 1)]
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
                })

            if ep_windows:
                episodes.append(ep_windows)

    if not episodes:
        raise RuntimeError(f"No valid {SEQ_LEN}-frame sequences found in: {DATASET_DIRS}")

    # Episode-level split prevents adjacent overlapping windows from leaking between train and val
    rng = random.Random(SEED)
    rng.shuffle(episodes)
    n_val = max(1, int(len(episodes) * VAL_SPLIT))
    val_episodes, train_episodes = episodes[:n_val], episodes[n_val:]

    # Fallback contiguous split when only a single long episode has been recorded
    if not train_episodes:
        ep = val_episodes[0]
        split_idx = int(len(ep) * (1.0 - VAL_SPLIT))
        train_samples, val_samples = ep[:split_idx], ep[split_idx:]
    else:
        train_samples = [w for ep in train_episodes for w in ep]
        val_samples = [w for ep in val_episodes for w in ep]

    rng.shuffle(train_samples)
    print(
        f"Episodes: {len(episodes)} | Cached {len(img_cache)} unique {IMG_SIZE}x{IMG_SIZE} frames | "
        f"Train: {len(train_samples)} | Val: {len(val_samples)}"
    )
    return train_samples, val_samples, img_cache


# Weighted multi-task loss combining Smooth L1 regression for control and smoothed BCE for recovery detection
class MultiTaskBCLoss(nn.Module):
    def __init__(self, eps=LABEL_SMOOTHING):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.045)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = eps

    def forward(self, preds, targets):
        loss_steer = self.smooth_l1(preds[:, 0], targets[:, 0])
        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])
        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)
        return (2.5 * loss_steer) + (0.5 * loss_throt) + (0.6 * loss_wheels) + (0.3 * loss_recov)


def train():
    set_seed(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Training Virtual MobileNetV3-Small ({SEQ_LEN}x{IMG_SIZE}x{IMG_SIZE} Gray | Mode: {TRAIN_DIR_MODE.upper()}) on: {device}")

    train_samples, val_samples, img_cache = build_sequence_samples(device)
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

    # Linear warmup followed by cosine decay down to 1e-6
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6),
        ],
        milestones=[WARMUP_EPOCHS],
    )

    best_metric = float("inf")
    train_hist, val_hist = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum = 0.0
        for frames, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                preds = model(frames)
                loss = criterion(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += loss.item() * frames.size(0)

        scheduler.step()
        train_loss = train_loss_sum / len(train_loader.dataset)

        # Evaluate validation loss and physical control MAEs in FP32
        model.eval()
        val_loss_sum = steer_err = throt_err = 0.0
        with torch.no_grad():
            for frames, targets in val_loader:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                    preds = model(frames)
                    loss = criterion(preds, targets)
                val_loss_sum += loss.item() * frames.size(0)
                steer_err += torch.abs(preds[:, 0].float() - targets[:, 0]).sum().item()
                throt_err += torch.abs(preds[:, 1].float() - targets[:, 1]).sum().item()

        n_val = len(val_loader.dataset)
        val_loss = val_loss_sum / n_val
        steer_mae = steer_err / n_val
        throt_mae = throt_err / n_val
        train_hist.append(train_loss)
        val_hist.append(val_loss)

        # Save checkpoint with the lowest weighted steering + throttle MAE
        metric = steer_mae + 0.50 * throt_mae
        saved_tag = ""
        if metric < best_metric:
            best_metric = metric
            torch.save({
                "epoch": epoch,
                "seq_len": SEQ_LEN,
                "img_size": IMG_SIZE,
                "dir_mode": TRAIN_DIR_MODE,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "steer_mae": steer_mae,
                "throt_mae": throt_mae,
            }, MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
            f"Steer MAE: {steer_mae:.4f} | Throt MAE: {throt_mae:.4f}{saved_tag}"
        )

    # Save training and validation loss curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), train_hist, label="Train Loss", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), val_hist, label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Virtual MobileNetV3-Small ({SEQ_LEN}x{IMG_SIZE}x{IMG_SIZE} Gray | {TRAIN_DIR_MODE.upper()})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Done! Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
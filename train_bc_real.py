import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torchvision.transforms.functional as TF


# Main training hyperparameters and architectural constants
SEED = 42
IMG_SIZE = 96                   # Native 96x96 grayscale resolution (exact 32x multiple -> 3x3 final feature map)
BATCH_SIZE = 64                 # Fast, stable gradient updates across ~6,600 sequential windows
EPOCHS = 30                     # 30-epoch cosine schedule for high precision without overfitting
LEARNING_RATE = 2e-4            # Optimal peak LR for MobileNetV3-Small depthwise separable layers
WEIGHT_DECAY = 1e-3             # L2 regularization prevents overfitting on track surface textures
VAL_SPLIT = 0.20                # 20% of whole episodes held out for unbiased sequence validation

SEQ_LEN = 4                     # 4 consecutive grayscale frames [t-3, t-2, t-1, t] stacked as channels
KEEP_STRAIGHT_RATIO = 0.85      # Keeps 85% of pure straights (37% of raw dataset) so straight tracking stays crisp
RECOVERY_REPEAT = 2             # 2x oversampling (raw dataset already has 29.4% recovery frames) avoids over-reaction
LABEL_SMOOTHING = 0.05          # Softens binary recovery targets (0.05 / 0.95) for smooth boundary transitions

# Folder and output paths
script_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_DIRS = [
    os.path.join(script_dir, "dataset_gray_cw"),
    os.path.join(script_dir, "dataset_gray_ccw"),
]
MODEL_PATH = os.path.join(script_dir, "best_bc_mobilenetv3_seq96.pth")
PLOT_PATH = os.path.join(script_dir, "training_curve_mobilenetv3_seq96.png")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Sequence-aware PyTorch Dataset returning (4x96x96 stacked grayscale frames, 5-dim target)
class JetBotGraySequenceDataset(Dataset):
    def __init__(self, samples, is_train=True):
        self.samples = samples
        self.is_train = is_train
        self.normalize = transforms.Normalize(mean=[0.449], std=[0.226])

    def __len__(self):
        return len(self.samples)

    def _get_consistent_aug_params(self):
        # Sample photometric and spatial affine parameters once per 4-frame sequence
        b = random.uniform(0.75, 1.25)
        c = random.uniform(0.75, 1.25)

        # Small camera tilt/shift jitter (~2.6% shift on 96px) prevents memorizing floor texture
        angle = random.uniform(-2.5, 2.5)
        tx = random.uniform(-2.5, 2.5)
        ty = random.uniform(-2.5, 2.5)
        scale = random.uniform(0.97, 1.03)
        return b, c, angle, (tx, ty), scale

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target = sample["target"].copy()  # [steering, throttle, left_speed, right_speed, is_recovery]

        do_flip = self.is_train and (random.random() < 0.5)
        if self.is_train:
            b, c, angle, translate, scale = self._get_consistent_aug_params()

        frame_tensors = []
        for path in sample["img_paths"]:
            img = Image.open(path).convert("L")
            if img.size != (IMG_SIZE, IMG_SIZE):
                img = TF.resize(img, [IMG_SIZE, IMG_SIZE])

            if self.is_train:
                img = TF.adjust_brightness(img, b)
                img = TF.adjust_contrast(img, c)
                img = TF.affine(img, angle=angle, translate=translate, scale=scale, shear=[0.0, 0.0])
                if do_flip:
                    img = TF.hflip(img)

            frame_tensors.append(self.normalize(TF.to_tensor(img)))

        # Stack 4 grayscale frames along channel axis -> (4, 96, 96)
        stacked_frames = torch.cat(frame_tensors, dim=0)

        # Mirror kinematic targets symmetrically when horizontal flip is applied
        if do_flip:
            target[0] = -target[0]
            target[2], target[3] = target[3], target[2]

        return stacked_frames, torch.from_numpy(target)


# Lightweight Spatio-Temporal MobileNetV3-Small designed for 20 Hz Jetson Nano inference at 96x96
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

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

        feat_dim = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        self.visual_encoder = backbone

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.25),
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


def build_sequence_samples(dataset_dirs):
    all_episodes = []

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            print(f"Warning: '{csv_file}' not found, skipping.")
            continue

        df = pd.read_csv(csv_file)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group)):
                idx_span = int(group.loc[t, "frame_idx"] - group.loc[t - SEQ_LEN + 1, "frame_idx"])
                if idx_span > SEQ_LEN + 1:
                    continue

                img_paths = [
                    os.path.join(d_dir, group.loc[k, "image_path"])
                    for k in range(t - SEQ_LEN + 1, t + 1)
                ]

                target = group.loc[
                    t,
                    ["steering", "throttle", "left_speed", "right_speed", "is_recovery"]
                ].to_numpy(dtype=np.float32)

                ep_windows.append({
                    "img_paths": img_paths,
                    "target": target,
                })

            if ep_windows:
                all_episodes.append(ep_windows)

    if not all_episodes:
        raise RuntimeError("No valid sequence episodes found! Check dataset_gray_cw and dataset_gray_ccw.")

    # Split by whole episodes (80% train / 20% val) so overlapping windows never leak across sets
    rng = random.Random(SEED)
    rng.shuffle(all_episodes)
    n_val_ep = max(1, int(len(all_episodes) * VAL_SPLIT))
    val_episodes = all_episodes[:n_val_ep]
    train_episodes = all_episodes[n_val_ep:]

    val_samples = [w for ep in val_episodes for w in ep]
    raw_train_samples = [w for ep in train_episodes for w in ep]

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
    print(f"Episodes loaded: {len(all_episodes)} ({len(train_episodes)} train / {len(val_episodes)} val)")
    print(f"Train windows: {len(balanced_train)} ({recov_count} recovery) | Val windows: {len(val_samples)}")
    return balanced_train, val_samples


class MultiTaskBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss(beta=0.08)
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = label_smoothing

    def forward(self, preds, targets):
        loss_steer = self.smooth_l1(preds[:, 0], targets[:, 0])
        loss_throt = self.smooth_l1(preds[:, 1], targets[:, 1])
        loss_wheels = self.smooth_l1(preds[:, 2:4], targets[:, 2:4])

        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = self.bce(preds[:, 4], smooth_recov)

        total = (2.5 * loss_steer) + (0.5 * loss_throt) + (0.5 * loss_wheels) + (0.3 * loss_recov)
        return total


def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Sequential MobileNetV3-Small (Grayscale 4x{IMG_SIZE}x{IMG_SIZE}) on: {device}")

    train_samples, val_samples = build_sequence_samples(DATASET_DIRS)
    use_cuda = torch.cuda.is_available()

    train_loader = DataLoader(
        JetBotGraySequenceDataset(train_samples, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    val_loader = DataLoader(
        JetBotGraySequenceDataset(val_samples, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(device)
    criterion = MultiTaskBCLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_control_metric = float("inf")
    train_history, val_history = [], []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_train = 0.0
        for frames, targets in train_loader:
            frames = frames.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(frames)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

            running_train += loss.item() * frames.size(0)

        epoch_train_loss = running_train / len(train_loader.dataset)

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
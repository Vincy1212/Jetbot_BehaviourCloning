import os
import random
import argparse
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torchvision.transforms.functional as TF

# Core training hyperparameters for the sunlight- and shadow-hardened V3 Behavioral Cloning model
SEED = 42
IMG_SIZE = 96                   # Native 96x96 grayscale resolution (32x multiple -> 3x3 spatial grid)
SEQ_LEN = 4                     # 4 consecutive frames [t-3, t-2, t-1, t] at 20 Hz (200 ms window)
BATCH_SIZE = 128                # Large mini-batch maximizes CUDA Tensor Core throughput
EPOCHS = 20                     # 20 epochs for gentle fine-tuning from v3 (40 with --from-scratch)
LEARNING_RATE = 3.5e-5          # Conservative LR preserves v3 smoothness while adapting to shadows
WARMUP_EPOCHS = 2               # Linear LR warmup stabilizes early gradient updates
WEIGHT_DECAY = 1.5e-3           # Moderate L2 regularization prevents overfitting to floor textures
VAL_SPLIT = 0.20                # 20% of whole episodes per (direction, type) stratum for validation

TEMPORAL_INERTIA_DROP = 0.30    # Applied ONLY on steady segments to prevent straight-line weaving
LOOKAHEAD_STEPS = (2, 4)        # Auxiliary future steering targets at t+2 (100 ms) and t+4 (200 ms)
LABEL_SMOOTHING = 0.05          # Softens binary recovery labels (0.05 / 0.95) for smooth transitions

# Light Histogram Equalization: blends 25% global equalizeHist with 75% raw grayscale.
# Smoothly compresses harsh sunbeams and lifts deep shadows without block-based CLAHE artifacts
USE_CLAHE = False
CLAHE_CLIP_LIMIT = 1.2          # Used only if USE_CLAHE is manually re-enabled
CLAHE_TILE_GRID = (4, 4)
HE_BLEND_ALPHA = 0.25           # Saved inside the checkpoint so eval matches preprocessing 1:1

# Balanced domain weighting and synthetic sunbeam/shadow augmentation
SUN_SHADOW_AUG_PROB = 0.35      # Inject synthetic sunbeams/shadows on 35% of training windows
SHADOW_SAMPLE_WEIGHT = 1.5      # Gentle 1.5x domain weight preserves nominal driving stability
SHADOW_LEAD_STEPS = 0           # Matches clean domain 0-step phase for uniform steering response

# Resolve dataset directories and checkpoint paths relative to this script
script_dir = os.path.dirname(os.path.abspath(__file__))
BASE_CKPT_PATH = os.path.join(script_dir, "best_bc_mobilenetv3_seq96_v3.pth")
OUT_MODEL_PATH = os.path.join(script_dir, "best_bc_mobilenetv3_seq96_v3_sun.pth")
PLOT_PATH = os.path.join(script_dir, "training_curve_v3_sun.png")

CLEAN_DIRS = [
    os.path.join(script_dir, "dataset_gray_cw"),
    os.path.join(script_dir, "dataset_gray_ccw"),
]
SHADOW_DIRS = [
    os.path.join(script_dir, "dataset_gray_shadows_cw"),
    os.path.join(script_dir, "dataset_gray_shadows_ccw"),
]


# Fixes RNG seeds and enables cuDNN auto-tuning and TF32 matmuls on CUDA GPUs
def configure_runtime(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


# Resizes to 96x96 if needed and applies Light Histogram Equalization before VRAM caching
def preprocess_gray_frame(pil_img, clahe_obj=None, blend_alpha=HE_BLEND_ALPHA):
    if pil_img.size != (IMG_SIZE, IMG_SIZE):
        pil_img = TF.resize(pil_img, [IMG_SIZE, IMG_SIZE])
    arr = np.array(pil_img, dtype=np.uint8)
    if clahe_obj is not None:
        arr = clahe_obj.apply(arr)
    if blend_alpha > 0.0:
        eq = cv2.equalizeHist(arr)
        arr = cv2.addWeighted(eq, blend_alpha, arr, 1.0 - blend_alpha, 0)
    return arr


# Spatio-temporal MobileNetV3-Small with 3x3 CoordConv neck and multi-horizon lookahead head
class MobileNetV3SmallSequentialBC(nn.Module):
    def __init__(self, seq_len=SEQ_LEN):
        super().__init__()
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

        # Replace the 3-channel RGB stem with a seq_len grayscale stem initialized from RGB mean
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

        # Normalized 2D coordinate grid (y_horizon, x_lateral) concatenated to the 3x3 feature map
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

        # Primary control head: [steering, throttle, left_speed, right_speed, recov_logit]
        self.head = nn.Sequential(
            nn.Linear(64 * 3 * 3, 160),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(160, 5),
        )

        # Auxiliary lookahead head predicting future steering at [t+2, t+4]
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


# Dataset serving 4-frame sequences from VRAM with temporally consistent sun/shadow augmentations
class SunHardenedSequenceDataset(Dataset):
    def __init__(self, samples, img_cache, device, is_train=True):
        self.samples = samples
        self.img_cache = img_cache
        self.device = device
        self.is_train = is_train

        # Precompute 96x96 normalized coordinate grids on device for fast synthetic light masks
        ys = torch.linspace(-1.0, 1.0, IMG_SIZE, device=device)
        xs = torch.linspace(-1.0, 1.0, IMG_SIZE, device=device)
        self.grid_y, self.grid_x = torch.meshgrid(ys, xs, indexing="ij")

    def __len__(self):
        return len(self.samples)

    # Applies synthetic diagonal sunbeams, half-frame shadows, slatted blinds, or floor glare
    # identically across all 4 frames without altering steering labels
    def _apply_synthetic_sun_shadow(self, seq_4d):
        mode = random.choice(["sunbeam_strip", "cast_shadow_half", "dual_slats", "glare_spot"])
        theta = random.uniform(0.0, np.pi)
        proj = self.grid_x * np.cos(theta) + self.grid_y * np.sin(theta)
        sharpness = random.uniform(8.0, 28.0)

        if mode == "sunbeam_strip":
            center = random.uniform(-0.65, 0.65)
            half_w = random.uniform(0.18, 0.45)
            mask = torch.sigmoid(sharpness * (half_w - torch.abs(proj - center)))
            gain = 1.0 + mask * random.uniform(0.25, 0.55)
            bias = mask * random.uniform(0.06, 0.18)
            seq_4d = seq_4d * gain.unsqueeze(0).unsqueeze(0) + bias.unsqueeze(0).unsqueeze(0)

        elif mode == "cast_shadow_half":
            offset = random.uniform(-0.55, 0.55)
            shadow_mask = torch.sigmoid(sharpness * (proj - offset))
            dark_factor = random.uniform(0.45, 0.72)
            bright_factor = random.uniform(1.05, 1.25)
            scale_map = bright_factor * (1.0 - shadow_mask) + dark_factor * shadow_mask
            seq_4d = seq_4d * scale_map.unsqueeze(0).unsqueeze(0)

        elif mode == "dual_slats":
            freq = random.uniform(4.0, 9.0)
            phase = random.uniform(0.0, 2.0 * np.pi)
            wave = torch.sigmoid(4.0 * torch.sin(freq * proj + phase))
            scale_map = random.uniform(0.60, 0.80) + wave * random.uniform(0.30, 0.55)
            seq_4d = seq_4d * scale_map.unsqueeze(0).unsqueeze(0)

        else:
            cx = random.uniform(-0.6, 0.6)
            cy = random.uniform(-0.7, 0.4)
            rx = random.uniform(0.25, 0.55)
            ry = random.uniform(0.20, 0.45)
            dist2 = ((self.grid_x - cx) / rx) ** 2 + ((self.grid_y - cy) / ry) ** 2
            spot = torch.exp(-1.5 * dist2)
            seq_4d = (
                seq_4d * (1.0 + 0.30 * spot.unsqueeze(0).unsqueeze(0))
                + random.uniform(0.10, 0.24) * spot.unsqueeze(0).unsqueeze(0)
            )

        return torch.clamp(seq_4d, 0.0, 1.0)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        target = sample["target"].copy()
        future_steer = sample["future_steer"].copy()
        sample_weight = np.float32(sample["weight"])

        frames_u8 = torch.stack([self.img_cache[p] for p in sample["img_paths"]], dim=0)
        stacked_frames = frames_u8.float().div_(255.0)

        if self.is_train:
            # Break temporal inertia ONLY on steady segments so the network cannot coast on momentum
            steer_change = abs(float(target[0]) - sample["start_steer"])
            if steer_change < 0.35 and random.random() < TEMPORAL_INERTIA_DROP:
                stacked_frames = stacked_frames[-1:].repeat(SEQ_LEN, 1, 1)

            # Shared photometric and affine jitter across all 4 frames preserves motion cues
            brightness = random.uniform(0.80, 1.20)
            contrast = random.uniform(0.80, 1.20)
            gamma = random.uniform(0.85, 1.15)
            angle = random.uniform(-2.5, 2.5)
            translate = (random.uniform(-2.5, 2.5), random.uniform(-2.5, 2.5))
            scale = random.uniform(0.97, 1.03)

            seq_4d = stacked_frames.unsqueeze(1)
            seq_4d = TF.adjust_brightness(seq_4d, brightness)
            seq_4d = TF.adjust_contrast(seq_4d, contrast)
            seq_4d = TF.adjust_gamma(seq_4d, gamma=gamma)

            if random.random() < SUN_SHADOW_AUG_PROB:
                seq_4d = self._apply_synthetic_sun_shadow(seq_4d)

            seq_4d = TF.affine(
                seq_4d,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                fill=0.45,
            )

            # Horizontal mirror doubles corner and shadow geometry coverage
            if random.random() < 0.5:
                seq_4d = TF.hflip(seq_4d)
                target[0] = -target[0]
                target[2], target[3] = target[3], target[2]
                future_steer = -future_steer

            stacked_frames = seq_4d.squeeze(1)

        # Standardize pixel intensities using ImageNet grayscale statistics
        stacked_frames = (stacked_frames - 0.449) / 0.226
        return (
            stacked_frames,
            torch.from_numpy(target).to(self.device),
            torch.from_numpy(future_steer).to(self.device),
            torch.tensor(sample_weight, device=self.device),
        )


# Builds contiguous sequence windows per episode, caches preprocessed frames in VRAM, and splits
# stratified by (direction, is_recovery) with a 15-frame purge gap for very long single episodes
def load_domain_episodes(dataset_dirs, img_cache, device, sample_weight, clahe_obj=None, skip_map=None, lead_steps=0):
    episodes_by_stratum = {}
    max_future = max(LOOKAHEAD_STEPS) + lead_steps
    skip_map = skip_map or {}

    for d_dir in dataset_dirs:
        csv_file = os.path.join(d_dir, "labels.csv")
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"Missing labels.csv at: {csv_file}")

        df = pd.read_csv(csv_file)
        df = df[df["throttle"] > 0.05].reset_index(drop=True)

        for (direction, ep_id), group in df.groupby(["direction", "episode_id"], sort=False):
            dir_key = str(direction).strip().lower()
            if int(ep_id) in skip_map.get(dir_key, set()):
                continue

            group = group.sort_values("frame_idx").reset_index(drop=True)
            if len(group) < SEQ_LEN + max_future:
                continue

            ep_windows = []
            for t in range(SEQ_LEN - 1, len(group) - max_future):
                # Reject windows spanning dropped/undo frames to maintain uniform temporal spacing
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
                        arr = preprocess_gray_frame(img, clahe_obj=clahe_obj, blend_alpha=HE_BLEND_ALPHA)
                        img_cache[full_path] = torch.from_numpy(arr).to(device)

                t_lbl = t + lead_steps
                target = group.loc[
                    t_lbl,
                    ["steering", "throttle", "left_speed", "right_speed", "is_recovery"],
                ].to_numpy(dtype=np.float32)

                start_steer = float(group.loc[t - SEQ_LEN + 1, "steering"])
                future_steer = np.array(
                    [float(group.loc[t_lbl + step, "steering"]) for step in LOOKAHEAD_STEPS],
                    dtype=np.float32,
                )

                ep_windows.append({
                    "img_paths": img_paths,
                    "target": target,
                    "start_steer": start_steer,
                    "future_steer": future_steer,
                    "weight": sample_weight,
                })

            if ep_windows:
                is_recov_ep = int(group["is_recovery"].mean() > 0.5)
                stratum = (dir_key, is_recov_ep)
                episodes_by_stratum.setdefault(stratum, []).append(ep_windows)

    rng = random.Random(SEED)
    train_samples, val_samples = [], []
    stratum_summary = {}

    for stratum, ep_list in sorted(episodes_by_stratum.items()):
        if len(ep_list) >= 3:
            rng.shuffle(ep_list)
            n_val = max(1, int(len(ep_list) * VAL_SPLIT))
            val_chunk = [w for ep in ep_list[:n_val] for w in ep]
            train_chunk = [w for ep in ep_list[n_val:] for w in ep]
        else:
            # Contiguous block split with a 15-frame purge gap prevents boundary leakage
            train_chunk, val_chunk = [], []
            purge_gap = 15
            for ep in ep_list:
                split_idx = int(len(ep) * (1.0 - VAL_SPLIT))
                if split_idx > purge_gap + 10:
                    train_chunk.extend(ep[: split_idx - purge_gap])
                    val_chunk.extend(ep[split_idx:])
                else:
                    train_chunk.extend(ep)

        train_samples.extend(train_chunk)
        val_samples.extend(val_chunk)
        stratum_summary[stratum] = (len(train_chunk), len(val_chunk))

    return train_samples, val_samples, stratum_summary


# Multi-task loss combining chicane-jerk weighting with balanced domain sample weights
class DomainChicaneWeightedBCLoss(nn.Module):
    def __init__(self, label_smoothing=LABEL_SMOOTHING):
        super().__init__()
        self.smooth_l1_elem = nn.SmoothL1Loss(beta=0.045, reduction="none")
        self.bce_elem = nn.BCEWithLogitsLoss(reduction="none")
        self.eps = label_smoothing

    def forward(self, preds, targets, future_preds, future_targets, domain_weights):
        upcoming_jerk = torch.abs(future_targets[:, 0] - targets[:, 0])
        chicane_weight = 1.0 + 2.0 * torch.clamp(upcoming_jerk, 0.0, 1.75)
        total_w = chicane_weight * domain_weights

        loss_steer = torch.mean(self.smooth_l1_elem(preds[:, 0], targets[:, 0]) * total_w)
        loss_future = torch.mean(self.smooth_l1_elem(future_preds, future_targets).mean(dim=1) * total_w)
        loss_throt = torch.mean(self.smooth_l1_elem(preds[:, 1], targets[:, 1]) * domain_weights)
        loss_wheels = torch.mean(self.smooth_l1_elem(preds[:, 2:4], targets[:, 2:4]).mean(dim=1) * domain_weights)

        smooth_recov = targets[:, 4] * (1.0 - 2.0 * self.eps) + self.eps
        loss_recov = torch.mean(self.bce_elem(preds[:, 4], smooth_recov) * domain_weights)

        return (
            (2.5 * loss_steer)
            + (1.0 * loss_future)
            + (0.5 * loss_throt)
            + (0.6 * loss_wheels)
            + (0.3 * loss_recov)
        )


# Computes validation MAE (steering, lookahead, throttle) and recovery accuracy for a domain
def evaluate_domain(model, loader, use_cuda):
    steer_err = fut_err = throt_err = 0.0
    rec_correct = 0

    with torch.no_grad():
        for frames, targets, future_targets, _ in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                preds, future_preds = model(frames, return_aux=True)
            steer_err += torch.abs(preds[:, 0].float() - targets[:, 0]).sum().item()
            fut_err += torch.abs(future_preds.float() - future_targets).mean(dim=1).sum().item()
            throt_err += torch.abs(preds[:, 1].float() - targets[:, 1]).sum().item()
            rec_pred = (torch.sigmoid(preds[:, 4].float()) > 0.5).float()
            rec_correct += (rec_pred == targets[:, 4]).sum().item()

    n = len(loader.dataset)
    s_mae = steer_err / n
    f_mae = fut_err / n
    t_mae = throt_err / n
    r_acc = rec_correct / n
    return s_mae, f_mae, t_mae, r_acc, (s_mae + 0.30 * f_mae + 0.50 * t_mae)


def train_v3_sun(from_scratch=False):
    configure_runtime(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    clahe_obj = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID) if USE_CLAHE else None

    img_cache = {}
    clean_tr, clean_va, clean_stats = load_domain_episodes(
        CLEAN_DIRS,
        img_cache,
        device,
        sample_weight=1.0,
        clahe_obj=clahe_obj,
        skip_map={"cw": set(), "ccw": {32, 33}},
        lead_steps=0,
    )
    shad_tr, shad_va, shad_stats = load_domain_episodes(
        SHADOW_DIRS,
        img_cache,
        device,
        sample_weight=SHADOW_SAMPLE_WEIGHT,
        clahe_obj=clahe_obj,
        skip_map={},
        lead_steps=SHADOW_LEAD_STEPS,
    )

    train_samples = clean_tr + shad_tr
    random.Random(SEED).shuffle(train_samples)

    vram_mb = (len(img_cache) * IMG_SIZE * IMG_SIZE) / (1024.0 * 1024.0)
    print(
        f"Device: {gpu_name} | LightHE_Alpha={HE_BLEND_ALPHA} | USE_CLAHE={USE_CLAHE} | "
        f"Cached {len(img_cache)} frames ({vram_mb:.1f} MB)"
    )
    print(f"Clean windows  : {len(clean_tr)} train / {len(clean_va)} val | Strata: {clean_stats}")
    print(f"Shadow windows : {len(shad_tr)} train / {len(shad_va)} val | Strata: {shad_stats}")

    train_loader = DataLoader(
        SunHardenedSequenceDataset(train_samples, img_cache, device=device, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    clean_val_loader = DataLoader(
        SunHardenedSequenceDataset(clean_va, img_cache, device=device, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    shadow_val_loader = DataLoader(
        SunHardenedSequenceDataset(shad_va, img_cache, device=device, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = MobileNetV3SmallSequentialBC(seq_len=SEQ_LEN).to(device)
    if not from_scratch:
        if not os.path.exists(BASE_CKPT_PATH):
            raise FileNotFoundError(f"Base v3 checkpoint not found: {BASE_CKPT_PATH}")
        ckpt = torch.load(BASE_CKPT_PATH, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)
        epochs = EPOCHS
        lr = LEARNING_RATE
        print(f"Mode: Fine-tuning from {os.path.basename(BASE_CKPT_PATH)} ({epochs} epochs, LR={lr})")
    else:
        epochs = 40
        lr = 2.0e-4
        print(f"Mode: Full training from ImageNet backbone ({epochs} epochs, LR={lr})")

    criterion = DomainChicaneWeightedBCLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.25, end_factor=1.0, total_iters=WARMUP_EPOCHS),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - WARMUP_EPOCHS), eta_min=1e-6),
        ],
        milestones=[WARMUP_EPOCHS],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_score = float("inf")
    clean_hist, shadow_hist = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for frames, targets, future_targets, weights in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                preds, future_preds = model(frames, return_aux=True)
                loss = criterion(preds, targets, future_preds, future_targets, weights)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * frames.size(0)

        scheduler.step()
        model.eval()

        train_loss = running_loss / len(train_loader.dataset)
        c_s, c_f, c_t, c_acc, c_metric = evaluate_domain(model, clean_val_loader, use_cuda)
        s_s, s_f, s_t, s_acc, s_metric = evaluate_domain(model, shadow_val_loader, use_cuda)

        # Equal 50/50 selection protects clean track stability alongside sun/shadow accuracy
        combined = 0.50 * c_metric + 0.50 * s_metric
        clean_hist.append(c_s)
        shadow_hist.append(s_s)

        saved_tag = ""
        if combined < best_score:
            best_score = combined
            torch.save({
                "epoch": epoch,
                "seq_len": SEQ_LEN,
                "img_size": IMG_SIZE,
                "arch": "mobilenet_v3_small_spatial3x3_gray_sun",
                "use_clahe": USE_CLAHE,
                "clahe_clip_limit": CLAHE_CLIP_LIMIT,
                "clahe_tile_grid": CLAHE_TILE_GRID,
                "he_blend_alpha": HE_BLEND_ALPHA,
                "model_state_dict": model.state_dict(),
                "clean_steer_mae": c_s,
                "shadow_steer_mae": s_s,
                "shadow_fut_mae": s_f,
                "shadow_recov_acc": s_acc,
            }, OUT_MODEL_PATH)
            saved_tag = " <-- [SAVED]"

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Loss: {train_loss:.4f} | "
            f"Clean Steer: {c_s:.4f} (Rec:{c_acc * 100:.0f}%) | "
            f"SunShadow Steer: {s_s:.4f} Fut: {s_f:.4f} (Rec:{s_acc * 100:.0f}%){saved_tag}"
        )

    # Save clean vs sun/shadow validation steering MAE curve
    plt.figure(figsize=(8.5, 4.5))
    plt.plot(range(1, epochs + 1), clean_hist, label="Clean Track Val Steer MAE", linewidth=2)
    plt.plot(range(1, epochs + 1), shadow_hist, label="Hard Sun/Shadow Val Steer MAE", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Steering MAE")
    plt.title("V3-Sun: Spatial 3x3 CoordConv + Light Histogram Equalization (Clean vs. Sun/Shadow)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"\nDone! Sun-hardened model saved to: {OUT_MODEL_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/Fine-tune V3-Sun Spatial BC with Light Histogram Equalization.")
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Train 40 epochs from ImageNet weights instead of fine-tuning best_bc_mobilenetv3_seq96_v3.pth",
    )
    args = parser.parse_args()
    train_v3_sun(from_scratch=args.from_scratch)
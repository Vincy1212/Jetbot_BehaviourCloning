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

# --- 1. MAIN SETTINGS & HYPERPARAMETERS ---
SEED = 42
BATCH_SIZE = 64
EPOCHS = 25
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.20

# Keep 35% of straight-line frames (|steering| < 0.05) in the training set
# so the model learns sharp corners and recoveries equally well
KEEP_STRAIGHT_RATIO = 0.35

# File and folder paths
script_dir = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(script_dir, "bc_dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "labels.csv")
MODEL_PATH = os.path.join(script_dir, "best_bc_resnet18.pth")
PLOT_PATH = os.path.join(script_dir, "training_curve.png")


def set_seed(seed=SEED):
    """Sets random seeds so training results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- 2. PYTORCH DATASET & DATA AUGMENTATION ---
class JetBotBCDataset(Dataset):
    """Loads (224x224 RGB image, steering angle) pairs for Behavior Cloning."""

    def __init__(self, dataframe, root_dir, is_train=True):
        self.df = dataframe.reset_index(drop=True)
        self.root_dir = root_dir
        self.is_train = is_train

        # Lighting and camera jitter augmentations (used only during training)
        self.color_aug = transforms.ColorJitter(brightness=0.30, contrast=0.30, saturation=0.25, hue=0.05)
        self.spatial_aug = transforms.Compose([
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.35),
            transforms.RandomAffine(degrees=3.0, translate=(0.03, 0.03), scale=(0.97, 1.03)),
        ])
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(os.path.join(self.root_dir, row["image_path"])).convert("RGB")
        steering = float(row["steering"])

        if self.is_train:
            image = self.color_aug(image)
            image = self.spatial_aug(image)

            # Horizontal mirror flip doubles curve data and removes left/right bias
            if random.random() < 0.5:
                image = TF.hflip(image)
                steering = -steering

        image = TF.resize(image, [224, 224])
        tensor_img = self.normalize(TF.to_tensor(image))
        target = torch.tensor([steering], dtype=torch.float32)
        return tensor_img, target


# --- 3. NEURAL NETWORK MODEL (RESNET-18) ---
def build_resnet18(freeze_early=False):
    """Creates a pre-trained ResNet-18 network that outputs a steering angle in [-1, +1]."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if freeze_early:
        for name, param in model.named_parameters():
            if not name.startswith(("layer3", "layer4", "fc")):
                param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 1),
        nn.Tanh()  # Keeps output smoothly bounded between -1.0 and +1.0
    )
    return model


# --- 4. DATA LOADING & STRAIGHT-FRAME BALANCING ---
def prepare_dataloaders():
    """Filters reverse frames, splits 80/20, balances straight driving, and builds DataLoaders."""
    df = pd.read_csv(CSV_PATH)
    total_raw = len(df)

    # Keep only forward-driving samples
    df = df[df["throttle"] > 0.05].reset_index(drop=True)
    print(f"Loaded {total_raw} samples -> kept {len(df)} forward-driving samples.")

    # Shuffle and split into 80% training and 20% validation
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    val_size = int(len(df) * VAL_SPLIT)
    val_df = df.iloc[:val_size].copy()
    train_df = df.iloc[val_size:].copy()

    # Downsample excess straight frames in the training set only
    is_straight = train_df["steering"].abs() < 0.05
    straight_df = train_df[is_straight].sample(frac=KEEP_STRAIGHT_RATIO, random_state=SEED)
    curved_df = train_df[~is_straight]
    train_balanced = pd.concat([straight_df, curved_df], axis=0).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    print(f"Training set:   {len(train_balanced)} samples (balanced straight/curve + augmentation)")
    print(f"Validation set: {len(val_df)} samples (unmodified 20% hold-out)")

    use_cuda = torch.cuda.is_available()
    train_loader = DataLoader(JetBotBCDataset(train_balanced, IMAGES_DIR, is_train=True),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=use_cuda)
    val_loader = DataLoader(JetBotBCDataset(val_df, IMAGES_DIR, is_train=False),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=use_cuda)
    return train_loader, val_loader


# --- 5. TRAINING & VALIDATION LOOP ---
def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ResNet-18 on device: {device}")

    train_loader, val_loader = prepare_dataloaders()
    model = build_resnet18(freeze_early=False).to(device)

    # SmoothL1Loss reduces the impact of occasional noisy human steering spikes
    criterion = nn.SmoothL1Loss(beta=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, EPOCHS + 1):
        # Training phase
        model.train()
        train_loss_sum = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(images)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * images.size(0)

        train_loss = train_loss_sum / len(train_loader.dataset)

        # Validation phase
        model.eval()
        val_loss_sum = 0.0
        val_mae_sum = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

                preds = model(images)
                val_loss_sum += criterion(preds, targets).item() * images.size(0)
                val_mae_sum += torch.abs(preds - targets).sum().item()

        val_loss = val_loss_sum / len(val_loader.dataset)
        val_mae = val_mae_sum / len(val_loader.dataset)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Save checkpoint whenever validation loss improves
        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "val_mae": val_mae,
            }, MODEL_PATH)
            saved_tag = "  <-- [SAVED BEST]"

        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.4f}{saved_tag}")

    print(f"\nTraining complete! Best Val Loss: {best_val_loss:.4f} -> Saved to: {MODEL_PATH}")

    # Save loss plot
    plt.figure(figsize=(8, 4.5))
    plt.plot(range(1, EPOCHS + 1), history["train_loss"], label="Train Loss (SmoothL1)", linewidth=2)
    plt.plot(range(1, EPOCHS + 1), history["val_loss"], label="Validation Loss (SmoothL1)", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ResNet-18 Behavioral Cloning Training Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    print(f"Training curve saved to: {PLOT_PATH}")


if __name__ == "__main__":
    train()
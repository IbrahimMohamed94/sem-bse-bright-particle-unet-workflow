#!/usr/bin/env python3
"""
Step 4 for the bright_particle_ml package:
Train a U-Net segmentation model to predict bright-particle masks from SEM/BSE patches.

Input:
    data/ml_patches_2205_1hr/patch_index.csv

Expected columns:
    image_patch_path, mask_patch_path, split, patch_id

"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# -----------------------------
# Reproducibility
# -----------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Dataset
# -----------------------------


class BrightParticlePatchDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, augment: bool = False):
        self.df = dataframe.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32)
        arr = arr / 255.0
        return arr

    @staticmethod
    def _read_mask(path: Path) -> np.ndarray:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32)
        arr = (arr > 0).astype(np.float32)
        return arr

    @staticmethod
    def _augment(image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Random horizontal flip
        if random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        # Random vertical flip
        if random.random() < 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()

        # Random 90-degree rotation
        k = random.randint(0, 3)
        if k > 0:
            image = np.rot90(image, k).copy()
            mask = np.rot90(mask, k).copy()

        # Small brightness/contrast perturbation for image only
        if random.random() < 0.5:
            contrast = random.uniform(0.90, 1.10)
            brightness = random.uniform(-0.05, 0.05)
            image = np.clip(image * contrast + brightness, 0.0, 1.0)

        # Small Gaussian noise for image only
        if random.random() < 0.3:
            noise = np.random.normal(loc=0.0, scale=0.015, size=image.shape).astype(np.float32)
            image = np.clip(image + noise, 0.0, 1.0)

        return image, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        image_path = Path(row["image_patch_path"])
        mask_path = Path(row["mask_patch_path"])

        image = self._read_image(image_path)
        mask = self._read_mask(mask_path)

        if image.shape != mask.shape:
            raise ValueError(f"Image/mask size mismatch: {image_path} and {mask_path}")

        if self.augment:
            image, mask = self._augment(image, mask)

        # Add channel dimension: [H, W] -> [1, H, W]
        image_tensor = torch.from_numpy(image[None, :, :]).float()
        mask_tensor = torch.from_numpy(mask[None, :, :]).float()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "patch_id": str(row["patch_id"]),
        }


# -----------------------------
# U-Net model
# -----------------------------


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetSmall(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 16):
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.enc1 = ConvBlock(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(c1, c2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(c2, c3)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(c3, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 + c3, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 + c2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 + c1, c1)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    @staticmethod
    def _match_size(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != reference.shape[-2:]:
            x = F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = self._match_size(d3, e3)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._match_size(d2, e2)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._match_size(d1, e1)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.out_conv(d1)


# -----------------------------
# Loss and metrics
# -----------------------------


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)

        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets, dims)
        union = torch.sum(probs, dims) + torch.sum(targets, dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


@torch.no_grad()
def compute_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = (targets >= 0.5).float()

    dims = (1, 2, 3)
    intersection = torch.sum(preds * targets, dims)
    pred_sum = torch.sum(preds, dims)
    target_sum = torch.sum(targets, dims)
    union_sum = pred_sum + target_sum

    dice = (2.0 * intersection + 1.0) / (union_sum + 1.0)
    iou = (intersection + 1.0) / (pred_sum + target_sum - intersection + 1.0)

    precision = (intersection + 1.0) / (pred_sum + 1.0)
    recall = (intersection + 1.0) / (target_sum + 1.0)

    return {
        "dice": float(dice.mean().item()),
        "iou": float(iou.mean().item()),
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
    }


# -----------------------------
# Training and validation
# -----------------------------


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    metric_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    num_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        metrics = compute_metrics(logits.detach(), masks)
        total_loss += float(loss.item())
        for key in metric_sums:
            metric_sums[key] += metrics[key]
        num_batches += 1

    out = {"loss": total_loss / max(num_batches, 1)}
    out.update({key: value / max(num_batches, 1) for key, value in metric_sums.items()})
    return out


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    metric_sums = {"dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    num_batches = 0

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        metrics = compute_metrics(logits, masks)
        total_loss += float(loss.item())
        for key in metric_sums:
            metric_sums[key] += metrics[key]
        num_batches += 1

    out = {"loss": total_loss / max(num_batches, 1)}
    out.update({key: value / max(num_batches, 1) for key, value in metric_sums.items()})
    return out


# -----------------------------
# Saving helpers
# -----------------------------


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
    best_val_dice: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_dice": best_val_dice,
            "args": vars(args),
        },
        path,
    )


def plot_training_curve(log_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(log_df["epoch"], log_df["train_loss"], label="Train loss")
    ax1.plot(log_df["epoch"], log_df["val_loss"], label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twinx()
    ax2.plot(log_df["epoch"], log_df["train_dice"], linestyle="--", label="Train Dice")
    ax2.plot(log_df["epoch"], log_df["val_dice"], linestyle="--", label="Val Dice")
    ax2.set_ylabel("Dice")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_validation_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    max_images: int = 12,
    threshold: float = 0.5,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    saved = 0
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        patch_ids = batch["patch_id"]

        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

        for i in range(images.size(0)):
            if saved >= max_images:
                return

            image_np = images[i, 0].cpu().numpy()
            mask_np = masks[i, 0].cpu().numpy()
            prob_np = probs[i, 0].cpu().numpy()
            pred_np = preds[i, 0].cpu().numpy()

            fig, axes = plt.subplots(1, 4, figsize=(12, 3))
            axes[0].imshow(image_np, cmap="gray")
            axes[0].set_title("Image")
            axes[1].imshow(mask_np, cmap="gray")
            axes[1].set_title("Target mask")
            axes[2].imshow(prob_np, cmap="gray", vmin=0, vmax=1)
            axes[2].set_title("Predicted prob.")
            axes[3].imshow(pred_np, cmap="gray")
            axes[3].set_title("Predicted mask")

            for ax in axes:
                ax.axis("off")

            fig.suptitle(str(patch_ids[i]), fontsize=10)
            fig.tight_layout()
            fig.savefig(output_dir / f"{patch_ids[i]}_prediction.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

            saved += 1


# -----------------------------
# Argument parsing
# -----------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for bright-particle segmentation.")

    parser.add_argument("--patch_index_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--base_channels", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--num_workers", type=int, default=0)

    parser.add_argument("--bce_weight", type=float, default=0.5)
    parser.add_argument("--dice_weight", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"Using device: {device}")

    patch_df = pd.read_csv(args.patch_index_csv)
    required_cols = {"image_patch_path", "mask_patch_path", "split", "patch_id"}
    missing = required_cols - set(patch_df.columns)
    if missing:
        raise ValueError(f"Patch index is missing required columns: {sorted(missing)}")

    train_df = patch_df[patch_df["split"] == "train"].reset_index(drop=True)
    val_df = patch_df[patch_df["split"] == "val"].reset_index(drop=True)

    if train_df.empty:
        raise ValueError("No training patches found. Check split column in patch_index.csv.")
    if val_df.empty:
        raise ValueError("No validation patches found. Check split column in patch_index.csv.")

    print(f"Train patches: {len(train_df)}")
    print(f"Validation patches: {len(val_df)}")

    train_dataset = BrightParticlePatchDataset(train_df, augment=True)
    val_dataset = BrightParticlePatchDataset(val_df, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNetSmall(in_channels=1, out_channels=1, base_channels=args.base_channels).to(device)
    criterion = BCEDiceLoss(bce_weight=args.bce_weight, dice_weight=args.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
    )

    # Save run configuration.
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    log_rows: List[Dict[str, float]] = []
    best_val_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)

        scheduler.step(val_metrics["dice"])

        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
        }
        log_rows.append(row)

        print(
            f"train loss={row['train_loss']:.4f}, train Dice={row['train_dice']:.4f} | "
            f"val loss={row['val_loss']:.4f}, val Dice={row['val_dice']:.4f}, "
            f"val IoU={row['val_iou']:.4f}, val Precision={row['val_precision']:.4f}, "
            f"val Recall={row['val_recall']:.4f}"
        )

        # Save log every epoch.
        log_df = pd.DataFrame(log_rows)
        log_df.to_csv(output_dir / "training_log.csv", index=False)
        plot_training_curve(log_df, output_dir / "training_curve.png")

        # Save best model by validation Dice.
        if val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            save_checkpoint(
                output_dir / "best_model.pth",
                model,
                optimizer,
                epoch,
                args,
                best_val_dice,
            )
            print(f"Saved new best model with val Dice={best_val_dice:.4f}")

        # Save last model every epoch.
        save_checkpoint(
            output_dir / "last_model.pth",
            model,
            optimizer,
            epoch,
            args,
            best_val_dice,
        )

    # Save example validation predictions from the final model.
    save_validation_predictions(
        model=model,
        loader=val_loader,
        device=device,
        output_dir=output_dir / "validation_predictions_final",
        max_images=12,
        threshold=args.threshold,
    )

    print("\nTraining complete.")
    print(f"Best validation Dice: {best_val_dice:.4f}")
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()

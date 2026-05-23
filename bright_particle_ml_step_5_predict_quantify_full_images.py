#!/usr/bin/env python3
"""
Step 5 for the bright_particle_ml package:
Use the trained U-Net model to predict bright-particle masks on full cropped SEM/BSE images,
then quantify the predicted particles using the same quantitative metrics.

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from skimage import measure, morphology, segmentation, util
from skimage.color import gray2rgb
from skimage.io import imsave

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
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
# Basic utilities
# -----------------------------


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path: Path, device: torch.device, base_channels_override: int | None = None) -> UNetSmall:
    checkpoint = torch.load(model_path, map_location=device)
    saved_args = checkpoint.get("args", {})
    base_channels = int(base_channels_override or saved_args.get("base_channels", 16))

    model = UNetSmall(in_channels=1, out_channels=1, base_channels=base_channels)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def read_grayscale(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = 255 * (arr - arr.min()) / max(arr.max() - arr.min(), 1e-8)
        arr = arr.astype(np.uint8)
    return arr


def read_binary_mask(path: Path) -> np.ndarray:
    arr = read_grayscale(path)
    return arr > 0


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imsave(path, util.img_as_ubyte(mask.astype(bool)), check_contrast=False)


def save_probability_map(prob: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prob_uint8 = np.clip(prob * 255, 0, 255).astype(np.uint8)
    imsave(path, prob_uint8, check_contrast=False)


def generate_patch_starts(length: int, patch_size: int, stride: int) -> List[int]:
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def pad_to_patch_size(image: np.ndarray, patch_size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = image.shape[:2]
    pad_h = max(patch_size - h, 0)
    pad_w = max(patch_size - w, 0)
    if pad_h == 0 and pad_w == 0:
        return image, (h, w)
    padded = np.pad(image, pad_width=((0, pad_h), (0, pad_w)), mode="reflect")
    return padded, (h, w)


# -----------------------------
# Prediction
# -----------------------------


@torch.no_grad()
def predict_probability_full_image(
    image: np.ndarray,
    model: nn.Module,
    device: torch.device,
    patch_size: int,
    stride: int,
) -> np.ndarray:
    """Predict full-image probability map by sliding-window patch averaging."""
    original_h, original_w = image.shape[:2]
    padded, original_shape = pad_to_patch_size(image, patch_size)
    h, w = padded.shape[:2]

    prob_sum = np.zeros((h, w), dtype=np.float32)
    count_sum = np.zeros((h, w), dtype=np.float32)

    y_starts = generate_patch_starts(h, patch_size, stride)
    x_starts = generate_patch_starts(w, patch_size, stride)

    for y in y_starts:
        for x in x_starts:
            patch = padded[y:y + patch_size, x:x + patch_size].astype(np.float32) / 255.0
            tensor = torch.from_numpy(patch[None, None, :, :]).float().to(device)
            logits = model(tensor)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)

            prob_sum[y:y + patch_size, x:x + patch_size] += prob
            count_sum[y:y + patch_size, x:x + patch_size] += 1.0

    probability = prob_sum / np.maximum(count_sum, 1e-8)
    probability = probability[:original_h, :original_w]
    return probability


# -----------------------------
# Mask cleanup and quantification
# -----------------------------


def clean_predicted_mask(
    mask: np.ndarray,
    scale_um_per_pixel: float,
    min_area_um2: float,
    min_hole_area_um2: float,
    closing_radius_px: int,
    clear_border_particles: bool = False,
) -> np.ndarray:
    px_area_um2 = scale_um_per_pixel ** 2
    min_area_px = max(int(round(min_area_um2 / px_area_um2)), 1)
    min_hole_area_px = max(int(round(min_hole_area_um2 / px_area_um2)), 1) if min_hole_area_um2 > 0 else 0

    cleaned = mask.astype(bool)

    if closing_radius_px and closing_radius_px > 0:
        cleaned = morphology.binary_closing(cleaned, morphology.disk(closing_radius_px))

    cleaned = morphology.remove_small_objects(cleaned, min_size=min_area_px)

    if min_hole_area_px > 0:
        cleaned = morphology.remove_small_holes(cleaned, area_threshold=min_hole_area_px)

    if clear_border_particles:
        cleaned = segmentation.clear_border(cleaned)

    return cleaned.astype(bool)


def quantify_particles(
    mask: np.ndarray,
    image: np.ndarray,
    scale_um_per_pixel: float,
    image_name: str,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    label_img = measure.label(mask, connectivity=2)

    props = measure.regionprops_table(
        label_img,
        intensity_image=image,
        properties=(
            "label",
            "area",
            "perimeter",
            "centroid",
            "bbox",
            "major_axis_length",
            "minor_axis_length",
            "equivalent_diameter",
            "eccentricity",
            "solidity",
            "orientation",
            "mean_intensity",
            "max_intensity",
            "min_intensity",
        ),
    )

    particles = pd.DataFrame(props)

    total_area_px = int(mask.size)
    total_area_um2 = total_area_px * scale_um_per_pixel**2
    bright_area_px = int(mask.sum())
    bright_area_um2 = bright_area_px * scale_um_per_pixel**2

    if particles.empty:
        summary = {
            "image_name": image_name,
            "image_height_px": int(mask.shape[0]),
            "image_width_px": int(mask.shape[1]),
            "scale_um_per_pixel": float(scale_um_per_pixel),
            "analysed_area_um2": float(total_area_um2),
            "bright_area_fraction_percent": 0.0,
            "bright_area_um2": 0.0,
            "particle_count": 0,
            "particle_density_per_um2": 0.0,
            "mean_particle_area_um2": np.nan,
            "median_particle_area_um2": np.nan,
            "mean_equivalent_diameter_um": np.nan,
        }
        return particles, summary

    particles = particles.rename(
        columns={
            "centroid-0": "centroid_y_px",
            "centroid-1": "centroid_x_px",
            "bbox-0": "bbox_min_row_px",
            "bbox-1": "bbox_min_col_px",
            "bbox-2": "bbox_max_row_px",
            "bbox-3": "bbox_max_col_px",
        }
    )

    s = scale_um_per_pixel
    particles["image_name"] = image_name
    particles["area_px"] = particles["area"].astype(float)
    particles["area_um2"] = particles["area_px"] * s**2
    particles["perimeter_um"] = particles["perimeter"].astype(float) * s
    particles["equivalent_diameter_um"] = particles["equivalent_diameter"].astype(float) * s
    particles["major_axis_length_um"] = particles["major_axis_length"].astype(float) * s
    particles["minor_axis_length_um"] = particles["minor_axis_length"].astype(float) * s
    particles["centroid_x_um"] = particles["centroid_x_px"].astype(float) * s
    particles["centroid_y_um"] = particles["centroid_y_px"].astype(float) * s
    particles["aspect_ratio"] = particles["major_axis_length"] / particles["minor_axis_length"].replace(0, np.nan)
    particles["circularity"] = (
        4 * np.pi * particles["area_px"] / (particles["perimeter"].replace(0, np.nan) ** 2)
    )

    particle_count = int(len(particles))

    summary = {
        "image_name": image_name,
        "image_height_px": int(mask.shape[0]),
        "image_width_px": int(mask.shape[1]),
        "scale_um_per_pixel": float(s),
        "analysed_area_um2": float(total_area_um2),
        "bright_area_fraction_percent": float(100 * bright_area_px / total_area_px),
        "bright_area_um2": float(bright_area_um2),
        "particle_count": particle_count,
        "particle_density_per_um2": float(particle_count / total_area_um2),
        "mean_particle_area_um2": float(particles["area_um2"].mean()),
        "median_particle_area_um2": float(particles["area_um2"].median()),
        "mean_equivalent_diameter_um": float(particles["equivalent_diameter_um"].mean()),
    }

    return particles, summary


# -----------------------------
# Visual outputs and comparison metrics
# -----------------------------


def make_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = gray2rgb(image)
    boundaries = segmentation.find_boundaries(mask, mode="outer")
    rgb[boundaries, 0] = 255
    rgb[boundaries, 1] = 0
    rgb[boundaries, 2] = 0
    return rgb.astype(np.uint8)


def mask_metrics(pred_mask: np.ndarray, target_mask: np.ndarray) -> Dict[str, float]:
    pred = pred_mask.astype(bool)
    target = target_mask.astype(bool)

    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, np.logical_not(target)).sum()
    fn = np.logical_and(np.logical_not(pred), target).sum()

    dice = (2 * tp + 1) / (2 * tp + fp + fn + 1)
    iou = (tp + 1) / (tp + fp + fn + 1)
    precision = (tp + 1) / (tp + fp + 1)
    recall = (tp + 1) / (tp + fn + 1)

    return {
        "pixel_dice_vs_manual": float(dice),
        "pixel_iou_vs_manual": float(iou),
        "pixel_precision_vs_manual": float(precision),
        "pixel_recall_vs_manual": float(recall),
    }


def save_comparison_figure(
    image: np.ndarray,
    manual_mask: np.ndarray | None,
    probability: np.ndarray,
    predicted_mask: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if manual_mask is None:
        fig, axes = plt.subplots(1, 4, figsize=(14, 4))
        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Image")
        axes[1].imshow(probability, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("ML probability")
        axes[2].imshow(predicted_mask, cmap="gray")
        axes[2].set_title("ML mask")
        axes[3].imshow(make_overlay(image, predicted_mask))
        axes[3].set_title("ML overlay")
    else:
        fig, axes = plt.subplots(1, 5, figsize=(18, 4))
        axes[0].imshow(image, cmap="gray")
        axes[0].set_title("Image")
        axes[1].imshow(manual_mask, cmap="gray")
        axes[1].set_title("Manual mask")
        axes[2].imshow(probability, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("ML probability")
        axes[3].imshow(predicted_mask, cmap="gray")
        axes[3].set_title("ML mask")
        axes[4].imshow(make_overlay(image, predicted_mask))
        axes[4].set_title("ML overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Main processing
# -----------------------------


def process_one_image(
    row: pd.Series,
    model: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    output_dir = Path(args.output_dir)

    image_path = Path(row["image_path"])
    mask_path = Path(row["mask_path"]) if "mask_path" in row and pd.notna(row["mask_path"]) else None
    sample_id = str(row["sample_id"])

    image = read_grayscale(image_path)
    manual_mask = read_binary_mask(mask_path) if mask_path is not None and mask_path.exists() else None

    probability = predict_probability_full_image(
        image=image,
        model=model,
        device=device,
        patch_size=args.patch_size,
        stride=args.stride,
    )

    raw_pred_mask = probability >= args.threshold
    pred_mask = clean_predicted_mask(
        raw_pred_mask,
        scale_um_per_pixel=args.scale_um_per_pixel,
        min_area_um2=args.min_area_um2,
        min_hole_area_um2=args.min_hole_area_um2,
        closing_radius_px=args.closing_radius_px,
        clear_border_particles=args.clear_border_particles,
    )

    probability_path = output_dir / "probability_maps" / f"{sample_id}_probability.png"
    pred_mask_path = output_dir / "predicted_masks" / f"{sample_id}_ml_mask.png"
    overlay_path = output_dir / "overlays" / f"{sample_id}_ml_overlay.png"
    comparison_path = output_dir / "comparison_figures" / f"{sample_id}_ml_comparison.png"
    particle_table_path = output_dir / "particle_tables" / f"{sample_id}_ml_particles.csv"

    save_probability_map(probability, probability_path)
    save_mask(pred_mask, pred_mask_path)

    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    imsave(overlay_path, make_overlay(image, pred_mask), check_contrast=False)

    save_comparison_figure(image, manual_mask, probability, pred_mask, comparison_path, sample_id)

    particles, pred_summary = quantify_particles(
        mask=pred_mask,
        image=image,
        scale_um_per_pixel=args.scale_um_per_pixel,
        image_name=image_path.name,
    )
    particle_table_path.parent.mkdir(parents=True, exist_ok=True)
    particles.to_csv(particle_table_path, index=False)

    pred_summary.update(
        {
            "sample_id": sample_id,
            "image_path": str(image_path).replace("\\", "/"),
            "probability_path": str(probability_path).replace("\\", "/"),
            "predicted_mask_path": str(pred_mask_path).replace("\\", "/"),
            "overlay_path": str(overlay_path).replace("\\", "/"),
            "threshold_probability": float(args.threshold),
            "min_area_um2": float(args.min_area_um2),
            "min_hole_area_um2": float(args.min_hole_area_um2),
            "closing_radius_px": int(args.closing_radius_px),
        }
    )

    comparison_summary: Dict[str, float] = {"sample_id": sample_id}

    if manual_mask is not None:
        _, manual_summary = quantify_particles(
            mask=manual_mask,
            image=image,
            scale_um_per_pixel=args.scale_um_per_pixel,
            image_name=image_path.name,
        )

        comparison_summary.update(mask_metrics(pred_mask, manual_mask))
        comparison_summary.update(
            {
                "manual_area_fraction_percent": manual_summary["bright_area_fraction_percent"],
                "ml_area_fraction_percent": pred_summary["bright_area_fraction_percent"],
                "area_fraction_difference_ml_minus_manual": pred_summary["bright_area_fraction_percent"] - manual_summary["bright_area_fraction_percent"],
                "manual_particle_count": manual_summary["particle_count"],
                "ml_particle_count": pred_summary["particle_count"],
                "particle_count_difference_ml_minus_manual": pred_summary["particle_count"] - manual_summary["particle_count"],
                "manual_mean_particle_area_um2": manual_summary["mean_particle_area_um2"],
                "ml_mean_particle_area_um2": pred_summary["mean_particle_area_um2"],
                "mean_particle_area_difference_ml_minus_manual": pred_summary["mean_particle_area_um2"] - manual_summary["mean_particle_area_um2"],
            }
        )

    return pred_summary, comparison_summary


# -----------------------------
# Argument parsing
# -----------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict and quantify full-image bright-particle masks using trained U-Net.")

    parser.add_argument("--dataset_index_csv", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary ML mask.")
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--scale_um_per_pixel", type=float, required=True)

    parser.add_argument("--min_area_um2", type=float, default=0.10)
    parser.add_argument("--min_hole_area_um2", type=float, default=0.02)
    parser.add_argument("--closing_radius_px", type=int, default=1)
    parser.add_argument("--clear_border_particles", action="store_true")

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--base_channels", type=int, default=None, help="Usually not needed; loaded from checkpoint.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary_tables").mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print(f"Using device: {device}")

    model = load_model(Path(args.model_path), device=device, base_channels_override=args.base_channels)

    df = pd.read_csv(args.dataset_index_csv)
    required_cols = {"sample_id", "image_path"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset index is missing required columns: {sorted(missing)}")

    pred_summaries: List[Dict[str, float]] = []
    comparison_summaries: List[Dict[str, float]] = []

    print(f"Predicting {len(df)} image(s)...")
    for i, row in df.iterrows():
        print(f"[{i + 1}/{len(df)}] {row['sample_id']}")
        pred_summary, comparison_summary = process_one_image(row, model, device, args)
        pred_summaries.append(pred_summary)
        comparison_summaries.append(comparison_summary)

    pred_df = pd.DataFrame(pred_summaries)
    pred_summary_path = output_dir / "summary_tables" / "predicted_image_summary.csv"
    pred_df.to_csv(pred_summary_path, index=False)

    comparison_df = pd.DataFrame(comparison_summaries)
    comparison_path = output_dir / "summary_tables" / "manual_vs_ml_summary.csv"
    comparison_df.to_csv(comparison_path, index=False)

    print("Done.")
    print(f"Predicted summary saved to: {pred_summary_path}")
    print(f"Manual vs ML summary saved to: {comparison_path}")

    if "pixel_dice_vs_manual" in comparison_df.columns:
        print("Mean comparison against manual masks:")
        print(f"  Dice: {comparison_df['pixel_dice_vs_manual'].mean():.4f}")
        print(f"  IoU: {comparison_df['pixel_iou_vs_manual'].mean():.4f}")
        print(f"  Area fraction difference: {comparison_df['area_fraction_difference_ml_minus_manual'].mean():.4f} percentage points")
        print(f"  Particle count difference: {comparison_df['particle_count_difference_ml_minus_manual'].mean():.2f}")


if __name__ == "__main__":
    main()

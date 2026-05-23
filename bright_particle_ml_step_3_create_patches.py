#!/usr/bin/env python3
"""
Step 3 for the bright_particle_ml package:
Create image/mask patches for ML segmentation training.

Input:
    data/ml_dataset_index_2205_1hr.csv

This CSV should contain image_path, mask_path, split, sample_id, and metadata columns.

"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image


VALID_SPLITS = {"train", "val", "test"}


def read_grayscale(path: Path) -> np.ndarray:
    """Read image as uint8 grayscale."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = 255 * (arr - arr.min()) / max(arr.max() - arr.min(), 1e-8)
        arr = arr.astype(np.uint8)
    return arr


def read_binary_mask(path: Path) -> np.ndarray:
    """Read mask as binary uint8: 0 background, 255 bright particles."""
    arr = read_grayscale(path)
    mask = arr > 0
    return (mask.astype(np.uint8) * 255)


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def generate_patch_starts(length: int, patch_size: int, stride: int) -> List[int]:
    """Generate patch start positions, ensuring the last patch reaches the image edge."""
    if length <= patch_size:
        return [0]

    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def pad_to_patch_size(image: np.ndarray, mask: np.ndarray, patch_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pad image and mask if they are smaller than patch_size."""
    h, w = image.shape[:2]
    pad_h = max(patch_size - h, 0)
    pad_w = max(patch_size - w, 0)

    if pad_h == 0 and pad_w == 0:
        return image, mask

    image_padded = np.pad(
        image,
        pad_width=((0, pad_h), (0, pad_w)),
        mode="reflect",
    )
    mask_padded = np.pad(
        mask,
        pad_width=((0, pad_h), (0, pad_w)),
        mode="constant",
        constant_values=0,
    )
    return image_padded, mask_padded


def should_keep_patch(
    bright_fraction: float,
    min_bright_fraction: float,
    keep_empty_fraction: float,
    rng: random.Random,
) -> bool:
    """
    Keep all positive patches above min_bright_fraction.
    Keep only a fraction of nearly empty/background patches.
    """
    if bright_fraction >= min_bright_fraction:
        return True
    return rng.random() < keep_empty_fraction


def create_patches_for_sample(
    row: pd.Series,
    output_dir: Path,
    patch_size: int,
    stride: int,
    min_bright_fraction: float,
    keep_empty_fraction: float,
    rng: random.Random,
) -> List[Dict[str, object]]:
    """Create patches for one image/mask pair."""
    image_path = Path(row["image_path"])
    mask_path = Path(row["mask_path"])
    sample_id = str(row["sample_id"])
    split = str(row["split"])

    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}' for sample {sample_id}. Expected one of {VALID_SPLITS}")

    image = read_grayscale(image_path)
    mask = read_binary_mask(mask_path)

    if image.shape != mask.shape:
        raise ValueError(
            f"Image/mask shape mismatch for {sample_id}: image {image.shape}, mask {mask.shape}"
        )

    image, mask = pad_to_patch_size(image, mask, patch_size)
    h, w = image.shape[:2]

    y_starts = generate_patch_starts(h, patch_size, stride)
    x_starts = generate_patch_starts(w, patch_size, stride)

    patch_rows: List[Dict[str, object]] = []
    patch_number = 0

    for y in y_starts:
        for x in x_starts:
            image_patch = image[y:y + patch_size, x:x + patch_size]
            mask_patch = mask[y:y + patch_size, x:x + patch_size]

            bright_fraction = float((mask_patch > 0).sum() / mask_patch.size)

            if not should_keep_patch(
                bright_fraction=bright_fraction,
                min_bright_fraction=min_bright_fraction,
                keep_empty_fraction=keep_empty_fraction,
                rng=rng,
            ):
                continue

            patch_number += 1
            patch_id = f"{sample_id}_y{y:04d}_x{x:04d}"

            patch_image_path = output_dir / "images" / split / f"{patch_id}.png"
            patch_mask_path = output_dir / "masks" / split / f"{patch_id}_mask.png"

            save_png(image_patch, patch_image_path)
            save_png(mask_patch, patch_mask_path)

            patch_rows.append(
                {
                    "patch_id": patch_id,
                    "sample_id": sample_id,
                    "split": split,
                    "image_patch_path": str(patch_image_path).replace("\\", "/"),
                    "mask_patch_path": str(patch_mask_path).replace("\\", "/"),
                    "source_image_path": str(image_path).replace("\\", "/"),
                    "source_mask_path": str(mask_path).replace("\\", "/"),
                    "x_px": int(x),
                    "y_px": int(y),
                    "patch_size": int(patch_size),
                    "bright_fraction": bright_fraction,
                    "bright_area_pixels": int((mask_patch > 0).sum()),
                    "batch_name": row.get("batch_name", ""),
                    "material": row.get("material", ""),
                    "temperature_C": row.get("temperature_C", np.nan),
                    "aging_time_label": row.get("aging_time_label", ""),
                    "aging_time_h": row.get("aging_time_h", np.nan),
                    "scale_um_per_pixel": row.get("scale_um_per_pixel", np.nan),
                }
            )

    return patch_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create ML training patches from cropped SEM images and masks.")

    parser.add_argument("--dataset_index_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)

    parser.add_argument(
        "--min_bright_fraction",
        type=float,
        default=0.0001,
        help="Patches with bright fraction above this are kept. Default 0.0001 = 0.01 percent.",
    )
    parser.add_argument(
        "--keep_empty_fraction",
        type=float,
        default=0.25,
        help="Fraction of nearly empty/background patches to keep. Use 1.0 to keep all patches.",
    )
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dataset_index_csv = Path(args.dataset_index_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_index_csv)

    required_cols = {"sample_id", "image_path", "mask_path", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset index is missing required columns: {sorted(missing)}")

    rng = random.Random(args.seed)
    all_patch_rows: List[Dict[str, object]] = []

    print(f"Creating patches from {len(df)} image/mask pairs...")

    for i, row in df.iterrows():
        sample_id = row["sample_id"]
        print(f"[{i + 1}/{len(df)}] {sample_id}")
        patch_rows = create_patches_for_sample(
            row=row,
            output_dir=output_dir,
            patch_size=args.patch_size,
            stride=args.stride,
            min_bright_fraction=args.min_bright_fraction,
            keep_empty_fraction=args.keep_empty_fraction,
            rng=rng,
        )
        all_patch_rows.extend(patch_rows)

    patch_df = pd.DataFrame(all_patch_rows)
    patch_index_path = output_dir / "patch_index.csv"
    patch_df.to_csv(patch_index_path, index=False)

    summary_rows = []
    if not patch_df.empty:
        for split, group in patch_df.groupby("split"):
            summary_rows.append(
                {
                    "split": split,
                    "num_patches": len(group),
                    "mean_bright_fraction": group["bright_fraction"].mean(),
                    "median_bright_fraction": group["bright_fraction"].median(),
                    "num_empty_or_nearly_empty_patches": int((group["bright_fraction"] < args.min_bright_fraction).sum()),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "patch_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("Done.")
    print(f"Patch index saved to: {patch_index_path}")
    print(f"Patch summary saved to: {summary_path}")
    print("Patch counts:")
    if patch_df.empty:
        print("No patches were created. Try lowering --min_bright_fraction or increasing --keep_empty_fraction.")
    else:
        print(patch_df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()

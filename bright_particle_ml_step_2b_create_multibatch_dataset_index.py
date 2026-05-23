#!/usr/bin/env python3
"""
Step 2B for the bright_particle_ml package:
Create one combined multi-batch / multi-condition dataset index from a batch configuration CSV.

Recommended split for your 26-image batches:
    __5  to __22  -> train
    __23 to __25  -> val
    __26 to __30  -> test

"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image


REQUIRED_CONFIG_COLUMNS = {
    "batch_name",
    "raw_dir",
    "processed_dir",
    "material",
    "temperature_C",
    "aging_time_label",
    "aging_time_h",
    "scale_um_per_pixel",
    "bottom_crop",
    "bright_threshold",
    "threshold_operator",
    "min_area_um2",
    "gaussian_sigma",
    "closing_radius_px",
    "min_hole_area_um2",
}


def read_image_size(path: Path) -> Tuple[int, int]:
    """Return image width and height."""
    with Image.open(path) as img:
        width, height = img.size
    return width, height


def check_mask_binary(mask_path: Path) -> bool:
    """Check whether a mask contains only binary-like values."""
    with Image.open(mask_path) as img:
        arr = np.asarray(img.convert("L"))
    unique_vals = set(np.unique(arr).tolist())
    return unique_vals.issubset({0, 1, 255})


def extract_image_index(sample_id: str) -> Optional[int]:
    """Extract final image index from names like 2205_1hr_850C__26."""
    match = re.search(r"__(\d+)$", sample_id)
    if match:
        return int(match.group(1))

    # Fallback for accidental single-underscore pattern ending in _30.
    match = re.search(r"_(\d+)$", sample_id)
    if match:
        return int(match.group(1))

    return None


def assign_split_from_index(
    image_index: int,
    train_start: int,
    train_end: int,
    val_start: int,
    val_end: int,
    test_start: int,
    test_end: int,
) -> str:
    """Assign split based on image number."""
    if train_start <= image_index <= train_end:
        return "train"
    if val_start <= image_index <= val_end:
        return "val"
    if test_start <= image_index <= test_end:
        return "test"
    return "exclude"


def load_batch_config(config_csv: Path) -> pd.DataFrame:
    """Load and validate batch configuration CSV."""
    if not config_csv.exists():
        raise FileNotFoundError(f"Batch config file not found: {config_csv}")

    config_df = pd.read_csv(config_csv)
    missing = REQUIRED_CONFIG_COLUMNS - set(config_df.columns)
    if missing:
        raise ValueError(f"Batch config is missing required columns: {sorted(missing)}")

    return config_df


def find_pairs_for_batch(processed_dir: Path, batch_name: str) -> List[Tuple[Path, Path, str]]:
    """Find cropped image and bright-mask pairs for one batch."""
    cropped_dir = processed_dir / "cropped_images"
    mask_dir = processed_dir / "masks_bright"

    if not cropped_dir.exists():
        raise FileNotFoundError(f"Missing cropped_images folder for {batch_name}: {cropped_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing masks_bright folder for {batch_name}: {mask_dir}")

    cropped_files = sorted(cropped_dir.glob("*_cropped.png"))
    if not cropped_files:
        raise FileNotFoundError(f"No cropped images found for {batch_name} in: {cropped_dir}")

    pairs: List[Tuple[Path, Path, str]] = []
    missing_masks: List[str] = []

    for image_path in cropped_files:
        sample_id = image_path.name.replace("_cropped.png", "")
        mask_path = mask_dir / f"{sample_id}_bright_mask.png"

        if mask_path.exists():
            pairs.append((image_path, mask_path, sample_id))
        else:
            missing_masks.append(mask_path.name)

    if missing_masks:
        print(f"WARNING for {batch_name}: missing {len(missing_masks)} mask(s).")
        for name in missing_masks[:10]:
            print(f"  - {name}")
        if len(missing_masks) > 10:
            print(f"  ... and {len(missing_masks) - 10} more")

    return pairs


def build_index(args: argparse.Namespace) -> pd.DataFrame:
    config_df = load_batch_config(Path(args.batch_config_csv))
    rows: List[Dict[str, object]] = []

    for _, cfg in config_df.iterrows():
        batch_name = str(cfg["batch_name"])
        processed_dir = Path(str(cfg["processed_dir"]))

        pairs = find_pairs_for_batch(processed_dir, batch_name=batch_name)
        print(f"{batch_name}: found {len(pairs)} image/mask pairs")

        for image_path, mask_path, sample_id in pairs:
            image_index = extract_image_index(sample_id)

            if image_index is None:
                print(f"WARNING: Could not extract index from {sample_id}; assigning split='exclude'.")
                split = "exclude"
            else:
                split = assign_split_from_index(
                    image_index=image_index,
                    train_start=args.train_start,
                    train_end=args.train_end,
                    val_start=args.val_start,
                    val_end=args.val_end,
                    test_start=args.test_start,
                    test_end=args.test_end,
                )

            if split == "exclude" and not args.keep_excluded:
                continue

            image_w, image_h = read_image_size(image_path)
            mask_w, mask_h = read_image_size(mask_path)

            rows.append(
                {
                    "sample_id": sample_id,
                    "image_index": image_index,
                    "batch_name": batch_name,
                    "material": cfg["material"],
                    "temperature_C": float(cfg["temperature_C"]),
                    "aging_time_label": cfg["aging_time_label"],
                    "aging_time_h": float(cfg["aging_time_h"]),
                    "image_path": str(image_path).replace("\\", "/"),
                    "mask_path": str(mask_path).replace("\\", "/"),
                    "split": split,
                    "image_width_px": image_w,
                    "image_height_px": image_h,
                    "mask_width_px": mask_w,
                    "mask_height_px": mask_h,
                    "image_mask_size_match": (image_w == mask_w and image_h == mask_h),
                    "mask_is_binary": check_mask_binary(mask_path),
                    "scale_um_per_pixel": float(cfg["scale_um_per_pixel"]),
                    "bottom_crop": int(cfg["bottom_crop"]),
                    "threshold_method": "manual",
                    "bright_threshold": float(cfg["bright_threshold"]),
                    "threshold_operator": cfg["threshold_operator"],
                    "min_area_um2": float(cfg["min_area_um2"]),
                    "gaussian_sigma": float(cfg["gaussian_sigma"]),
                    "closing_radius_px": int(cfg["closing_radius_px"]),
                    "min_hole_area_um2": float(cfg["min_hole_area_um2"]),
                    "processed_dir": str(processed_dir).replace("\\", "/"),
                    "raw_dir": str(cfg["raw_dir"]).replace("\\", "/"),
                }
            )

    if not rows:
        raise RuntimeError("No rows were created. Check processed directories and filename patterns.")

    df = pd.DataFrame(rows)
    df = df.sort_values(["aging_time_h", "image_index", "sample_id"]).reset_index(drop=True)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create combined multi-batch dataset index with fixed image-level train/val/test splits."
    )

    parser.add_argument("--batch_config_csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, required=True)

    parser.add_argument("--train_start", type=int, default=5)
    parser.add_argument("--train_end", type=int, default=22)
    parser.add_argument("--val_start", type=int, default=23)
    parser.add_argument("--val_end", type=int, default=25)
    parser.add_argument("--test_start", type=int, default=26)
    parser.add_argument("--test_end", type=int, default=30)

    parser.add_argument(
        "--keep_excluded",
        action="store_true",
        help="Keep images outside split ranges with split='exclude'. Default is to drop them.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = build_index(args)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print("\nCombined multi-batch dataset index created.")
    print(f"Output CSV: {output_csv}")
    print(f"Total images: {len(df)}")

    print("\nSplit counts:")
    print(df["split"].value_counts().to_string())

    print("\nSplit counts by batch:")
    print(pd.crosstab(df["batch_name"], df["split"]).to_string())

    if not df["image_mask_size_match"].all():
        print("\nWARNING: Some image/mask pairs do not have matching dimensions.")

    if not df["mask_is_binary"].all():
        print("\nWARNING: Some masks are not binary. Check mask files.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 1 for the bright_particle_ml package:
Preprocess SEM/BSE micrographs, crop SEM footer/scale-bar region, generate bright-particle masks,
and extract quantitative particle metrics.

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from skimage import filters, measure, morphology, segmentation, util
from skimage.color import gray2rgb
from skimage.io import imsave


SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def read_grayscale_image(path: Path) -> np.ndarray:
    """Read image and return uint8 grayscale array."""
    image = Image.open(path)

    # Some SEM TIFFs are already grayscale. If RGB, convert to L.
    if image.mode != "L":
        image = image.convert("L")

    arr = np.asarray(image)

    # Normalize non-uint8 images to uint8.
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = 255 * (arr - arr.min()) / max(arr.max() - arr.min(), 1e-8)
        arr = arr.astype(np.uint8)

    return arr


def crop_image(
    image: np.ndarray,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
) -> np.ndarray:
    """Crop image by pixel margins."""
    h, w = image.shape[:2]
    y1 = max(top, 0)
    y2 = h - max(bottom, 0)
    x1 = max(left, 0)
    x2 = w - max(right, 0)

    if y2 <= y1 or x2 <= x1:
        raise ValueError(
            f"Invalid crop values for image size {w}x{h}: "
            f"top={top}, bottom={bottom}, left={left}, right={right}"
        )

    return image[y1:y2, x1:x2]


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """Enhance local contrast using CLAHE."""
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    return clahe.apply(image)

# def make_bright_mask(
#     image: np.ndarray,
#     threshold_method: str = "otsu",
#     bright_threshold: Optional[int] = None,
#     percentile: float = 97.5,
#     gaussian_sigma: float = 0.6,
# ) -> Tuple[np.ndarray, float]:

def make_bright_mask(
    image: np.ndarray,
    threshold_method: str = "otsu",
    bright_threshold: Optional[int] = None,
    percentile: float = 97.5,
    gaussian_sigma: float = 0.6,
    threshold_operator: str = "gt",
) -> Tuple[np.ndarray, float]:
    """
    Create binary bright-particle mask.

    Returns
    -------
    mask : bool array
        True = bright particle.
    threshold_value : float
        Threshold used on the enhanced image.
    """
    if gaussian_sigma and gaussian_sigma > 0:
        smoothed = filters.gaussian(image, sigma=gaussian_sigma, preserve_range=True).astype(np.uint8)
    else:
        smoothed = image.copy()

    method = threshold_method.lower().strip()

    if method == "otsu":
        threshold_value = float(filters.threshold_otsu(smoothed))
    elif method == "yen":
        threshold_value = float(filters.threshold_yen(smoothed))
    elif method == "li":
        threshold_value = float(filters.threshold_li(smoothed))
    elif method == "percentile":
        threshold_value = float(np.percentile(smoothed, percentile))
    elif method == "manual":
        if bright_threshold is None:
            raise ValueError("--bright_threshold must be provided when --threshold_method manual is used.")
        threshold_value = float(bright_threshold)
    else:
        raise ValueError(
            "threshold_method must be one of: otsu, yen, li, percentile, manual. "
            f"Received: {threshold_method}"
        )

    # mask = smoothed >= threshold_value
    # return mask.astype(bool), threshold_value
    if threshold_operator == "gt":
        mask = smoothed > threshold_value
    elif threshold_operator == "ge":
        mask = smoothed >= threshold_value
    else:
        raise ValueError("threshold_operator must be either 'gt' for > or 'ge' for >=")

    return mask.astype(bool), threshold_value

def clean_mask(
    mask: np.ndarray,
    scale_um_per_pixel: float,
    min_area_um2: float = 0.10,
    min_hole_area_um2: float = 0.02,
    closing_radius_px: int = 1,
    clear_border_particles: bool = False,
) -> np.ndarray:
    """Clean binary mask using morphology and physical area filtering."""
    px_area_um2 = scale_um_per_pixel ** 2
    min_area_px = max(int(round(min_area_um2 / px_area_um2)), 1)
    min_hole_area_px = max(int(round(min_hole_area_um2 / px_area_um2)), 1)

    cleaned = mask.astype(bool)

    if closing_radius_px and closing_radius_px > 0:
        cleaned = morphology.binary_closing(cleaned, morphology.disk(closing_radius_px))

    cleaned = morphology.remove_small_objects(cleaned, min_size=min_area_px)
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
    """Extract particle-level and image-level quantitative metrics."""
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

    if particles.empty:
        total_area_px = int(mask.size)
        total_area_um2 = total_area_px * scale_um_per_pixel**2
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

    # Rename centroid columns for clarity.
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

    # Avoid division by zero.
    particles["aspect_ratio"] = particles["major_axis_length"] / particles["minor_axis_length"].replace(0, np.nan)
    particles["circularity"] = (
        4 * np.pi * particles["area_px"] / (particles["perimeter"].replace(0, np.nan) ** 2)
    )

    total_area_px = int(mask.size)
    total_area_um2 = total_area_px * s**2
    bright_area_px = int(mask.sum())
    bright_area_um2 = bright_area_px * s**2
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


def save_mask(mask: np.ndarray, path: Path) -> None:
    """Save binary mask as uint8 PNG: white=255, black=0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    imsave(path, util.img_as_ubyte(mask), check_contrast=False)


def make_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Make simple RGB boundary overlay for visual checking."""
    rgb = gray2rgb(image)
    boundaries = segmentation.find_boundaries(mask, mode="outer")

    # Red boundary overlay.
    rgb[boundaries, 0] = 255
    rgb[boundaries, 1] = 0
    rgb[boundaries, 2] = 0
    return rgb.astype(np.uint8)


def save_diagnostic_figure(
    original: np.ndarray,
    cropped: np.ndarray,
    enhanced: np.ndarray,
    raw_mask: np.ndarray,
    clean_mask_arr: np.ndarray,
    overlay: np.ndarray,
    out_path: Path,
    threshold_value: float,
) -> None:
    """Save a 5-panel diagnostic PNG for checking preprocessing quality."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    panels = [
        (original, "Original", "gray"),
        (cropped, "Cropped", "gray"),
        (enhanced, "CLAHE", "gray"),
        (raw_mask, f"Raw mask\nT={threshold_value:.1f}", "gray"),
        (overlay, "Clean mask overlay", None),
    ]

    for ax, (arr, title, cmap) in zip(axes, panels):
        ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# def find_images(input_dir: Path) -> List[Path]:
#     """Find supported image files in input directory."""
#     files = []
#     for p in sorted(input_dir.iterdir()):
#         if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
#             files.append(p)
#     return files

def find_images(
    input_dir: Path,
    start_index: Optional[int] = None,
    end_index: Optional[int] = None,
) -> List[Path]:
    """Find supported image files, with optional index filtering.

    Designed for filenames such as:
        2205_1hr_850C__5.tiff
        2205_1hr_850C__30.tiff
    """
    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if start_index is None and end_index is None:
        return files

    selected = []

    for p in files:
        stem = p.stem

        try:
            index = int(stem.split("__")[-1])
        except ValueError:
            print(f"Skipping {p.name}: could not read image index from filename.")
            continue

        if start_index is not None and index < start_index:
            continue

        if end_index is not None and index > end_index:
            continue

        selected.append(p)

    return selected

def process_one_image(path: Path, args: argparse.Namespace) -> Dict[str, float]:
    """Process one image and save outputs."""
    output_dir = Path(args.output_dir)

    cropped_dir = output_dir / "cropped_images"
    enhanced_dir = output_dir / "enhanced_images"
    mask_dir = output_dir / "masks_bright"
    overlay_dir = output_dir / "overlays"
    table_dir = output_dir / "particle_tables"
    diagnostic_dir = output_dir / "diagnostics"

    stem = path.stem

    original = read_grayscale_image(path)
    cropped = crop_image(
        original,
        top=args.top_crop,
        bottom=args.bottom_crop,
        left=args.left_crop,
        right=args.right_crop,
    )

    enhanced = apply_clahe(
        cropped,
        clip_limit=args.clahe_clip_limit,
        tile_grid_size=args.clahe_tile_grid_size,
    )

    # raw_mask, threshold_value = make_bright_mask(
    #     enhanced,
    #     threshold_method=args.threshold_method,
    #     bright_threshold=args.bright_threshold,
    #     percentile=args.percentile,
    #     gaussian_sigma=args.gaussian_sigma,
    # )
    raw_mask, threshold_value = make_bright_mask(
    enhanced,
    threshold_method=args.threshold_method,
    bright_threshold=args.bright_threshold,
    percentile=args.percentile,
    gaussian_sigma=args.gaussian_sigma,
    threshold_operator=args.threshold_operator,
    )

    cleaned = clean_mask(
        raw_mask,
        scale_um_per_pixel=args.scale_um_per_pixel,
        min_area_um2=args.min_area_um2,
        min_hole_area_um2=args.min_hole_area_um2,
        closing_radius_px=args.closing_radius_px,
        clear_border_particles=args.clear_border_particles,
    )

    particles, summary = quantify_particles(
        mask=cleaned,
        image=cropped,
        scale_um_per_pixel=args.scale_um_per_pixel,
        image_name=path.name,
    )

    summary["source_path"] = str(path)
    summary["crop_top_px"] = int(args.top_crop)
    summary["crop_bottom_px"] = int(args.bottom_crop)
    summary["crop_left_px"] = int(args.left_crop)
    summary["crop_right_px"] = int(args.right_crop)
    summary["threshold_method"] = args.threshold_method
    summary["threshold_value"] = float(threshold_value)
    summary["min_area_um2"] = float(args.min_area_um2)

    # Save outputs.
    cropped_dir.mkdir(parents=True, exist_ok=True)
    enhanced_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    imsave(cropped_dir / f"{stem}_cropped.png", cropped, check_contrast=False)
    imsave(enhanced_dir / f"{stem}_clahe.png", enhanced, check_contrast=False)
    save_mask(cleaned, mask_dir / f"{stem}_bright_mask.png")

    overlay = make_overlay(cropped, cleaned)
    imsave(overlay_dir / f"{stem}_overlay.png", overlay, check_contrast=False)

    particles.to_csv(table_dir / f"{stem}_particles.csv", index=False)

    if args.save_diagnostics:
        save_diagnostic_figure(
            original=original,
            cropped=cropped,
            enhanced=enhanced,
            raw_mask=raw_mask,
            clean_mask_arr=cleaned,
            overlay=overlay,
            out_path=diagnostic_dir / f"{stem}_diagnostic.png",
            threshold_value=threshold_value,
        )

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop SEM micrographs, generate bright-particle masks, and quantify particles."
    )

    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing original SEM images.")
    parser.add_argument("--output_dir", type=str, required=True, help="Folder where outputs will be saved.")

    parser.add_argument(
        "--scale_um_per_pixel",
        type=float,
        required=True,
        help="Pixel size in micrometres per pixel. Example: 0.1083 for a 30 um scale bar over about 277 px.",
    )

    # Cropping. For the attached 960x637 SEM image, bottom_crop around 75 px removes the footer.
    parser.add_argument("--top_crop", type=int, default=0)
    parser.add_argument("--bottom_crop", type=int, default=75)
    parser.add_argument("--left_crop", type=int, default=0)
    parser.add_argument("--right_crop", type=int, default=0)

    # Preprocessing.
    parser.add_argument("--clahe_clip_limit", type=float, default=2.0)
    parser.add_argument("--clahe_tile_grid_size", type=int, default=8)
    parser.add_argument("--gaussian_sigma", type=float, default=0.6)

    # Thresholding.
    parser.add_argument(
        "--threshold_method",
        type=str,
        default="otsu",
        choices=["otsu", "yen", "li", "percentile", "manual"],
    )
    parser.add_argument("--bright_threshold", type=int, default=None)
    parser.add_argument("--percentile", type=float, default=97.5)

    #to make it greater or greater and equal threshold 
    parser.add_argument(
    "--threshold_operator",
    type=str,
    default="gt",
    choices=["gt", "ge"],
    help="Use 'gt' for image > threshold or 'ge' for image >= threshold. Default is 'gt'.",
    )

    parser.add_argument(
    "--start_index",
    type=int,
    default=None,
    help="Optional first image index to process, e.g. 5 for __5.tiff",
    )

    parser.add_argument(
        "--end_index",
        type=int,
        default=None,
        help="Optional last image index to process, e.g. 30 for __30.tiff",
    )

    # Mask cleanup.
    parser.add_argument("--min_area_um2", type=float, default=0.10)
    parser.add_argument("--min_hole_area_um2", type=float, default=0.02)
    parser.add_argument("--closing_radius_px", type=int, default=1)
    parser.add_argument("--clear_border_particles", action="store_true")

    parser.add_argument("--save_diagnostics", action="store_true")

    return parser.parse_args()



def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    #image_files = find_images(input_dir)
    image_files = find_images(
    input_dir,
    start_index=args.start_index,
    end_index=args.end_index,
    )
    if not image_files:
        raise FileNotFoundError(f"No supported image files found in {input_dir}")

    summaries: List[Dict[str, float]] = []

    print(f"Found {len(image_files)} image(s).")
    for i, path in enumerate(image_files, start=1):
        print(f"[{i}/{len(image_files)}] Processing {path.name}")
        try:
            summary = process_one_image(path, args)
            summaries.append(summary)
        except Exception as exc:
            print(f"ERROR processing {path.name}: {exc}")

    summary_df = pd.DataFrame(summaries)
    summary_path = output_dir / "summary_tables" / "image_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)

    print("Done.")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()

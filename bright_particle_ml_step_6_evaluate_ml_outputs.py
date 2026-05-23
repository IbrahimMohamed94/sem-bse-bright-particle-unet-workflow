#!/usr/bin/env python3
"""
Step 6 for the bright_particle_ml package:
Evaluate full-image ML predictions against manual/reference masks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def safe_mean(series: pd.Series) -> float:
    return float(pd.to_numeric(series, errors="coerce").mean())


def safe_median(series: pd.Series) -> float:
    return float(pd.to_numeric(series, errors="coerce").median())


def safe_mae(a: pd.Series, b: pd.Series) -> float:
    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce")
    return float((a_num - b_num).abs().mean())


def safe_rmse(a: pd.Series, b: pd.Series) -> float:
    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce")
    return float(np.sqrt(((a_num - b_num) ** 2).mean()))


def safe_r2(a: pd.Series, b: pd.Series) -> float:
    """R2 treating manual values as reference and ML values as prediction."""
    y_true = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) < 2:
        return np.nan
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1 - ss_res / ss_tot)


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metrics: Dict[str, float] = {}

    if "pixel_dice_vs_manual" in df.columns:
        metrics["mean_pixel_dice_vs_manual"] = safe_mean(df["pixel_dice_vs_manual"])
        metrics["median_pixel_dice_vs_manual"] = safe_median(df["pixel_dice_vs_manual"])

    if "pixel_iou_vs_manual" in df.columns:
        metrics["mean_pixel_iou_vs_manual"] = safe_mean(df["pixel_iou_vs_manual"])
        metrics["median_pixel_iou_vs_manual"] = safe_median(df["pixel_iou_vs_manual"])

    if "pixel_precision_vs_manual" in df.columns:
        metrics["mean_pixel_precision_vs_manual"] = safe_mean(df["pixel_precision_vs_manual"])

    if "pixel_recall_vs_manual" in df.columns:
        metrics["mean_pixel_recall_vs_manual"] = safe_mean(df["pixel_recall_vs_manual"])

    if {"manual_area_fraction_percent", "ml_area_fraction_percent"}.issubset(df.columns):
        metrics["area_fraction_MAE_percentage_points"] = safe_mae(
            df["manual_area_fraction_percent"], df["ml_area_fraction_percent"]
        )
        metrics["area_fraction_RMSE_percentage_points"] = safe_rmse(
            df["manual_area_fraction_percent"], df["ml_area_fraction_percent"]
        )
        metrics["area_fraction_bias_ml_minus_manual"] = safe_mean(
            df["ml_area_fraction_percent"] - df["manual_area_fraction_percent"]
        )
        metrics["area_fraction_R2"] = safe_r2(
            df["manual_area_fraction_percent"], df["ml_area_fraction_percent"]
        )

    if {"manual_particle_count", "ml_particle_count"}.issubset(df.columns):
        metrics["particle_count_MAE"] = safe_mae(df["manual_particle_count"], df["ml_particle_count"])
        metrics["particle_count_RMSE"] = safe_rmse(df["manual_particle_count"], df["ml_particle_count"])
        metrics["particle_count_bias_ml_minus_manual"] = safe_mean(
            df["ml_particle_count"] - df["manual_particle_count"]
        )
        metrics["particle_count_R2"] = safe_r2(df["manual_particle_count"], df["ml_particle_count"])

    if {"manual_mean_particle_area_um2", "ml_mean_particle_area_um2"}.issubset(df.columns):
        metrics["mean_particle_area_MAE_um2"] = safe_mae(
            df["manual_mean_particle_area_um2"], df["ml_mean_particle_area_um2"]
        )
        metrics["mean_particle_area_bias_ml_minus_manual_um2"] = safe_mean(
            df["ml_mean_particle_area_um2"] - df["manual_mean_particle_area_um2"]
        )
        metrics["mean_particle_area_R2"] = safe_r2(
            df["manual_mean_particle_area_um2"], df["ml_mean_particle_area_um2"]
        )

    return pd.DataFrame([metrics])


def scatter_manual_vs_ml(
    df: pd.DataFrame,
    manual_col: str,
    ml_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    x = pd.to_numeric(df[manual_col], errors="coerce")
    y = pd.to_numeric(df[ml_col], errors="coerce")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(x, y)

    finite = np.isfinite(x) & np.isfinite(y)
    if finite.any():
        min_val = float(min(x[finite].min(), y[finite].min()))
        max_val = float(max(x[finite].max(), y[finite].max()))
        ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=1)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def error_by_image(
    df: pd.DataFrame,
    error_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    plot_df = df.copy()
    plot_df[error_col] = pd.to_numeric(plot_df[error_col], errors="coerce")
    plot_df = plot_df.sort_values("sample_id")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(plot_df["sample_id"].astype(str), plot_df[error_col])
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Image")
    ax.tick_params(axis="x", rotation=90)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ML predicted masks against manual masks.")
    parser.add_argument("--manual_vs_ml_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_csv = Path(args.manual_vs_ml_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    metrics_df = compute_metrics(df)
    metrics_path = output_dir / "ml_evaluation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    if {"manual_area_fraction_percent", "ml_area_fraction_percent"}.issubset(df.columns):
        scatter_manual_vs_ml(
            df,
            "manual_area_fraction_percent",
            "ml_area_fraction_percent",
            "Manual bright area fraction (%)",
            "ML bright area fraction (%)",
            "Manual vs ML bright area fraction",
            output_dir / "manual_vs_ml_area_fraction.png",
        )
        if "area_fraction_difference_ml_minus_manual" in df.columns:
            error_by_image(
                df,
                "area_fraction_difference_ml_minus_manual",
                "Area fraction error by image",
                "ML - manual area fraction (percentage points)",
                output_dir / "area_fraction_error_by_image.png",
            )

    if {"manual_particle_count", "ml_particle_count"}.issubset(df.columns):
        scatter_manual_vs_ml(
            df,
            "manual_particle_count",
            "ml_particle_count",
            "Manual particle count",
            "ML particle count",
            "Manual vs ML particle count",
            output_dir / "manual_vs_ml_particle_count.png",
        )
        if "particle_count_difference_ml_minus_manual" in df.columns:
            error_by_image(
                df,
                "particle_count_difference_ml_minus_manual",
                "Particle count error by image",
                "ML - manual particle count",
                output_dir / "particle_count_error_by_image.png",
            )

    if {"manual_mean_particle_area_um2", "ml_mean_particle_area_um2"}.issubset(df.columns):
        scatter_manual_vs_ml(
            df,
            "manual_mean_particle_area_um2",
            "ml_mean_particle_area_um2",
            "Manual mean particle area (µm²)",
            "ML mean particle area (µm²)",
            "Manual vs ML mean particle area",
            output_dir / "manual_vs_ml_mean_particle_area.png",
        )

    print("Evaluation complete.")
    print(f"Metrics saved to: {metrics_path}")
    print("Main metrics:")
    print(metrics_df.T.to_string(header=False))


if __name__ == "__main__":
    main()

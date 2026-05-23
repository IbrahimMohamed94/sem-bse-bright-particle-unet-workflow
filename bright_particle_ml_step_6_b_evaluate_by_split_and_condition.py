#!/usr/bin/env python3
"""
Step 6B for the bright_particle_ml package:
Evaluate ML segmentation results by dataset split and aging condition.

This script is especially important for the final multi-condition model because it separates:
    - train performance
    - validation performance
    - completely unseen test performance

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "pixel_dice_vs_manual",
    "pixel_iou_vs_manual",
    "pixel_precision_vs_manual",
    "pixel_recall_vs_manual",
    "manual_area_fraction_percent",
    "ml_area_fraction_percent",
    "area_fraction_difference_ml_minus_manual",
    "manual_particle_count",
    "ml_particle_count",
    "particle_count_difference_ml_minus_manual",
    "manual_mean_particle_area_um2",
    "ml_mean_particle_area_um2",
    "mean_particle_area_difference_ml_minus_manual",
]


def rmse(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return np.nan
    return float(np.sqrt(np.mean(values ** 2)))


def mae(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return np.nan
    return float(np.mean(np.abs(values)))


def r2_score_manual_vs_ml(manual: pd.Series, ml: pd.Series) -> float:
    y_true = pd.to_numeric(manual, errors="coerce").to_numpy(dtype=float)
    y_pred = pd.to_numeric(ml, errors="coerce").to_numpy(dtype=float)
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


def summarise_group(group: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {
        "n_images": int(len(group)),
        "mean_dice": float(group["pixel_dice_vs_manual"].mean()),
        "mean_iou": float(group["pixel_iou_vs_manual"].mean()),
        "mean_precision": float(group["pixel_precision_vs_manual"].mean()),
        "mean_recall": float(group["pixel_recall_vs_manual"].mean()),
        "area_fraction_bias_ml_minus_manual": float(group["area_fraction_difference_ml_minus_manual"].mean()),
        "area_fraction_MAE_percentage_points": mae(group["area_fraction_difference_ml_minus_manual"]),
        "area_fraction_RMSE_percentage_points": rmse(group["area_fraction_difference_ml_minus_manual"]),
        "area_fraction_R2": r2_score_manual_vs_ml(
            group["manual_area_fraction_percent"], group["ml_area_fraction_percent"]
        ),
        "particle_count_bias_ml_minus_manual": float(group["particle_count_difference_ml_minus_manual"].mean()),
        "particle_count_MAE": mae(group["particle_count_difference_ml_minus_manual"]),
        "particle_count_RMSE": rmse(group["particle_count_difference_ml_minus_manual"]),
        "particle_count_R2": r2_score_manual_vs_ml(
            group["manual_particle_count"], group["ml_particle_count"]
        ),
        "mean_particle_area_bias_ml_minus_manual_um2": float(
            group["mean_particle_area_difference_ml_minus_manual"].mean()
        ),
        "mean_particle_area_MAE_um2": mae(group["mean_particle_area_difference_ml_minus_manual"]),
        "mean_particle_area_R2": r2_score_manual_vs_ml(
            group["manual_mean_particle_area_um2"], group["ml_mean_particle_area_um2"]
        ),
    }
    return out


def create_summary_tables(merged: pd.DataFrame, output_dir: Path) -> None:
    # Overall summary
    overall = pd.DataFrame([{"group": "overall", **summarise_group(merged)}])
    overall.to_csv(output_dir / "overall_metrics.csv", index=False)

    # By split
    rows: List[Dict[str, object]] = []
    for split, group in merged.groupby("split"):
        rows.append({"split": split, **summarise_group(group)})
    by_split = pd.DataFrame(rows).sort_values("split")
    by_split.to_csv(output_dir / "metrics_by_split.csv", index=False)

    # By batch/condition
    rows = []
    for batch, group in merged.groupby("batch_name"):
        rows.append(
            {
                "batch_name": batch,
                "aging_time_h": float(group["aging_time_h"].iloc[0]),
                "aging_time_label": group["aging_time_label"].iloc[0],
                **summarise_group(group),
            }
        )
    by_batch = pd.DataFrame(rows).sort_values("aging_time_h")
    by_batch.to_csv(output_dir / "metrics_by_condition.csv", index=False)

    # By split and condition
    rows = []
    for (split, batch), group in merged.groupby(["split", "batch_name"]):
        rows.append(
            {
                "split": split,
                "batch_name": batch,
                "aging_time_h": float(group["aging_time_h"].iloc[0]),
                "aging_time_label": group["aging_time_label"].iloc[0],
                **summarise_group(group),
            }
        )
    by_split_condition = pd.DataFrame(rows).sort_values(["split", "aging_time_h"])
    by_split_condition.to_csv(output_dir / "metrics_by_split_and_condition.csv", index=False)


def plot_metric_by_condition(df: pd.DataFrame, split: str, metric: str, ylabel: str, title: str, output_path: Path) -> None:
    sub = df[df["split"] == split].copy()
    if sub.empty:
        return
    sub = sub.sort_values("aging_time_h")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sub["aging_time_label"], sub[metric], marker="o")
    ax.set_xlabel("Aging condition")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_plots(output_dir: Path) -> None:
    by_split_condition_path = output_dir / "metrics_by_split_and_condition.csv"
    if not by_split_condition_path.exists():
        return

    df = pd.read_csv(by_split_condition_path)

    for split in ["train", "val", "test"]:
        plot_metric_by_condition(
            df,
            split=split,
            metric="mean_dice",
            ylabel="Mean Dice",
            title=f"Mean Dice by condition ({split})",
            output_path=output_dir / f"mean_dice_by_condition_{split}.png",
        )
        plot_metric_by_condition(
            df,
            split=split,
            metric="area_fraction_MAE_percentage_points",
            ylabel="Area fraction MAE (percentage points)",
            title=f"Area fraction MAE by condition ({split})",
            output_path=output_dir / f"area_fraction_mae_by_condition_{split}.png",
        )
        plot_metric_by_condition(
            df,
            split=split,
            metric="particle_count_MAE",
            ylabel="Particle count MAE",
            title=f"Particle count MAE by condition ({split})",
            output_path=output_dir / f"particle_count_mae_by_condition_{split}.png",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ML results by split and aging condition.")
    parser.add_argument("--dataset_index_csv", type=str, required=True)
    parser.add_argument("--manual_vs_ml_csv", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_df = pd.read_csv(args.dataset_index_csv)
    results_df = pd.read_csv(args.manual_vs_ml_csv)

    required_index_cols = {"sample_id", "split", "batch_name", "aging_time_h", "aging_time_label"}
    required_results_cols = {"sample_id", "pixel_dice_vs_manual", "manual_area_fraction_percent", "ml_area_fraction_percent"}

    missing_index = required_index_cols - set(index_df.columns)
    missing_results = required_results_cols - set(results_df.columns)

    if missing_index:
        raise ValueError(f"Dataset index is missing columns: {sorted(missing_index)}")
    if missing_results:
        raise ValueError(f"Manual-vs-ML results CSV is missing columns: {sorted(missing_results)}")

    meta_cols = [
        "sample_id",
        "split",
        "batch_name",
        "aging_time_h",
        "aging_time_label",
        "image_index",
        "material",
        "temperature_C",
    ]
    meta_cols = [c for c in meta_cols if c in index_df.columns]

    merged = results_df.merge(index_df[meta_cols], on="sample_id", how="left")

    if merged["split"].isna().any():
        missing = merged.loc[merged["split"].isna(), "sample_id"].tolist()
        raise ValueError(
            "Some prediction results could not be matched to the dataset index. "
            f"Examples: {missing[:10]}"
        )

    merged_path = output_dir / "manual_vs_ml_with_metadata.csv"
    merged.to_csv(merged_path, index=False)

    create_summary_tables(merged, output_dir)
    make_plots(output_dir)

    print("Grouped evaluation complete.")
    print(f"Merged results saved to: {merged_path}")
    print(f"Overall metrics: {output_dir / 'overall_metrics.csv'}")
    print(f"By split: {output_dir / 'metrics_by_split.csv'}")
    print(f"By condition: {output_dir / 'metrics_by_condition.csv'}")
    print(f"By split and condition: {output_dir / 'metrics_by_split_and_condition.csv'}")

    test_summary_path = output_dir / "metrics_by_split_and_condition.csv"
    if test_summary_path.exists():
        df = pd.read_csv(test_summary_path)
        test_df = df[df["split"] == "test"]
        if not test_df.empty:
            print("\nUnseen test performance by condition:")
            cols = [
                "batch_name",
                "n_images",
                "mean_dice",
                "mean_iou",
                "area_fraction_MAE_percentage_points",
                "area_fraction_bias_ml_minus_manual",
                "particle_count_MAE",
                "particle_count_bias_ml_minus_manual",
            ]
            print(test_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()

"""Descriptive statistics and publication-style plots for nuclear measurements.

Everything here summarizes detected objects in analyzed images. These plots
describe the segmentation output and do not by themselves support biological
or causal conclusions. Images are not necessarily independent replicates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED = {"image_name", "nucleus_id", "area_px", "mean_intensity",
            "eccentricity", "circularity"}
PLOT_COLUMNS = {
    "area_px": ("Nuclear area distribution", "Nuclear area (pixels²)"),
    "mean_intensity": ("Mean nuclear fluorescence distribution", "Mean fluorescence intensity (raw image units)"),
    "eccentricity": ("Nuclear eccentricity distribution", "Eccentricity (unitless)"),
    "circularity": ("Nuclear circularity distribution", "Circularity (unitless)"),
}


def load_feature_tables(paths: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Load and concatenate feature CSV(s), validating the expected schema."""
    if isinstance(paths, (str, Path)):
        path = Path(paths)
        files = sorted(path.glob("*_nuclear_features.csv")) if path.is_dir() else [path]
    else:
        files = [Path(p) for p in paths]
    if not files:
        raise FileNotFoundError("No nuclear feature CSV files found")
    frames = []
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)
        frame = pd.read_csv(file)
        missing = REQUIRED - set(frame.columns)
        if missing:
            raise ValueError(f"{file} lacks required columns: {sorted(missing)}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-image nucleus counts and per-image/overall descriptive statistics."""
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Feature table lacks columns: {sorted(missing)}")
    counts = (data.groupby("image_name", dropna=False)["nucleus_id"]
              .nunique().rename("detected_nuclei").reset_index())
    metrics = [c for c in ["area_px", "perimeter_px", "mean_intensity", "max_intensity",
                           "min_intensity", "major_axis_length_px", "minor_axis_length_px",
                           "eccentricity", "solidity", "circularity"] if c in data.columns]
    rows = []
    groups = [(str(name), group) for name, group in data.groupby("image_name", dropna=False)]
    groups.append(("ALL_IMAGES_POOLED_OBJECTS", data))
    for name, frame in groups:
        for metric in metrics:
            values = pd.to_numeric(frame[metric], errors="coerce").dropna()
            rows.append({"image_name": name, "metric": metric, "n_nuclei": len(values),
                         "mean": values.mean(), "std": values.std(), "median": values.median(),
                         "q1": values.quantile(.25), "q3": values.quantile(.75),
                         "min": values.min(), "max": values.max()})
    return counts, pd.DataFrame(rows)


def _save(fig, path: Path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_plots(data: pd.DataFrame, figure_dir: str | Path) -> list[Path]:
    """Create count, feature-distribution, relationship, and image-comparison plots.

    Histograms describe the observed distribution among detected nuclei. The
    area/intensity scatter shows association in this dataset, not causation or
    calibrated biological expression. Between-image plots are descriptive and
    should not be treated as replicate-level inference without study design.
    """
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Feature table lacks required columns: {sorted(missing)}")
    out = Path(figure_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "figure.dpi": 120, "savefig.dpi": 300,
                         "axes.spines.top": False, "axes.spines.right": False})
    outputs = []

    counts = data.groupby("image_name")["nucleus_id"].nunique().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(max(6, .55 * len(counts)), 4))
    counts.plot.bar(ax=ax, color="#4477AA")
    ax.set(title="Detected nuclei per image", xlabel="Image", ylabel="Detected nuclei (count)")
    ax.set_xticklabels([str(name)[:12] for name in counts.index], ha="right")
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout(); path = out / "nuclei_count_per_image.png"; _save(fig, path); outputs.append(path)

    for column, (title, xlabel) in PLOT_COLUMNS.items():
        if column not in data:
            continue
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(values, bins="auto", color="#228833", edgecolor="white", alpha=.9)
        ax.set(title=title, xlabel=xlabel, ylabel="Detected nuclei (count)")
        fig.tight_layout(); path = out / f"distribution_{column}.png"; _save(fig, path); outputs.append(path)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    groups = list(data.groupby("image_name", sort=True))
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(groups))))
    for color, (name, frame) in zip(colors, groups):
        ax.scatter(frame["area_px"], frame["mean_intensity"], s=18, alpha=.65,
                   color=color, label=str(name)[:18], edgecolors="none")
    if len(groups) <= 10:
        ax.legend(title="Image", fontsize=7, frameon=False)
    ax.set(title="Nuclear area versus mean fluorescence", xlabel="Nuclear area (pixels²)",
           ylabel="Mean fluorescence intensity (raw image units)")
    fig.tight_layout(); path = out / "area_vs_mean_intensity.png"; _save(fig, path); outputs.append(path)

    # Per-image distributions show observed image-to-image variation without tests.
    for column, (title, ylabel) in [("area_px", ("Nuclear area by image", "Nuclear area (pixels²)")),
                                    ("mean_intensity", ("Mean fluorescence by image", "Mean intensity (raw image units)"))]:
        names = list(data["image_name"].dropna().unique())
        if len(names) > 1:
            vals = [pd.to_numeric(data.loc[data.image_name == n, column], errors="coerce").dropna() for n in names]
            fig, ax = plt.subplots(figsize=(max(6, .65 * len(names)), 4))
            ax.boxplot(vals, tick_labels=[str(n)[:14] for n in names], showfliers=False)
            ax.set(title=title, xlabel="Image", ylabel=ylabel)
            ax.tick_params(axis="x", labelrotation=45)
            fig.tight_layout(); path = out / f"comparison_{column}_by_image.png"; _save(fig, path); outputs.append(path)
    return outputs


def analyze_feature_csvs(input_paths: str | Path | Iterable[str | Path],
                         output_root: str | Path = "outputs") -> dict[str, object]:
    """Run descriptive analysis; write figures and summary CSVs under output_root."""
    data = load_feature_tables(input_paths)
    root = Path(output_root)
    figure_paths = make_plots(data, root / "figures")
    count_table, summary = summarize_features(data)
    tables = root / "tables"; tables.mkdir(parents=True, exist_ok=True)
    count_path = tables / "nuclei_counts_by_image.csv"
    summary_path = tables / "nuclear_feature_summary.csv"
    count_table.to_csv(count_path, index=False)
    summary.to_csv(summary_path, index=False)
    return {"data": data, "counts": count_table, "summary": summary,
            "figures": figure_paths, "count_csv": count_path, "summary_csv": summary_path}


GRAPH_GUIDE = {
    "nuclei_count_per_image": "Shows how many segmented instances were detected in each field; it is not a population estimate without sampling design.",
    "area distribution": "Shows observed segmented nuclear sizes in pixel²; cannot establish cell size or biological size shifts without calibration and reliable segmentation.",
    "mean fluorescence distribution": "Shows raw pixel intensity values within masks; cannot establish protein abundance/activity without controls, background correction and instrument calibration.",
    "eccentricity and circularity": "Describe 2D mask shape; cannot alone identify cell state, function or pathology.",
    "area versus intensity": "Shows an observed association between two measurements; does not establish causality or biological mechanism.",
    "per-image comparisons": "Show between-image variation; images may differ in acquisition or be non-independent, so inferential biological comparisons need a designed study.",
}

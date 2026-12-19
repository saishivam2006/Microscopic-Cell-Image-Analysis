"""Per-nucleus measurements from labeled segmentation masks.

These measurements describe image geometry and pixel intensity. Fluorescence
intensity is not a measure of protein expression or biological activity without
validated staining, acquisition controls, background correction and calibration.
This module measures nuclei, not whole cells.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from skimage.measure import regionprops


COLUMNS = [
    "image_name", "nucleus_id", "area_px", "perimeter_px",
    "mean_intensity", "max_intensity", "min_intensity",
    "major_axis_length_px", "minor_axis_length_px", "eccentricity",
    "solidity", "circularity",
]


def _intensity_plane(image: np.ndarray, channel: int | None = None) -> np.ndarray:
    """Select one raw channel for intensity measurement; never enhance intensities here."""
    image = np.asarray(image)
    if image.ndim == 2:
        if channel not in (None, 0):
            raise ValueError("Grayscale image only supports channel=None or 0")
        return image
    if image.ndim != 3:
        raise ValueError(f"Expected grayscale or multichannel image, got {image.shape}")
    if image.size == 0 or image.shape[2] not in (3, 4):
        raise ValueError(f"Expected non-empty RGB/RGBA image, got {image.shape}")
    if channel is None:
        raise ValueError("Select the fluorescence channel measured in the segmentation")
    if not 0 <= channel < image.shape[2]:
        raise ValueError(f"channel must be in [0, {image.shape[2]-1}]")
    return image[..., channel]


def extract_nuclear_features(labels: np.ndarray | None, intensity_image: np.ndarray | None,
                             image_name: str, channel: int | None = None) -> pd.DataFrame:
    """Measure every nonzero labeled nucleus and return one row per instance.

    `labels` must be an integer instance-label image (0=background), not a
    binary mask. A None/empty/zero-label result returns an empty, schema-stable
    DataFrame. Failed or mismatched inputs raise descriptive errors.
    """
    if labels is None:
        return pd.DataFrame(columns=COLUMNS)
    if intensity_image is None:
        raise ValueError("An original intensity image is required to measure nuclear signal")
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.size == 0:
        raise ValueError("labels must be a non-empty 2D instance-label image")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("labels must contain integer instance IDs; use 0 for background")
    if np.any(labels < 0):
        raise ValueError("labels cannot contain negative instance IDs")
    if labels.max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError("label IDs exceed the supported int32 range")
    intensity = _intensity_plane(intensity_image, channel)
    if intensity.shape != labels.shape:
        raise ValueError(f"Spatial dimensions differ: labels {labels.shape}, intensity {intensity.shape}")
    if not np.issubdtype(intensity.dtype, np.number):
        raise TypeError("Intensity image must contain numeric values")
    if not np.all(np.isfinite(intensity)):
        raise ValueError("Intensity image contains NaN or infinity")
    if labels.max(initial=0) == 0:
        return pd.DataFrame(columns=COLUMNS)

    rows = []
    for prop in regionprops(labels.astype(np.int32, copy=False), intensity_image=intensity):
        perimeter = float(prop.perimeter)
        area = int(prop.area)
        # Compactness descriptor: 1 for a perfect circle, lower for irregular shapes.
        circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else np.nan
        rows.append({
            "image_name": str(image_name),
            "nucleus_id": int(prop.label),
            "area_px": area,
            "perimeter_px": perimeter,
            "mean_intensity": float(prop.intensity_mean),
            "max_intensity": float(prop.intensity_max),
            "min_intensity": float(prop.intensity_min),
            "major_axis_length_px": float(prop.axis_major_length),
            "minor_axis_length_px": float(prop.axis_minor_length),
            "eccentricity": float(prop.eccentricity),
            "solidity": float(prop.solidity),
            "circularity": float(circularity),
        })
    table = pd.DataFrame(rows, columns=COLUMNS)
    return table


def export_features(table: pd.DataFrame, output_path: str | Path) -> Path:
    """Write measurements as CSV, creating parent directories as needed."""
    missing = set(COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"Feature table is missing columns: {sorted(missing)}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)
    return output_path


FEATURE_INTERPRETATION = {
    "area_px": "Projected nuclear area in pixels; requires pixel calibration for physical area.",
    "perimeter_px": "Boundary length in pixels; sensitive to pixel resolution and jagged segmentation.",
    "mean_intensity": "Average measured-channel signal inside the mask; affected by stain, background, exposure, detector and preprocessing.",
    "max_intensity": "Brightest pixel in the mask; particularly sensitive to noise and hot pixels.",
    "min_intensity": "Dim pixels inside the mask; affected by background and mask boundary placement.",
    "major_axis_length_px": "Ellipse-equivalent long axis; a 2D shape descriptor, not a physical nuclear axis without calibration.",
    "minor_axis_length_px": "Ellipse-equivalent short axis; depends on segmentation completeness and orientation.",
    "eccentricity": "Ellipse eccentricity from 0 (circle-like) toward 1 (elongated); reflects the segmented outline only.",
    "solidity": "Area divided by convex-hull area; lower values indicate concavity or irregularity in the mask.",
    "circularity": "4π·area/perimeter²; near 1 for a circle, lower for elongated/irregular shapes; perimeter estimation affects it.",
}

"""Classical instance segmentation for fluorescence-stained nuclei.

Outputs are nuclear detections/regions. A nucleus is not a whole-cell boundary:
this module does not perform whole-cell segmentation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile
from skimage import exposure, filters, measure, morphology, segmentation
from skimage.feature import peak_local_max
from scipy import ndimage as ndi


Method = Literal["global", "otsu", "adaptive", "watershed"]


def _gray_float(image: np.ndarray, channel: int | None = None) -> np.ndarray:
    """Convert input to finite 2D float in [0,1], retaining spatial dimensions."""
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[2] not in (3, 4) and channel is None:
            raise ValueError("Specify channel for multichannel image")
        if channel is not None:
            if not 0 <= channel < arr.shape[2]:
                raise ValueError(f"channel must be in [0, {arr.shape[2]-1}]")
            arr = arr[..., channel]
        elif arr.shape[2] in (3, 4):
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY if arr.shape[2] == 3 else cv2.COLOR_RGBA2GRAY)
        else:
            raise ValueError("Specify channel for multichannel image")
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Expected non-empty grayscale image, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.all(np.isfinite(arr)):
        raise TypeError("Image pixels must be finite numbers")
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.float32)
    return ((arr.astype(np.float32) - lo) / (hi - lo)).astype(np.float32)


def threshold_mask(image: np.ndarray, method: Literal["global", "otsu", "adaptive"] = "otsu",
                  threshold: float = 0.25, block_size: int = 51, offset: float = 0.0,
                  channel: int | None = None) -> np.ndarray:
    """Create a binary foreground mask using a global, Otsu or local threshold.

    Global uses a user-selected fraction of the observed range. Otsu selects a
    histogram valley separating dim background from bright stained nuclei.
    Adaptive uses a local neighborhood and helps with uneven illumination.
    """
    gray = _gray_float(image, channel)
    if method == "global":
        if not 0 <= threshold <= 1:
            raise ValueError("global threshold must be in [0, 1]")
        mask = gray > threshold
    elif method == "otsu":
        t = filters.threshold_otsu(gray)
        mask = gray > t
    elif method == "adaptive":
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size must be odd and >=3")
        local_t = filters.threshold_local(gray, block_size=block_size, offset=offset)
        mask = gray > local_t
    else:
        raise ValueError("method must be 'global', 'otsu', or 'adaptive'")
    return np.asarray(mask, dtype=bool)


def clean_mask(mask: np.ndarray, min_area: int = 20, closing_radius: int = 2,
               opening_radius: int = 1, fill_holes: bool = True) -> np.ndarray:
    """Remove tiny specks and close small breaks in nuclear foreground.

    Opening suppresses isolated noise; closing bridges small gaps in stained
    nuclear regions. Hole filling repairs dark interior pixels. Aggressive
    radii can merge neighbors, so choose values relative to nucleus size.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be 2D")
    if not np.issubdtype(mask.dtype, np.bool_) and not np.issubdtype(mask.dtype, np.number):
        raise TypeError("mask must contain boolean or numeric pixels")
    if not np.all(np.isfinite(mask)):
        raise ValueError("mask must contain finite values")
    if min_area < 0 or closing_radius < 0 or opening_radius < 0:
        raise ValueError("area and radii must be non-negative")
    out = np.asarray(mask, dtype=bool)
    if opening_radius:
        out = morphology.opening(out, morphology.disk(opening_radius))
    if closing_radius:
        out = morphology.closing(out, morphology.disk(closing_radius))
    if fill_holes:
        out = ndi.binary_fill_holes(out)
    if min_area:
        components, count = ndi.label(out)
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        keep = sizes >= min_area
        keep[0] = False
        out = keep[components]
    return np.asarray(out, dtype=bool)


def distance_watershed(mask: np.ndarray, min_distance: int = 7,
                       compactness: float = 0.0) -> np.ndarray:
    """Split connected foreground into labeled instances with marker watershed.

    Peaks in the distance transform become nucleus-center markers. Watershed
    grows these markers toward the boundaries, often separating touching nuclei.
    The result depends on peak spacing and may over/under-split difficult objects.
    """
    if mask.ndim != 2 or min_distance < 1:
        raise ValueError("mask must be 2D and min_distance >= 1")
    foreground = np.asarray(mask, dtype=bool)
    distance = ndi.distance_transform_edt(foreground)
    coords = peak_local_max(distance, min_distance=min_distance, labels=foreground,
                            exclude_border=False)
    markers = np.zeros(foreground.shape, dtype=np.int32)
    for label_id, (y, x) in enumerate(coords, start=1):
        markers[y, x] = label_id
    if len(coords) == 0:
        return np.zeros(foreground.shape, dtype=np.int32)
    markers = ndi.label(markers > 0)[0]
    return segmentation.watershed(-distance, markers, mask=foreground,
                                  compactness=compactness).astype(np.int32)


def _filter_labels(labels: np.ndarray, min_area: int, max_area: int | None = None) -> np.ndarray:
    if min_area < 0 or (max_area is not None and max_area < min_area):
        raise ValueError("Invalid area limits")
    out = np.zeros(labels.shape, dtype=np.int32)
    next_id = 1
    for region in measure.regionprops(labels):
        if region.area >= min_area and (max_area is None or region.area <= max_area):
            out[labels == region.label] = next_id
            next_id += 1
    return out


def segment_nuclei(image: np.ndarray, method: Method = "watershed", *,
                   channel: int | None = None, threshold: float = 0.25,
                   block_size: int = 51, offset: float = 0.0,
                   min_area: int = 20, max_area: int | None = None,
                   closing_radius: int = 2, opening_radius: int = 1,
                   min_distance: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Segment nuclei, returning (binary foreground, unique integer labels).

    For watershed, a cleaned Otsu mask is used as foreground. Other methods
    return connected components after cleanup. Areas and distances are pixels.
    """
    if method not in {"global", "otsu", "adaptive", "watershed"}:
        raise ValueError(f"Unknown method: {method}")
    base_method = "otsu" if method == "watershed" else method
    binary = threshold_mask(image, base_method, threshold, block_size, offset, channel)
    binary = clean_mask(binary, min_area, closing_radius, opening_radius)
    labels = (distance_watershed(binary, min_distance) if method == "watershed"
              else measure.label(binary, connectivity=2))
    labels = _filter_labels(labels, min_area, max_area)
    return labels > 0, labels


def compare_methods(image: np.ndarray, channel: int | None = None, **kwargs):
    """Plot global, Otsu, adaptive and watershed labels side by side."""
    import matplotlib.pyplot as plt
    gray = _gray_float(image, channel)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    for ax, method in zip(axes, ("global", "otsu", "adaptive", "watershed")):
        _, labels = segment_nuclei(image, method=method, channel=channel, **kwargs)
        ax.imshow(gray, cmap="gray")
        ax.imshow(np.ma.masked_equal(labels, 0), cmap="nipy_spectral", alpha=0.48,
                  interpolation="nearest")
        ax.set_title(f"{method.title()} ({labels.max()} objects)")
        ax.axis("off")
    fig.tight_layout()
    return fig, axes


def boundary_overlay(image: np.ndarray, labels: np.ndarray, channel: int | None = None,
                     color: tuple[int, int, int] = (255, 40, 30)) -> np.ndarray:
    """Return RGB image with instance boundaries overlaid (nuclei only)."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        base = exposure.rescale_intensity(_gray_float(arr), out_range=(0, 255)).astype(np.uint8)
        rgb = np.repeat(base[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3]
        if rgb.dtype != np.uint8:
            rgb = exposure.rescale_intensity(rgb, out_range=(0, 255)).astype(np.uint8)
    elif arr.ndim == 3:
        gray = _gray_float(arr, channel)
        rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    else:
        raise ValueError("Unsupported image dimensions")
    if labels.shape != arr.shape[:2]:
        raise ValueError("Label map and image dimensions differ")
    edge = segmentation.find_boundaries(labels, mode="outer")
    result = rgb.copy()
    result[edge] = color
    return result


def save_labels(labels: np.ndarray, path: str | Path) -> Path:
    """Save integer instance labels as TIFF (lossless, supports >8-bit labels)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Save label maps as .tif/.tiff to preserve integer IDs")
    try:
        tifffile.imwrite(path, np.asarray(labels, dtype=np.uint32), compression=None)
    except Exception as exc:
        raise OSError(f"Could not save label image: {path}") from exc
    return path

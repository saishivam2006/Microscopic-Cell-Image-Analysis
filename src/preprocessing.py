"""Dtype-safe preprocessing utilities for fluorescence microscopy images.

Use enhanced images for visualization/segmentation only. Measure fluorescence on
the original image because denoising and contrast transforms alter pixel values.
"""
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile
from skimage import exposure, filters


def load_image(path: str | Path) -> np.ndarray:
    """Load PNG, TIFF, JPEG or BMP preserving bit depth; return RGB(A) order."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}:
        raise ValueError(f"Unsupported image extension: {path.suffix}")
    is_tiff = path.suffix.lower() in {".tif", ".tiff"}
    if is_tiff:
        # This project analyzes single 2D fields. Never silently discard Z/time pages.
        try:
            with tifffile.TiffFile(path) as tif:
                if len(tif.pages) > 1:
                    raise ValueError(
                        f"Multipage TIFF contains {len(tif.pages)} pages; select a 2D plane before analysis"
                    )
        except ValueError:
            raise
        except Exception as exc:
            raise OSError(f"Could not inspect TIFF structure: {path}") from exc
        try:
            image = tifffile.imread(path)
        except Exception as exc:
            raise OSError(f"Could not read TIFF image: {path}") from exc
        # tifffile returns TIFF RGB samples in RGB order; keep scientific values intact.
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise OSError(f"Corrupt or unsupported image: {path}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected grayscale or multichannel image, got {image.shape}")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA image, got {image.shape[2]} channels")
    if not np.issubdtype(image.dtype, np.number) or not np.all(np.isfinite(image)):
        raise ValueError("Image pixels must be finite numeric values")
    if not is_tiff and image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif not is_tiff and image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    return image


def select_channel(image: np.ndarray, channel: int | Literal["gray"] | None = None) -> np.ndarray:
    """Choose 0-based RGB(A) channel, convert to gray, or accept grayscale input."""
    image = np.asarray(image)
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got {image.shape}")
    if image.size == 0:
        raise ValueError("Image must not be empty")
    if image.ndim == 2:
        if channel not in (None, 0, "gray"):
            raise ValueError("Requested channel is absent from grayscale image")
        return image
    if image.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got {image.shape}")
    if image.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA data, got {image.shape[2]} channels")
    if channel is None:
        raise ValueError("Choose a channel explicitly for multichannel microscopy data")
    if channel == "gray":
        code = cv2.COLOR_RGB2GRAY if image.shape[2] == 3 else cv2.COLOR_RGBA2GRAY
        return cv2.cvtColor(image, code)
    if isinstance(channel, bool) or not isinstance(channel, (int, np.integer)) or not 0 <= channel < image.shape[2]:
        raise ValueError(f"Channel index must be in [0, {image.shape[2]-1}]")
    return image[..., channel]


def _normalise(image: np.ndarray):
    if image.size == 0:
        raise ValueError("Image must not be empty")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError(f"Expected grayscale or RGB/RGBA image, got {image.shape}")
    if not np.issubdtype(image.dtype, np.number) or not np.all(np.isfinite(image)):
        raise TypeError("Image must contain finite numeric values")
    lo, hi = float(np.min(image)), float(np.max(image))
    f = np.zeros(image.shape, np.float32) if hi <= lo else (image.astype(np.float32)-lo)/(hi-lo)
    return f, (lo, hi)


def _restore(f: np.ndarray, dtype: np.dtype, bounds: tuple[float, float]) -> np.ndarray:
    lo, hi = bounds
    out = np.clip(f, 0, 1) * (hi-lo) + lo
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.rint(np.clip(out, info.min, info.max)).astype(dtype)
    return out.astype(dtype)


def denoise(image: np.ndarray, method: Literal["gaussian", "median"] = "gaussian",
            strength: float = 1.0, kernel_size: int = 3) -> np.ndarray:
    """Reduce noise: Gaussian smooths fine noise; median rejects outliers and preserves edges.

    Small settings help avoid erasing small nuclei or merging adjacent nuclear boundaries.
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError(f"Expected grayscale or RGB/RGBA image, got {image.shape}")
    if strength < 0 or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("strength must be >=0 and kernel_size a positive odd integer")
    if method not in {"gaussian", "median"}:
        raise ValueError("method must be 'gaussian' or 'median'")
    if image.size == 0:
        raise ValueError("Image must not be empty")

    def filter_plane(plane):
        f, bounds = _normalise(plane)
        if method == "gaussian":
            result = filters.gaussian(f, sigma=strength, preserve_range=True)
        else:
            # Floating-point median avoids quantizing 16-bit microscopy intensities to 8-bit.
            footprint = np.ones((kernel_size, kernel_size), dtype=bool)
            result = filters.median(f, footprint=footprint)
        return _restore(result, plane.dtype, bounds)

    if image.ndim == 2:
        return filter_plane(image)
    channel_count = image.shape[2]
    processed = [filter_plane(image[..., i]) for i in range(channel_count)]
    # Alpha describes transparency, not a fluorescence signal; preserve it unchanged.
    if channel_count == 4:
        processed[3] = image[..., 3]
    return np.stack(processed, axis=-1)


def enhance_contrast(image: np.ndarray, method: Literal["equalize", "clahe"] = "clahe",
                     clip_limit: float = 0.02, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Global histogram equalization or local CLAHE for display/segmentation.

    CLAHE limits local histogram amplification and can reveal nuclei under uneven
    illumination. Both methods change intensity meaning and can amplify background.
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError(f"Expected grayscale or RGB/RGBA image, got {image.shape}")
    if image.size == 0:
        raise ValueError("Image must not be empty")
    if method not in {"equalize", "clahe"}:
        raise ValueError("method must be 'equalize' or 'clahe'")
    if method == "clahe":
        if clip_limit <= 0 or min(tile_grid_size) < 1:
            raise ValueError("clip_limit and tile sizes must be positive")

    def enhance_plane(plane):
        f, bounds = _normalise(plane)
        if method == "equalize":
            result = exposure.equalize_hist(f)
        else:
            result = exposure.equalize_adapthist(f, clip_limit=clip_limit, kernel_size=tile_grid_size)
        return _restore(result, plane.dtype, bounds)

    if image.ndim == 2:
        return enhance_plane(image)
    channels = [enhance_plane(image[..., i]) for i in range(image.shape[2])]
    if image.shape[2] == 4:
        channels[3] = image[..., 3]
    return np.stack(channels, axis=-1)


def display_image(image: np.ndarray, title: str = "Image", ax=None):
    """Show grayscale or RGB image with Matplotlib."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots()
    if image.ndim == 2:
        ax.imshow(image, cmap="gray", vmin=float(np.min(image)), vmax=float(np.max(image)))
    else:
        f = image.astype(np.float32)
        lo, hi = float(np.min(f)), float(np.max(f))
        if hi > lo:
            f = (f - lo) / (hi - lo)
        else:
            f = np.zeros_like(f)
        ax.imshow(np.clip(f, 0, 1))
    ax.set_title(title); ax.axis("off")
    return ax


def compare_images(before: np.ndarray, after: np.ndarray, titles=("Before", "After")):
    """Display a dimension-preserving before/after comparison."""
    import matplotlib.pyplot as plt
    if before.shape[:2] != after.shape[:2]:
        raise ValueError("Images must have the same spatial dimensions")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    display_image(before, titles[0], axes[0]); display_image(after, titles[1], axes[1])
    fig.tight_layout()
    return fig, axes


def save_processed(image: np.ndarray, source_path: str | Path, output_dir: str | Path,
                   suffix: str = "_processed") -> Path:
    """Save to a separate directory with a suffix, refusing to overwrite source."""
    source_path, output_dir = Path(source_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{source_path.stem}{suffix}{source_path.suffix.lower()}"
    if target.resolve() == source_path.resolve():
        raise ValueError("Refusing to overwrite original image")
    # Float TIFF preserves scientific intensities exactly; integer TIFF also
    # preserves supported source bit depths. PNG/JPEG are limited to integer
    # display formats in OpenCV, so refuse implicit lossy dtype conversion.
    if np.issubdtype(image.dtype, np.floating):
        if target.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("Floating-point images must be saved as TIFF to preserve values")
        tiff_image = image
        if image.ndim == 3 and image.shape[2] in (3, 4):
            # TIFF convention here is RGB(A), consistent with load_image.
            tiff_image = image
        tifffile.imwrite(target, tiff_image, photometric="rgb" if image.ndim == 3 and image.shape[2] >= 3 else "minisblack")
        return target
    if image.dtype not in (np.uint8, np.uint16):
        if target.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError(f"Cannot preserve {image.dtype} in {target.suffix}; choose TIFF")
        tifffile.imwrite(target, image)
        return target
    if target.suffix.lower() in {".tif", ".tiff"}:
        tifffile.imwrite(target, image,
                         photometric="rgb" if image.ndim == 3 and image.shape[2] >= 3 else "minisblack")
        return target
    encoded = image
    if image.ndim == 3 and image.shape[2] == 3:
        encoded = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        encoded = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    if not cv2.imwrite(str(target), encoded):
        raise OSError(f"Could not write processed image: {target}")
    return target

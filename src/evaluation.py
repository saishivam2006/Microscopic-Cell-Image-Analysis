"""Evaluate predicted nucleus instance masks against available annotations.

BBBC038 supplies manually drawn per-nucleus PNG masks in its training split.
This module never synthesizes truth data: absent/empty annotation folders return
an explicit unavailable result and no performance metrics.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from skimage.measure import label
from skimage.segmentation import find_boundaries


def load_ground_truth_instances(mask_dir: str | Path, expected_shape: tuple[int, int]):
    """Combine one-binary-PNG-per-instance annotations into integer labels.

    Returns `(None, reason)` when annotations are unavailable. Raises on unreadable
    or mismatched mask files; resizing is deliberately avoided to prevent silent
    alignment errors.
    """
    mask_dir = Path(mask_dir)
    if not mask_dir.is_dir():
        return None, f"Ground-truth directory not found: {mask_dir}"
    files = sorted(mask_dir.glob("*.png"))
    if not files:
        return None, f"No manual PNG masks found in: {mask_dir}"
    labels = np.zeros(expected_shape, dtype=np.int32)
    occupied = np.zeros(expected_shape, dtype=bool)
    next_id = 1
    for path in files:
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise OSError(f"Could not read annotation mask: {path}")
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        if mask.shape != expected_shape:
            raise ValueError(f"Annotation dimensions {mask.shape} do not match image {expected_shape}: {path}")
        foreground = mask > 0
        if np.any(occupied & foreground):
            raise ValueError(f"Overlapping individual ground-truth masks at {path}")
        labels[foreground] = next_id
        occupied |= foreground
        next_id += 1
    return labels, None


def _binary_scores(truth: np.ndarray, pred: np.ndarray) -> dict[str, float | int]:
    tp = int(np.count_nonzero(truth & pred))
    fp = int(np.count_nonzero(~truth & pred))
    fn = int(np.count_nonzero(truth & ~pred))
    union = tp + fp + fn
    iou = tp / union if union else float("nan")
    dice_den = 2 * tp + fp + fn
    dice = 2 * tp / dice_den if dice_den else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1_den = precision + recall
    f1 = (2 * precision * recall / f1_den) if np.isfinite(f1_den) and f1_den else float("nan")
    return {"pixel_tp": tp, "pixel_fp": fp, "pixel_fn": fn,
            "pixel_iou": iou, "pixel_dice": dice,
            "pixel_precision": precision, "pixel_recall": recall, "pixel_f1": f1}


def _object_scores(gt_labels: np.ndarray, pred_labels: np.ndarray,
                   match_iou_threshold: float) -> dict[str, float | int]:
    gt_values, gt_index = np.unique(gt_labels, return_inverse=True)
    pred_values, pred_index = np.unique(pred_labels, return_inverse=True)
    gt_ids, pred_ids = gt_values[gt_values > 0], pred_values[pred_values > 0]
    n_gt, n_pred = len(gt_ids), len(pred_ids)
    # Build the instance intersection table in one pass over pixels. A nested
    # per-object full-image scan scales poorly for crowded microscopy fields.
    gt_pixel_index = gt_index.reshape(-1)
    pred_pixel_index = pred_index.reshape(-1)
    gt_positive = gt_values[gt_pixel_index] > 0
    pred_positive = pred_values[pred_pixel_index] > 0
    gt_areas = np.bincount(gt_pixel_index[gt_positive], minlength=len(gt_values))[gt_values > 0]
    pred_areas = np.bincount(pred_pixel_index[pred_positive], minlength=len(pred_values))[pred_values > 0]
    both = gt_positive & pred_positive
    if n_gt and n_pred and np.any(both):
        # Convert unique-value indices (which include background) into compact IDs.
        gt_compact = np.searchsorted(gt_values[gt_values > 0], gt_values[gt_pixel_index[both]])
        pred_compact = np.searchsorted(pred_values[pred_values > 0], pred_values[pred_pixel_index[both]])
        intersections = np.bincount(gt_compact * n_pred + pred_compact,
                                    minlength=n_gt * n_pred).reshape(n_gt, n_pred)
    else:
        intersections = np.zeros((n_gt, n_pred), dtype=np.int64)
    unions = gt_areas[:, None] + pred_areas[None, :] - intersections
    ious = np.divide(intersections, unions, out=np.zeros_like(intersections, dtype=float), where=unions > 0)
    matches = []
    if ious.size:
        # First maximize the number of threshold-qualified pairs, then total IoU.
        # A plain maximum-IoU assignment can let a sub-threshold pair block a
        # valid match elsewhere in the matrix.
        bonus = min(n_gt, n_pred) + 1.0
        rewards = np.where(ious >= match_iou_threshold, bonus + ious, 0.0)
        rows, cols = linear_sum_assignment(-rewards)
        matches = [(r, c, float(ious[r, c])) for r, c in zip(rows, cols)
                   if ious[r, c] >= match_iou_threshold]
    tp = len(matches); fp = len(pred_ids) - tp; fn = len(gt_ids) - tp
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision + recall) and precision + recall else float("nan"))
    return {"ground_truth_objects": len(gt_ids), "predicted_objects": len(pred_ids),
            "matched_objects": tp, "object_precision": precision,
            "object_recall": recall, "object_f1": f1,
            "matched_object_mean_iou": float(np.mean([m[2] for m in matches])) if matches else float("nan"),
            "object_match_iou_threshold": match_iou_threshold}


def evaluate_segmentation(gt_labels: np.ndarray | None, pred_labels: np.ndarray,
                          match_iou_threshold: float = 0.5) -> dict[str, object]:
    """Compute pixel-level and one-to-one object-level segmentation scores.

    Pixel scores compare foreground pixels regardless of instance identities.
    Object scores use one-to-one Hungarian matching by instance IoU and count a
    match only when IoU reaches `match_iou_threshold`. Inputs must be aligned;
    this function intentionally never resizes either mask.
    """
    if gt_labels is None:
        return {"available": False, "reason": "No valid ground-truth annotation supplied; metrics not reported."}
    gt_labels, pred_labels = np.asarray(gt_labels), np.asarray(pred_labels)
    if gt_labels.ndim != 2 or pred_labels.ndim != 2:
        raise ValueError("Ground truth and prediction must be 2D label maps")
    if gt_labels.size == 0 or pred_labels.size == 0:
        raise ValueError("Ground truth and prediction masks must not be empty")
    if gt_labels.shape != pred_labels.shape:
        raise ValueError(f"Mask dimensions differ (GT {gt_labels.shape}, prediction {pred_labels.shape}); align upstream")
    for name, labels in (("ground truth", gt_labels), ("prediction", pred_labels)):
        if not np.issubdtype(labels.dtype, np.integer):
            raise TypeError(f"{name} labels must be integer instance IDs")
        if np.any(labels < 0):
            raise ValueError(f"{name} labels cannot contain negative IDs")
    if not 0 < match_iou_threshold <= 1:
        raise ValueError("match_iou_threshold must be in (0, 1]")
    if (np.any(gt_labels > np.iinfo(np.int32).max)
            or np.any(pred_labels > np.iinfo(np.int32).max)):
        raise ValueError("Label IDs exceed the supported int32 range")
    gt = gt_labels > 0; pred = pred_labels > 0
    result = {"available": True, **_binary_scores(gt, pred),
              **_object_scores(gt_labels.astype(np.int32), pred_labels.astype(np.int32), match_iou_threshold)}
    return result


def comparison_figure(image: np.ndarray, gt_labels: np.ndarray | None,
                      pred_labels: np.ndarray, output_path: str | Path | None = None):
    """Plot source image and GT/predicted instance boundaries side by side."""
    image = np.asarray(image)
    if pred_labels.shape != image.shape[:2]:
        raise ValueError("Prediction and source image dimensions differ")
    if gt_labels is not None and gt_labels.shape != pred_labels.shape:
        raise ValueError("Ground truth and prediction dimensions differ")
    columns = 3 if gt_labels is not None else 2
    fig, axes = plt.subplots(1, columns, figsize=(5 * columns, 5))
    if columns == 2:
        axes = np.asarray(axes)
    if image.ndim == 2:
        axes[0].imshow(image, cmap="gray")
    else:
        axes[0].imshow(image)
    axes[0].set_title("Original microscopy image")
    axes[0].axis("off")
    idx = 1
    if gt_labels is not None:
        axes[idx].imshow(image, cmap="gray" if image.ndim == 2 else None)
        axes[idx].imshow(find_boundaries(gt_labels, mode="outer"), cmap="Greens", alpha=.75)
        axes[idx].set_title(f"Manual ground truth ({len(np.unique(gt_labels))-1} instances)")
        axes[idx].axis("off"); idx += 1
    axes[idx].imshow(image, cmap="gray" if image.ndim == 2 else None)
    axes[idx].imshow(find_boundaries(pred_labels, mode="outer"), cmap="magma", alpha=.75)
    axes[idx].set_title(f"Predicted ({len(np.unique(pred_labels))-1} instances)")
    axes[idx].axis("off")
    fig.tight_layout()
    if output_path is not None:
        path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return fig, axes


def evaluate_image_files(image_path: str | Path, gt_mask_dir: str | Path,
                         pred_label_path: str | Path, match_iou_threshold: float = 0.5):
    """Load image-aligned annotations and prediction; return metrics and labels."""
    image_path, pred_label_path = Path(image_path), Path(pred_label_path)
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    pred = cv2.imread(str(pred_label_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read source image: {image_path}")
    if image.ndim == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    if pred is None:
        raise OSError(f"Could not read predicted label mask: {pred_label_path}")
    expected = image.shape[:2]
    if pred.ndim != 2 or pred.shape != expected:
        raise ValueError(f"Prediction shape {pred.shape} does not match source spatial shape {expected}")
    gt, reason = load_ground_truth_instances(gt_mask_dir, expected)
    if gt is None:
        return {"available": False, "reason": reason}, image, None, pred
    return evaluate_segmentation(gt, pred, match_iou_threshold), image, gt, pred


NO_ANNOTATION_GUIDANCE = (
    "For images without valid masks, leave segmentation metrics unreported. "
    "A trained annotator can draw instance polygons with Fiji/ImageJ ROI tools, "
    "QuPath, or napari Shapes/Labels, export a label image with one integer per "
    "nucleus, and retain an image-to-annotation mapping. Use independent review "
    "or adjudication for ambiguous boundaries and document the annotation protocol."
)

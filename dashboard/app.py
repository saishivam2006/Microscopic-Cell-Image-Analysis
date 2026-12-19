"""Streamlit interface for the modular fluorescence microscopy workflow."""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from io import BytesIO

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tifffile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from preprocessing import load_image, select_channel, denoise, enhance_contrast, save_processed
from segmentation import segment_nuclei, boundary_overlay, save_labels
from feature_extraction import extract_nuclear_features, export_features
from analysis import make_plots
from evaluation import evaluate_segmentation, load_ground_truth_instances
from skimage.segmentation import find_boundaries


DATASET = PROJECT / "data" / "raw" / "BBBC038_stage1_train"
OUTPUTS = PROJECT / "outputs"

st.set_page_config(page_title="Microscopy Nuclei Analysis", page_icon=None,
                   layout="wide", initial_sidebar_state="expanded")
st.title("Fluorescence Microscopy Nuclei Analysis")
st.caption("Classical image processing for candidate nuclear detection and measurement. This workflow does not segment whole cells.")


def decode_upload(upload) -> np.ndarray:
    raw_bytes = upload.getvalue()
    if Path(upload.name).suffix.lower() in {".tif", ".tiff"}:
        try:
            with tifffile.TiffFile(BytesIO(raw_bytes)) as tif:
                if len(tif.pages) > 1:
                    raise ValueError("Multipage TIFF detected. Select a single 2D plane before uploading.")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not inspect TIFF file: {exc}") from exc
        try:
            arr = tifffile.imread(BytesIO(raw_bytes))
        except Exception as exc:
            raise ValueError(f"Could not decode TIFF file: {exc}") from exc
    else:
        data = np.frombuffer(raw_bytes, dtype=np.uint8)
        arr = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if arr is None or arr.size == 0:
        raise ValueError("Could not decode image. Try PNG, TIFF or JPEG.")
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape: {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected grayscale, RGB or RGBA image, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.all(np.isfinite(arr)):
        raise ValueError("Image must contain finite numeric pixels")
    return arr


def displayable(image: np.ndarray) -> np.ndarray:
    """Convert data to a display range only; preserve source for measurement."""
    if image.dtype == np.uint8:
        return image
    finite = np.asarray(image, dtype=np.float32)
    lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.clip((finite - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def dataset_ground_truth(image_name: str, shape: tuple[int, int]):
    """Find official BBBC038 annotations only when uploaded filename maps exactly."""
    if not DATASET.is_dir():
        return None, "BBBC038 training data are not present in the expected project data folder."
    candidates = list(DATASET.glob(f"*/images/{image_name}"))
    if len(candidates) != 1:
        return None, "No unique matching BBBC038 training image found for this uploaded filename."
    gt_dir = candidates[0].parent.parent / "masks"
    return load_ground_truth_instances(gt_dir, shape)


with st.sidebar:
    st.header("Workflow settings")
    uploaded = st.file_uploader("Upload microscopy image", type=["png", "tif", "tiff", "jpg", "jpeg", "bmp"])
    st.caption("Images remain local to this Streamlit process. Use a single field of view per upload.")

if uploaded is None:
    st.info("Upload a fluorescence microscopy image to begin. BBBC038 manual masks are used for evaluation only when the uploaded filename matches a source image in the local training set.")
    st.stop()

try:
    original = decode_upload(uploaded)
    height, width = original.shape[:2]
except Exception as exc:
    st.error(f"Image loading failed: {exc}")
    st.stop()

st.header("1. Image upload")
cols = st.columns([2, 1])
with cols[0]:
    st.image(displayable(original), caption=f"Original: {uploaded.name}", width="stretch")
with cols[1]:
    st.metric("Image dimensions", f"{width} × {height} px")
    st.write(f"**Array shape:** `{original.shape}`")
    st.write(f"**Data type:** `{original.dtype}`")
    st.write(f"**Intensity range:** {float(np.min(original)):.4g} to {float(np.max(original)):.4g}")

channel = None
if original.ndim == 3:
    labels = [f"Channel {i}" for i in range(original.shape[2])]
    if original.shape[2] == 3:
        labels = ["Red channel", "Green channel", "Blue channel"]
    channel = st.selectbox("Select nuclear fluorescence channel", range(original.shape[2]),
                           format_func=lambda i: labels[i], index=0)
try:
    nuclear_raw = select_channel(original, channel=channel)
except Exception as exc:
    st.error(f"Channel selection failed: {exc}")
    st.stop()

st.header("2. Preprocessing")
pc1, pc2 = st.columns(2)
with pc1:
    blur_sigma = st.slider("Gaussian blur strength (σ)", min_value=0.0, max_value=4.0,
                           value=1.0, step=0.1, help="Higher values smooth more noise but may soften boundaries between adjacent nuclei.")
with pc2:
    contrast_method = st.selectbox("Contrast enhancement", ["clahe", "equalize"],
                                   format_func=lambda x: "CLAHE (local)" if x == "clahe" else "Histogram equalization")
    clahe_clip = st.slider("CLAHE clip limit", 0.005, 0.1, 0.02, 0.005, disabled=contrast_method != "clahe")
try:
    smooth = denoise(nuclear_raw, method="gaussian", strength=blur_sigma)
    processed = enhance_contrast(smooth, method=contrast_method, clip_limit=clahe_clip)
    b1, b2 = st.columns(2)
    b1.image(displayable(nuclear_raw), caption="Selected raw channel", width="stretch", clamp=True)
    b2.image(displayable(processed), caption="Denoised + contrast enhanced", width="stretch", clamp=True)
except Exception as exc:
    st.error(f"Preprocessing failed: {exc}")
    st.stop()
st.caption("Contrast and denoising are used to aid segmentation. Fluorescence measurements below use the original selected channel.")

st.header("3. Nuclei segmentation")
s1, s2, s3 = st.columns(3)
with s1:
    seg_method = st.selectbox("Segmentation method", ["otsu", "adaptive", "watershed"],
                              format_func=lambda x: {"otsu": "Otsu threshold", "adaptive": "Adaptive threshold", "watershed": "Otsu + watershed"}[x])
with s2:
    min_area = st.number_input("Minimum nucleus area (pixels²)", min_value=0, value=30, step=10)
with s3:
    min_distance = st.number_input("Watershed marker spacing (px)", min_value=1, value=8, step=1,
                                   disabled=seg_method != "watershed")
if seg_method == "adaptive":
    a1, a2 = st.columns(2)
    block_size = a1.slider("Adaptive neighborhood size (odd pixels)", 15, 151, 51, 2)
    adaptive_offset = a2.slider("Adaptive threshold offset", -0.1, 0.1, -0.02, 0.005)
else:
    block_size, adaptive_offset = 51, -0.02
try:
    binary, nucleus_labels = segment_nuclei(
        processed, method=seg_method, min_area=int(min_area),
        min_distance=int(min_distance), block_size=int(block_size), offset=float(adaptive_offset),
        closing_radius=2, opening_radius=1)
    overlay = boundary_overlay(original, nucleus_labels, channel=channel)
except Exception as exc:
    st.error(f"Segmentation failed: {exc}")
    st.stop()
segcols = st.columns(3)
segcols[0].image(binary.astype(np.uint8) * 255, caption="Binary nuclear foreground", width="stretch")
segcols[1].image(displayable(nucleus_labels), caption="Instance labels (unique IDs)", width="stretch")
segcols[2].image(overlay, caption="Nuclear boundaries on original image", width="stretch")
st.metric("Candidate nuclei detected", int(nucleus_labels.max()))
st.caption("Detected objects are candidate stained nuclear regions, not confirmed biological cells or whole-cell segmentations. Inspect masks for merges, splits and artifacts.")

st.header("4. Quantitative analysis")
try:
    features = extract_nuclear_features(nucleus_labels, nuclear_raw, uploaded.name)
    if features.empty:
        st.warning("No nuclei met the current segmentation and minimum-area settings.")
    else:
        st.dataframe(features, width="stretch", hide_index=True)
        summary_cols = st.columns(4)
        summary_cols[0].metric("Nuclei", len(features))
        summary_cols[1].metric("Median area", f"{features.area_px.median():.1f} px²")
        summary_cols[2].metric("Median mean intensity", f"{features.mean_intensity.median():.3g}")
        summary_cols[3].metric("Median eccentricity", f"{features.eccentricity.median():.3f}")
        with TemporaryDirectory() as temp_dir:
            preview_paths = make_plots(features, temp_dir)
            for plot_path in preview_paths:
                st.image(str(plot_path), caption=Path(plot_path).stem.replace("_", " ").title(), width="stretch")
except Exception as exc:
    st.error(f"Feature extraction failed: {exc}")
    st.stop()
st.caption("Image measurements are descriptive. Fluorescence intensity is not protein expression or biological activity without experimental controls, background correction and calibration.")

st.header("5. Evaluation")
try:
    gt_labels, gt_reason = dataset_ground_truth(uploaded.name, (height, width))
except Exception as exc:
    gt_labels, gt_reason = None, f"Manual masks failed validation: {exc}"
if gt_labels is None:
    st.info(f"Evaluation unavailable: {gt_reason} No segmentation metrics are reported without valid manual annotations.")
else:
    try:
        metrics = evaluate_segmentation(gt_labels, nucleus_labels, match_iou_threshold=0.5)
        st.write("Pixel metrics evaluate foreground overlap; object metrics use one-to-one instance matching at IoU ≥ 0.5.")
        st.dataframe(pd.DataFrame([metrics]), width="stretch", hide_index=True)
        eval_fig, eval_ax = plt.subplots(1, 2, figsize=(10, 4))
        eval_ax[0].imshow(original, cmap="gray" if original.ndim == 2 else None)
        eval_ax[0].imshow(find_boundaries(gt_labels, mode="outer"), cmap="Greens", alpha=0.8)
        eval_ax[0].set_title("Manual ground truth boundaries"); eval_ax[0].axis("off")
        eval_ax[1].imshow(original, cmap="gray" if original.ndim == 2 else None)
        eval_ax[1].imshow(find_boundaries(nucleus_labels, mode="outer"), cmap="magma", alpha=0.8)
        eval_ax[1].set_title("Predicted boundaries"); eval_ax[1].axis("off")
        st.pyplot(eval_fig); plt.close(eval_fig)
    except Exception as exc:
        st.error(f"Evaluation failed: {exc}")

st.header("6. Export")
csv_bytes = features.to_csv(index=False).encode("utf-8")
st.download_button("Download measurements CSV", csv_bytes,
                   file_name=f"{Path(uploaded.name).stem}_nuclear_features.csv", mime="text/csv")
if st.button("Save segmentation images and plots to outputs"):
    try:
        masks_dir = OUTPUTS / "masks"; plots_dir = OUTPUTS / "figures"; proc_dir = PROJECT / "data" / "processed"
        masks_dir.mkdir(parents=True, exist_ok=True); plots_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(uploaded.name).stem
        label_path = save_labels(nucleus_labels, masks_dir / f"{stem}_labels.tif")
        cv2.imwrite(str(masks_dir / f"{stem}_binary.png"), binary.astype(np.uint8) * 255)
        cv2.imwrite(str(masks_dir / f"{stem}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        export_features(features, OUTPUTS / "measurements" / f"{stem}_features.csv")
        saved_plots = make_plots(features, plots_dir)
        # Save processed selected channel separately from raw upload.
        save_processed(processed, Path(uploaded.name), proc_dir, suffix="_processed")
        st.success(f"Saved label map and images under {masks_dir}, plots under {plots_dir}, and measurements under {OUTPUTS / 'measurements'}.")
    except Exception as exc:
        st.error(f"Export failed: {exc}")

"""Core regression tests using synthetic images, never biological performance claims."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocessing import load_image, select_channel, denoise, enhance_contrast, save_processed
from segmentation import clean_mask, distance_watershed, segment_nuclei, save_labels
from feature_extraction import extract_nuclear_features, export_features
from analysis import summarize_features, make_plots
from evaluation import evaluate_segmentation, load_ground_truth_instances


class PreprocessingTests(unittest.TestCase):
    def test_png_uint16_preserves_shape_dtype_and_values(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "raw.PNG"
            source = np.arange(120, dtype=np.uint16).reshape(10, 12) * 300
            self.assertTrue(cv2.imwrite(str(path), source))
            loaded = load_image(path)
            np.testing.assert_array_equal(loaded, source)
            self.assertEqual(loaded.dtype, np.uint16)

    def test_tiff_float32_and_jpeg_rgb_load(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            values = np.linspace(-1, 1, 30, dtype=np.float32).reshape(5, 6)
            tifffile.imwrite(root / "float.tif", values)
            loaded = load_image(root / "float.tif")
            self.assertEqual(loaded.dtype, np.float32)
            np.testing.assert_allclose(loaded, values)
            rgb = np.zeros((16, 18, 3), np.uint8); rgb[..., 0] = 200
            cv2.imwrite(str(root / "rgb.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            jpeg = load_image(root / "rgb.jpg")
            self.assertEqual(jpeg.shape, rgb.shape)
            self.assertGreater(float(jpeg[..., 0].mean()), float(jpeg[..., 2].mean()))

    def test_rgb_tiff_preserves_channel_order_and_shape(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rgb.tif"
            rgb = np.zeros((7, 9, 3), np.uint16); rgb[..., 0] = 111; rgb[..., 2] = 999
            tifffile.imwrite(path, rgb, photometric="rgb")
            loaded = load_image(path)
            np.testing.assert_array_equal(loaded, rgb)

    def test_bmp_and_multipage_tiff_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bmp = np.full((9, 11), 87, np.uint8)
            cv2.imwrite(str(root / "sample.bmp"), bmp)
            self.assertEqual(load_image(root / "sample.bmp").shape, bmp.shape)
            tifffile.imwrite(root / "stack.tif", np.zeros((2, 9, 11), np.uint8), photometric="minisblack")
            with self.assertRaisesRegex(ValueError, "Multipage TIFF"):
                load_image(root / "stack.tif")

    def test_unsupported_and_corrupt_inputs_fail_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            unsupported = Path(td) / "image.gif"; unsupported.write_bytes(b"x")
            corrupt = Path(td) / "bad.png"; corrupt.write_bytes(b"not png")
            with self.assertRaises(ValueError): load_image(unsupported)
            with self.assertRaises(OSError): load_image(corrupt)

    def test_filter_dimensions_dtype_and_float_tiff_round_trip(self):
        source = np.zeros((25, 31), dtype=np.uint16); source[7:18, 8:20] = 900
        for result in (denoise(source, "gaussian", 1), denoise(source, "median", kernel_size=3),
                       enhance_contrast(source, "clahe")):
            self.assertEqual(result.shape, source.shape)
            self.assertEqual(result.dtype, source.dtype)
        floating = denoise(source.astype(np.float32) / 9.0)
        with tempfile.TemporaryDirectory() as td:
            out = save_processed(floating, "raw.tif", td)
            self.assertTrue(out.exists())
            self.assertEqual(tifffile.imread(out).dtype, np.float32)

    def test_rgb_tiff_save_round_trip_preserves_channels(self):
        rgb = np.zeros((6, 8, 3), dtype=np.uint16); rgb[..., 0] = 123; rgb[..., 2] = 456
        with tempfile.TemporaryDirectory() as td:
            path = save_processed(rgb, "source.tif", td)
            np.testing.assert_array_equal(load_image(path), rgb)

    def test_multichannel_filtering_never_mixes_channels(self):
        rgb = np.zeros((17, 19, 3), np.uint16)
        rgb[..., 0] = 400; rgb[..., 1] = 30000; rgb[..., 2] = 62000
        filtered = denoise(rgb, "gaussian", 1.2)
        contrasted = enhance_contrast(rgb, "clahe")
        self.assertEqual(filtered.shape, rgb.shape)
        self.assertEqual(filtered.dtype, rgb.dtype)
        for c in range(3):
            self.assertTrue(np.all(filtered[..., c] == rgb[..., c]))
            self.assertTrue(np.all(contrasted[..., c] == rgb[..., c]))

    def test_channel_selection_requires_explicit_multichannel_choice(self):
        rgb = np.zeros((4, 5, 3), np.uint8); rgb[..., 1] = 19
        with self.assertRaises(ValueError): select_channel(rgb)
        np.testing.assert_array_equal(select_channel(rgb, 1), rgb[..., 1])


class SegmentationTests(unittest.TestCase):
    def test_area_cleanup_and_contiguous_labels(self):
        mask = np.zeros((40, 40), bool); mask[5:20, 5:20] = True; mask[1, 1] = True
        cleaned = clean_mask(mask, min_area=5, opening_radius=0, closing_radius=0)
        self.assertFalse(cleaned[1, 1])
        binary, labels = segment_nuclei((mask * 255).astype(np.uint8), method="otsu",
                                        min_area=5, opening_radius=0, closing_radius=0)
        self.assertTrue(np.array_equal(binary, labels > 0))
        self.assertEqual(int(labels.max()), 1)

    def test_watershed_splits_touching_nuclei(self):
        yy, xx = np.ogrid[:80, :100]
        mask = ((yy-40)**2 + (xx-36)**2 <= 20**2) | ((yy-40)**2 + (xx-62)**2 <= 20**2)
        labels = distance_watershed(mask, min_distance=8)
        self.assertEqual(len(np.unique(labels)) - 1, 2)
        self.assertTrue(np.all(labels[~mask] == 0))

    def test_watershed_single_pixel_at_origin_is_not_lost(self):
        mask = np.zeros((5, 5), bool); mask[0, 0] = True
        labels = distance_watershed(mask, min_distance=1)
        self.assertEqual(int(labels[0, 0]), 1)

    def test_label_tiff_round_trip_preserves_ids(self):
        labels = np.zeros((9, 10), np.int32); labels[1:4, 1:4] = 7; labels[5:8, 5:9] = 301
        with tempfile.TemporaryDirectory() as td:
            path = save_labels(labels, Path(td) / "ids.tif")
            np.testing.assert_array_equal(tifffile.imread(path), labels.astype(np.uint32))

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError): segment_nuclei(np.zeros((20, 20), np.uint8), method="wat")
        with self.assertRaises(ValueError): segment_nuclei(np.zeros((20, 20), np.uint8), method="adaptive", block_size=4)


class FeatureAndAnalysisTests(unittest.TestCase):
    def _example(self):
        labels = np.zeros((20, 20), np.int32); labels[2:5, 3:7] = 1; labels[10:15, 11:17] = 2
        image = np.zeros_like(labels, dtype=np.uint16); image[labels == 1] = 10; image[labels == 2] = 50
        return labels, image

    def test_features_match_labeled_objects_and_raw_intensities(self):
        labels, image = self._example()
        table = extract_nuclear_features(labels, image, "example.png")
        self.assertEqual(len(table), 2)
        self.assertEqual(table["nucleus_id"].tolist(), [1, 2])
        self.assertEqual(table["area_px"].tolist(), [12, 30])
        self.assertEqual(table["mean_intensity"].tolist(), [10, 50])
        self.assertTrue((table["circularity"] > 0).all())

    def test_features_keep_segmentation_label_identity(self):
        labels = np.zeros((8, 8), np.int32); labels[1:3, 1:3] = 7; labels[5:7, 5:7] = 301
        result = extract_nuclear_features(labels, np.ones_like(labels), "ids.png")
        self.assertEqual(result.nucleus_id.tolist(), [7, 301])

    def test_empty_and_mismatched_measurement_inputs(self):
        empty = extract_nuclear_features(np.zeros((4, 4), np.int32), np.zeros((4, 4)), "none")
        self.assertTrue(empty.empty)
        with self.assertRaises(ValueError): extract_nuclear_features(np.zeros((2, 2), int), np.zeros((3, 3)), "bad")
        with self.assertRaises(ValueError): extract_nuclear_features(np.ones((2, 2), int), None, "missing-intensity")
        with self.assertRaises(ValueError): extract_nuclear_features(-np.ones((2, 2), int), np.ones((2, 2)), "negative-label")

    def test_csv_row_count_and_summary_counts(self):
        labels, image = self._example(); table = extract_nuclear_features(labels, image, "example.png")
        counts, summary = summarize_features(table)
        self.assertEqual(int(counts.detected_nuclei.iloc[0]), len(table))
        self.assertIn("ALL_IMAGES_POOLED_OBJECTS", set(summary.image_name))
        with tempfile.TemporaryDirectory() as td:
            path = export_features(table, Path(td) / "features.csv")
            self.assertEqual(len(pd.read_csv(path)), 2)
            plots = make_plots(table, Path(td) / "figures")
            self.assertGreaterEqual(len(plots), 6)


class EvaluationTests(unittest.TestCase):
    def test_perfect_pixel_and_instance_metrics(self):
        labels = np.zeros((12, 12), np.int32); labels[1:4, 1:4] = 1; labels[7:10, 7:10] = 2
        result = evaluate_segmentation(labels, labels)
        for key in ("pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall", "pixel_f1",
                    "object_precision", "object_recall", "object_f1", "matched_object_mean_iou"):
            self.assertAlmostEqual(result[key], 1.0)

    def test_pixel_scores_can_hide_instance_merge(self):
        truth = np.zeros((12, 12), np.int32); truth[1:4, 1:4] = 1; truth[7:10, 7:10] = 2
        pred = (truth > 0).astype(np.int32)  # same foreground, incorrectly merged instance ID
        result = evaluate_segmentation(truth, pred)
        self.assertAlmostEqual(result["pixel_iou"], 1.0)
        self.assertEqual(result["object_precision"], 1.0)
        self.assertEqual(result["object_recall"], 0.5)

    def test_missing_gt_and_alignment_validation(self):
        self.assertFalse(evaluate_segmentation(None, np.zeros((2, 2), int))["available"])
        with self.assertRaises(ValueError): evaluate_segmentation(np.zeros((2, 2), int), np.zeros((3, 3), int))

    def test_large_label_ids_are_rejected_before_int32_conversion(self):
        gt = np.zeros((2, 2), np.int64); pred = gt.copy(); pred[0, 0] = 2**40
        with self.assertRaisesRegex(ValueError, "int32 range"):
            evaluate_segmentation(gt, pred)

    def test_ground_truth_pngs_assembled_as_instances(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td); a = np.zeros((8, 8), np.uint8); a[1:3, 1:3] = 255
            b = np.zeros((8, 8), np.uint8); b[5:7, 5:7] = 255
            cv2.imwrite(str(folder / "a.png"), a); cv2.imwrite(str(folder / "b.png"), b)
            labels, reason = load_ground_truth_instances(folder, (8, 8))
            self.assertIsNone(reason)
            self.assertEqual(len(np.unique(labels)) - 1, 2)


if __name__ == "__main__":
    unittest.main()

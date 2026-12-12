"""Synthetic tests for validation-only Gaussian blur robustness."""

import tempfile
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import functional as TF

from scripts.evaluate_blur_robustness import add_clean_drops, aggregate_rows, plot_aggregate
from src.robustness import (
    GaussianBlurDataset,
    apply_gaussian_blur_normalized,
    evaluate_segmentation,
    gaussian_kernel_size,
)


class GaussianBlurTest(unittest.TestCase):
    def test_kernel_and_invalid_sigma(self):
        self.assertEqual(gaussian_kernel_size(0), 1)
        self.assertEqual(gaussian_kernel_size(1), 7)
        self.assertEqual(gaussian_kernel_size(2), 13)
        for sigma in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gaussian_kernel_size(sigma)

    def test_blur_is_before_normalization_and_mask_is_unchanged(self):
        raw = torch.zeros(3, 9, 9)
        raw[:, 4, 4] = torch.tensor([1.0, 0.5, 0.25])
        normalized = (raw - 0.5) / 0.5
        mask = torch.arange(81).reshape(9, 9)
        dataset = TensorDataset(normalized.unsqueeze(0), mask.unsqueeze(0))

        clean_image, clean_mask = GaussianBlurDataset(dataset, 0)[0]
        self.assertTrue(torch.equal(clean_image, normalized))
        self.assertTrue(torch.equal(clean_mask, mask))

        blurred_image, blurred_mask = GaussianBlurDataset(dataset, 1)[0]
        expected_raw = TF.gaussian_blur(raw, [7, 7], [1.0, 1.0])
        expected_normalized = (expected_raw - 0.5) / 0.5
        self.assertTrue(torch.allclose(blurred_image, expected_normalized, atol=1e-6))
        self.assertTrue(torch.equal(blurred_mask, mask))
        self.assertFalse(torch.equal(blurred_image, normalized))

    def test_batched_input_matches_individual_input(self):
        images = torch.rand(2, 3, 11, 11) * 2 - 1
        batch = apply_gaussian_blur_normalized(images, 1)
        individual = torch.stack([
            apply_gaussian_blur_normalized(image, 1) for image in images
        ])
        self.assertTrue(torch.allclose(batch, individual))


class EvaluationTest(unittest.TestCase):
    def test_dataset_level_confusion_matrix(self):
        targets = torch.tensor([
            [[0, 0], [1, 2]],
            [[2, 1], [1, 0]],
        ])
        predictions = torch.tensor([
            [[0, 1], [1, 2]],
            [[0, 1], [2, 0]],
        ])
        logits = torch.nn.functional.one_hot(predictions, num_classes=3)
        logits = logits.permute(0, 3, 1, 2).float()
        loader = DataLoader(TensorDataset(logits, targets), batch_size=1)
        result = evaluate_segmentation(nn.Identity(), loader, "cpu")
        self.assertEqual(result["confusion_matrix"], [[2, 1, 0], [0, 2, 1], [1, 0, 1]])
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["pixels"], 8)
        self.assertAlmostEqual(result["miou"], (0.5 + 0.5 + 1 / 3) / 3)

    def test_aggregation_uses_sample_std_and_clean_drop(self):
        rows = []
        for seed, clean, blurred in ((42, 0.8, 0.6), (43, 0.6, 0.5), (44, 0.7, 0.4)):
            for sigma, value in ((0.0, clean), (1.0, blurred)):
                rows.append({
                    "experiment": "e1_unet_ce",
                    "seed": seed,
                    "sigma_pixels": sigma,
                    "miou": value,
                    "foreground_iou": value,
                    "background_iou": value,
                    "border_iou": value,
                })
        add_clean_drops(rows)
        aggregate = aggregate_rows(rows)
        blurred = next(row for row in aggregate if row["sigma_pixels"] == 1.0)
        self.assertEqual(blurred["n_seeds"], 3)
        self.assertAlmostEqual(blurred["miou_mean"], 0.5)
        self.assertAlmostEqual(blurred["miou_std"], 0.1)
        self.assertAlmostEqual(blurred["miou_drop_mean"], 0.2)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curves.png"
            plot_aggregate(aggregate, path)
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()

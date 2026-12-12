"""Checks for scripts/visualize_predictions.py on synthetic data (no dataset download)."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from scripts import visualize_predictions as viz
from scripts.evaluate_blur_robustness import PROVENANCE_FILES
from src.metrics import confusion_matrix, iou_from_confusion
from src.models import build_model


class ConstantModel(nn.Module):
    """Predicts one fixed class everywhere."""

    def __init__(self, label):
        super().__init__()
        self.label = label

    def forward(self, images):
        logits = torch.zeros(images.shape[0], 3, *images.shape[-2:])
        logits[:, self.label] = 1.0
        return logits


class FakeValDataset(torch.utils.data.Dataset):
    """Mimics PetSegmentationDataset: normalized images, masks, image file names."""

    def __init__(self, count=6, size=16):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.rand(count, 3, size, size, generator=generator) * 2 - 1
        self.masks = torch.randint(0, 3, (count, size, size), generator=generator)
        self.masks[0] = 0
        self.masks[0, :, :8] = 1  # left half background, right half pet, no border
        self.indices = list(range(count))
        self.dataset = type("Inner", (), {"_images": [f"/x/breed_{i}.jpg" for i in range(count)]})()

    def __len__(self):
        return len(self.masks)

    def __getitem__(self, index):
        return self.images[index], self.masks[index]


class PropertyTest(unittest.TestCase):
    def test_image_properties(self):
        image = torch.full((3, 4, 4), -1.0)  # black after un-normalizing
        image[:, :, 2:] = 1.0  # white right half
        mask = torch.ones(4, 4, dtype=torch.long)
        mask[:, 2:] = 0
        mask[0, 0] = 2
        props = viz.image_properties(image, mask)
        self.assertAlmostEqual(props["pet_share"], 8 / 16)
        self.assertAlmostEqual(props["border_share"], 1 / 16)
        self.assertAlmostEqual(props["pet_background_contrast"], 3 ** 0.5, places=6)

    def test_contrast_undefined_without_both_classes(self):
        props = viz.image_properties(torch.zeros(3, 2, 2), torch.zeros(2, 2, dtype=torch.long))
        self.assertIsNone(props["pet_background_contrast"])


class ScoringTest(unittest.TestCase):
    def test_per_image_scores_and_pooled_matrix(self):
        dataset = FakeValDataset()
        models = {"e1_unet_ce": ConstantModel(1), "e4_unet_wce_dice": ConstantModel(0)}
        rows, pooled = viz.score_images(models, dataset, "cpu", batch_size=4)
        self.assertEqual([row["validation_position"] for row in rows], list(range(6)))
        # Image 0: half background, half pet; constant background => bg IoU 0.5, pet IoU 0.
        self.assertAlmostEqual(rows[0]["e1_unet_ce_background_iou"], 0.5)
        self.assertEqual(rows[0]["e1_unet_ce_foreground_iou"], 0.0)
        self.assertIsNone(rows[0]["e1_unet_ce_border_iou"])
        self.assertAlmostEqual(rows[0]["e1_unet_ce_miou"], 0.25)
        expected = confusion_matrix(torch.ones_like(dataset.masks), dataset.masks)
        self.assertTrue(torch.equal(pooled["e1_unet_ce"], expected))

    def test_check_pooled(self):
        matrix = torch.tensor([[5, 1, 0], [0, 4, 0], [0, 0, 2]])
        miou = iou_from_confusion(matrix)["miou"]
        report = viz.check_pooled({"m": matrix}, {"m": miou})
        self.assertAlmostEqual(report["m"]["recomputed_miou"], miou)
        viz.check_pooled({"m": matrix}, {"m": None})  # nothing recorded: no check
        with self.assertRaises(ValueError):
            viz.check_pooled({"m": matrix}, {"m": miou + 0.01})

    def test_border_change_cases(self):
        rows = [
            {"validation_position": 0, "a_border_iou": 0.5, "b_border_iou": 0.9},
            {"validation_position": 1, "a_border_iou": 0.5, "b_border_iou": 0.1},
            {"validation_position": 2, "a_border_iou": 0.5, "b_border_iou": 0.6},
            {"validation_position": 3, "a_border_iou": None, "b_border_iou": 0.9},
            {"validation_position": 4, "a_border_iou": 0.5, "b_border_iou": 0.3},
        ]
        gains, losses = viz.border_change_cases(rows, "a", "b", 2)
        self.assertEqual(gains, [0, 2])
        self.assertEqual(losses, [1, 4])

    def test_e0_report_cases_load(self):
        cases = viz.load_e0_cases(viz.REPO_ROOT / viz.E0_CASES)
        self.assertEqual([case["panel"] for case in cases], list("ABCDEF"))
        self.assertEqual(cases[3]["image_id"], "newfoundland_11")


class EndToEndTest(unittest.TestCase):
    def test_main_writes_scores_and_figures(self):
        experiments = ["e1_unet_ce", "e2_unet_ce_dice", "e3_unet_wce", "e4_unet_wce_dice"]
        split = viz.REPO_ROOT / "configs/train_val_split_clean.csv"
        metadata = {
            "split_sha256": viz.sha256(split),
            "source_sha256": {name: viz.sha256(viz.REPO_ROOT / name) for name in PROVENANCE_FILES},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for experiment in experiments:
                config = {"experiment": experiment, "mode": "full", "seed": 42, "model": "unet",
                          "base_channels": 2, "depth": 1, "bilinear": False, "image_size": 16}
                run = root / "runs" / experiment / "full_seed42"
                run.mkdir(parents=True)
                viz.save_json(run / "run.json", {"config": config, "metadata": metadata,
                                                 "status": "completed", "best_epoch": 3})
                torch.save({"config": config, "metadata": metadata, "epoch": 3,
                            "model_state_dict": build_model(config).state_dict()}, run / "best.pt")
            e0 = root / "e0"
            e0.mkdir()
            viz.save_json(e0 / "run.json", {"config": {"seed": 42, "image_size": 16},
                                            "best_epoch": 2})
            torch.save({"epoch": 2, "model_state_dict": build_model({}).state_dict()},
                       e0 / "best.pt")
            output = root / "out"
            options = ["--runs-root", str(root / "runs"), "--e0-run-dir", str(e0),
                       "--positions", "0", "1", "2", "--changed-count", "2",
                       "--device", "cpu", "--output-dir", str(output)]
            with patch.object(viz, "PetSegmentationDataset", return_value=FakeValDataset()):
                viz.main(options)
                with self.assertRaises(FileExistsError):
                    viz.main(options)
            with (output / "per_image_scores.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            cases = json.loads((output / "cases.json").read_text())
            for name in ("fixed_cases.png", "changed_cases.png"):
                self.assertGreater((output / name).stat().st_size, 10_000)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[2]["image_id"], "breed_2")
        self.assertEqual(rows[2]["breed"], "breed")
        for name in ["e0", *experiments]:
            self.assertIn(f"{name}_border_iou", rows[0])
        self.assertEqual(list(cases["models"]), ["e0", *experiments])
        self.assertEqual(len(cases["border_change"]["gains"]), 2)
        self.assertEqual(cases["split"], "validation")


if __name__ == "__main__":
    unittest.main()

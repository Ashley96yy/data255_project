"""Use only synthetic inputs to test one-pass scoring and the CLI."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import evaluate_test as evaluation
from scripts.evaluate_blur_robustness import PROVENANCE_FILES
from src.models import build_model


class CountingIdentity(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_samples = []

    def forward(self, images):
        assert not self.training and torch.is_inference_mode_enabled()
        self.forward_samples.append(len(images))
        return images


class TestEvaluation(unittest.TestCase):
    def test_two_confusions_from_one_pass_including_short_batch(self):
        targets = torch.tensor([[[0, 1]], [[2, 0]], [[1, 2]]])
        predictions = torch.tensor([[[0, 1]], [[0, 1]], [[1, 2]]])
        logits = torch.nn.functional.one_hot(predictions, 3).permute(0, 3, 1, 2).float()
        dataset = evaluation.TaggedTestDataset(TensorDataset(logits, targets), {1})
        model = CountingIdentity()

        batches, results = evaluation.evaluate_cohorts(model, DataLoader(dataset, batch_size=2), "cpu")

        self.assertEqual(batches, 2)
        self.assertEqual(model.forward_samples, [2, 1])
        full = results[evaluation.OFFICIAL]
        filtered = results[evaluation.FILTERED]
        self.assertEqual((full["samples"], full["pixels"]), (3, 6))
        self.assertEqual((filtered["samples"], filtered["pixels"]), (2, 4))
        self.assertEqual(full["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertEqual(filtered["confusion_matrix"], [[1, 0, 0], [0, 2, 0], [0, 0, 1]])
        self.assertAlmostEqual(full["miou"], (1 / 3 + 2 / 3 + 1 / 2) / 3)
        self.assertAlmostEqual(full["border_dice"], 2 / 3)
        self.assertEqual(filtered["miou"], 1.0)

    def test_manifest_rejects_stale_filename_duplicate_and_split(self):
        path = evaluation.REPO_ROOT / "configs/test_overlap_exclusions.json"
        manifest = evaluation.load_json(path)
        names = [f"synthetic_{i}.jpg" for i in range(evaluation.OFFICIAL_SAMPLES)]
        for entry in manifest["exclusions"]:
            names[entry["test_index"]] = entry["filename"]
        split_hash = manifest["train_val_split_sha256"]
        self.assertEqual(len(evaluation.validate_exclusions(manifest, names, split_hash)), 23)
        with self.assertRaisesRegex(ValueError, "different train/validation split"):
            evaluation.validate_exclusions(manifest, names, "wrong-sha")
        first = manifest["exclusions"][0]
        with self.assertRaisesRegex(ValueError, "expected"):
            evaluation.validate_exclusions(
                manifest, [f"wrong_{name}" if name == first["filename"] else name for name in names],
                split_hash,
            )
        manifest["exclusions"].append(first.copy())
        with self.assertRaisesRegex(ValueError, "duplicate official test index"):
            evaluation.validate_exclusions(manifest, names, split_hash)

    def test_cli_preflight_and_synthetic_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "oxford-iiit-pet"
            (dataset / "images").mkdir(parents=True)
            (dataset / "annotations/trimaps").mkdir(parents=True)
            names = ["a", "b", "c"]
            (dataset / "annotations/test.txt").write_text(
                "".join(f"{name} 1 1 1\n" for name in names), encoding="utf-8"
            )
            for i, name in enumerate(names):
                Image.new("RGB", (8, 8), (i * 80, 0, 0)).save(dataset / f"images/{name}.jpg")
                Image.new("L", (8, 8), i + 1).save(dataset / f"annotations/trimaps/{name}.png")
            config = {
                "experiment": "e1_unet_ce", "mode": "full", "seed": 42,
                "model": "unet", "base_channels": 2, "depth": 1,
                "bilinear": False, "image_size": 8,
            }
            split = evaluation.REPO_ROOT / "configs/train_val_split_clean.csv"
            metadata = {
                "split_sha256": evaluation.sha256(split),
                "source_sha256": {
                    name: evaluation.sha256(evaluation.REPO_ROOT / name) for name in PROVENANCE_FILES
                },
            }
            run = root / "runs/full_seed42"
            run.mkdir(parents=True)
            evaluation.save_json(run / "run.json", {
                "config": config, "metadata": metadata, "status": "completed", "best_epoch": 1,
            })
            torch.save({
                "config": config, "metadata": metadata, "epoch": 1,
                "model_state_dict": build_model(config).state_dict(),
            }, run / "best.pt")
            manifest = root / "exclusions.json"
            evaluation.save_json(manifest, {
                "dataset": "Oxford-IIIT Pet", "official_split": "test",
                "official_samples": 3, "retained_samples": 2,
                "train_val_split_sha256": metadata["split_sha256"],
                "exclusions": [{"test_index": 1, "filename": "b.jpg", "overlaps": "train"}],
            })
            output = root / "metrics"
            options = [
                "--runs-root", str(run.parent), "--data-root", str(root),
                "--exclusions", str(manifest), "--output-dir", str(output),
                "--experiments", "e1_unet_ce", "--seeds", "42", "--device", "cpu",
                "--batch-size", "2",
            ]
            with patch.multiple(evaluation, OFFICIAL_SAMPLES=3, OVERLAP_COUNTS={"train": 1}):
                with patch.object(evaluation, "PetSegmentationDataset") as loader:
                    evaluation.main(["--check-only", *options])
                    loader.assert_not_called()
                    self.assertFalse(output.exists())
                evaluation.main(["--run-test", *options])
                with self.assertRaises(FileExistsError):
                    evaluation.main(["--run-test", *options])
            result = json.loads((output / "test_evaluation.json").read_text())
            self.assertEqual(result["cohort_samples_per_checkpoint"], {
                evaluation.OFFICIAL: 3, evaluation.FILTERED: 2,
            })
            self.assertEqual([row["forward_batches"] for row in result["per_run"]], [2, 2])
            self.assertEqual([row["pixels"] for row in result["per_run"]], [192, 128])
            self.assertTrue(all(row["miou_std"] is None for row in result["aggregate"]))
            self.assertEqual(result["checkpoints"][0]["checkpoint_sha256"], evaluation.sha256(run / "best.pt"))
            for name in ("per_run_metrics.csv", "aggregate_metrics.csv"):
                with (output / name).open(newline="") as stream:
                    self.assertEqual({row["cohort"] for row in csv.DictReader(stream)}, {
                        evaluation.OFFICIAL, evaluation.FILTERED,
                    })



class CheckpointProvenanceTest(unittest.TestCase):
    """best.pt keeps the absolute training path; run.json was published with a relative one."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.weights = Path(self.directory.name) / "class_weights.json"
        self.weights.write_text('{"source_split": "train"}', encoding="utf-8")
        self.config = {
            "experiment": "e3_unet_wce", "seed": 42, "model": "unet",
            "loss": {"name": "wce", "class_weights_path": "configs/class_weights.json",
                     "class_weight_scheme": "median_frequency"},
        }
        self.metadata = {"class_weights_sha256": evaluation.sha256(self.weights)}
        self.item = {"record": {"config": self.config, "metadata": self.metadata, "best_epoch": 30}}

    def tearDown(self):
        self.directory.cleanup()

    def checkpoint(self, weights_path, **changes):
        config = json.loads(json.dumps(self.config))
        config["loss"]["class_weights_path"] = weights_path
        return {"config": config, "metadata": dict(self.metadata), "epoch": 30, **changes}

    def test_absolute_training_paths_match_published_relative_path(self):
        for path in (
            r"C:\Users\member\data255_project\configs\class_weights.json",
            "/home/member/data255_project/configs/class_weights.json",
            "configs/class_weights.json",
        ):
            self.assertEqual(
                evaluation.checkpoint_issues(self.item, self.checkpoint(path), self.weights), [], path
            )

    def test_real_differences_are_still_reported(self):
        cases = {
            "config": self.checkpoint(r"C:\x\other_weights.json"),
            "epoch": self.checkpoint(r"C:\x\class_weights.json", epoch=29),
            "metadata": self.checkpoint(r"C:\x\class_weights.json", metadata={"other": 1}),
        }
        for expected, checkpoint in cases.items():
            issues = evaluation.checkpoint_issues(self.item, checkpoint, self.weights)
            self.assertTrue(any(expected in issue for issue in issues), (expected, issues))

    def test_changed_weights_file_is_reported(self):
        self.weights.write_text('{"source_split": "train", "edited": true}', encoding="utf-8")
        issues = evaluation.checkpoint_issues(
            self.item, self.checkpoint("configs/class_weights.json"), self.weights
        )
        self.assertEqual(len(issues), 1)
        self.assertIn("class weights changed", issues[0])

    def test_unweighted_runs_do_not_need_weights(self):
        item = {"record": {"config": {"loss": {"name": "ce"}}, "metadata": {}, "best_epoch": 1}}
        checkpoint = {"config": {"loss": {"name": "ce"}}, "metadata": {}, "epoch": 1}
        self.assertEqual(
            evaluation.checkpoint_issues(item, checkpoint, self.weights.with_name("missing.json")), []
        )


if __name__ == "__main__":
    unittest.main()

"""Score the official test set and its overlap-filtered cohort in one pass per checkpoint."""

import argparse
from collections import Counter
from importlib.metadata import version
import os
from pathlib import Path, PureWindowsPath
import platform
from statistics import mean, stdev

import torch
from torch.utils.data import DataLoader, Dataset

from scripts.evaluate_blur_robustness import (
    DEFAULT_EXPERIMENTS, DEFAULT_SEEDS, REPO_ROOT, discover_runs,
    load_checkpoint_model, load_json, provenance_issues, resolve, sha256, write_csv,
)
from src.dataset import PetSegmentationDataset
from src.metrics import CLASS_NAMES, confusion_matrix, dice_from_confusion, iou_from_confusion
from src.training import save_json


OFFICIAL_SAMPLES = 3669
# Guard against a stale manifest: must change together with
# configs/test_overlap_exclusions.json.
OVERLAP_COUNTS = {"train": 16, "val": 7}
OFFICIAL = "official_full"
FILTERED = "overlap_filtered"
METRICS = ("miou", "macro_dice") + tuple(
    f"{name}_{metric}" for metric in ("iou", "dice") for name in CLASS_NAMES
)


def comparable_config(config):
    """Training config with the class-weights path reduced to its file name.

    ``scripts/train.py`` stored an absolute, machine-specific weights path in
    ``best.pt``; the published ``run.json`` files use the repository-relative
    path. The file contents are checked separately by SHA-256.
    """
    config = dict(config or {})
    loss = dict(config.get("loss") or {})
    if loss.get("class_weights_path"):
        loss["class_weights_path"] = PureWindowsPath(str(loss["class_weights_path"])).name
        config["loss"] = loss
    return config


def checkpoint_issues(item, checkpoint, weights_path):
    """Differences between a checkpoint and its run record, ignoring path spelling."""
    record = item["record"]
    issues = []
    if comparable_config(checkpoint.get("config")) != comparable_config(record["config"]):
        issues.append("checkpoint config does not match run.json")
    if checkpoint.get("metadata") != record["metadata"]:
        issues.append("checkpoint metadata does not match run.json")
    if checkpoint.get("epoch") != record.get("best_epoch"):
        issues.append(
            f"checkpoint epoch {checkpoint.get('epoch')!r} != best_epoch {record.get('best_epoch')!r}"
        )
    recorded = record["metadata"].get("class_weights_sha256")
    if (record["config"].get("loss") or {}).get("class_weights_path"):
        if recorded is None:
            issues.append("weighted loss run has no recorded class_weights_sha256")
        elif recorded != sha256(weights_path):
            issues.append(f"class weights changed since training: {weights_path}")
    return issues


def validate_exclusions(manifest, filenames, split_hash):
    """Verify both the official row index and the image filename for each exclusion."""
    if len(filenames) != OFFICIAL_SAMPLES or len(set(filenames)) != OFFICIAL_SAMPLES:
        raise ValueError(f"Expected {OFFICIAL_SAMPLES} distinct official test filenames.")
    if (
        manifest["dataset"] != "Oxford-IIIT Pet"
        or manifest["official_split"] != "test"
        or manifest["official_samples"] != OFFICIAL_SAMPLES
        or manifest["retained_samples"] != OFFICIAL_SAMPLES - sum(OVERLAP_COUNTS.values())
    ):
        raise ValueError("Exclusion manifest does not describe the fixed test cohorts.")
    if manifest["train_val_split_sha256"] != split_hash:
        raise ValueError("Exclusions were audited against a different train/validation split.")

    indices = set()
    for entry in manifest["exclusions"]:
        index = entry["test_index"]
        if type(index) is not int or not 0 <= index < len(filenames) or index in indices:
            raise ValueError(f"Invalid or duplicate official test index: {index!r}.")
        if entry["filename"] != filenames[index]:
            raise ValueError(f"Test index {index} is {filenames[index]}, expected {entry['filename']}.")
        indices.add(index)
    if Counter(row["overlaps"] for row in manifest["exclusions"]) != OVERLAP_COUNTS:
        raise ValueError(f"Expected overlap counts {OVERLAP_COUNTS}.")
    return indices


class TaggedTestDataset(Dataset):
    """Attach cohort membership to each sample in the existing official loader."""

    def __init__(self, dataset, excluded_indices):
        self.dataset = dataset
        self.excluded_indices = excluded_indices

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask = self.dataset[index]
        return image, mask, index in self.excluded_indices


def scores(matrix, samples):
    iou = iou_from_confusion(matrix)
    dice = dice_from_confusion(matrix)
    return {
        "samples": samples,
        "pixels": int(matrix.sum()),
        "confusion_matrix": matrix.tolist(),
        "miou": iou["miou"],
        "macro_dice": dice["macro_dice"],
        **dict(zip((f"{name}_iou" for name in CLASS_NAMES), iou["per_class_iou"])),
        **dict(zip((f"{name}_dice" for name in CLASS_NAMES), dice["per_class_dice"])),
    }


def evaluate_cohorts(model, loader, device):
    """Perform one forward per batch, then route predictions into disjoint counts."""
    model.eval()
    n_classes = len(CLASS_NAMES)
    kept_matrix = torch.zeros(n_classes, n_classes, dtype=torch.int64)
    excluded_matrix = torch.zeros_like(kept_matrix)
    seen = kept = batches = 0
    with torch.inference_mode():
        for images, masks, excluded in loader:
            logits = model(images.to(device))
            if logits.shape != (masks.shape[0], n_classes, *masks.shape[1:]):
                raise ValueError("Model logits and segmentation masks have incompatible shapes.")
            predictions = logits.argmax(dim=1).cpu()
            for selector, matrix in ((~excluded, kept_matrix), (excluded, excluded_matrix)):
                if selector.any():
                    matrix += confusion_matrix(predictions[selector], masks[selector], n_classes)
            seen += masks.shape[0]
            kept += int((~excluded).sum())
            batches += 1
    if not 0 < kept < seen:
        raise ValueError("Inference must cover both retained and excluded samples.")
    return batches, {
        OFFICIAL: scores(kept_matrix + excluded_matrix, seen),
        FILTERED: scores(kept_matrix, kept),
    }


def aggregate_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["cohort"]), []).append(row)
    result = []
    for (experiment, cohort), group in sorted(groups.items()):
        aggregate = {
            "experiment": experiment, "cohort": cohort,
            "samples_per_seed": group[0]["samples"], "n_seeds": len(group),
            "seeds": sorted(row["seed"] for row in group),
        }
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            aggregate[f"{metric}_mean"] = mean(values) if values else None
            aggregate[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        result.append(aggregate)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Check metadata and paths only.")
    mode.add_argument("--run-test", action="store_true", help="Explicitly enable test inference.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--experiments", nargs="+", choices=DEFAULT_EXPERIMENTS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("DATA255_DATA_ROOT", REPO_ROOT / "data")),
    )
    parser.add_argument("--split-csv", type=Path, default=Path("configs/train_val_split_clean.csv"))
    parser.add_argument(
        "--exclusions", type=Path, default=Path("configs/test_overlap_exclusions.json")
    )
    parser.add_argument(
        "--class-weights", type=Path, default=Path("configs/class_weights.json"),
        help="Weights file whose SHA-256 must match E3/E4 training metadata.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.run_test and args.output_dir is None:
        parser.error("--output-dir is required with --run-test")
    if len(set(args.experiments)) != len(args.experiments) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Experiments and seeds must be unique")
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Batch size must be positive and num-workers non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    data_root = resolve(args.data_root)
    output_dir = resolve(args.output_dir) if args.output_dir else None
    if args.run_test and output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    split_path = resolve(args.split_csv)
    split_hash = sha256(split_path)
    manifest_path = resolve(args.exclusions)
    manifest = load_json(manifest_path)
    test_index = data_root / "oxford-iiit-pet/annotations/test.txt"
    filenames = [
        f"{line.split()[0]}.jpg"
        for line in test_index.read_text(encoding="utf-8").splitlines()
    ]
    excluded = validate_exclusions(manifest, filenames, split_hash)
    runs, coverage = discover_runs(args.runs_root, None, args.experiments, args.seeds)
    if coverage["missing_runs"] or coverage["missing_checkpoints"]:
        raise FileNotFoundError(
            f"Missing runs: {coverage['missing_runs']}; "
            f"missing checkpoints: {coverage['missing_checkpoints']}"
        )
    weights_path = resolve(args.class_weights)
    for item in runs:
        issues = provenance_issues(item, split_path)
        checkpoint = torch.load(item["checkpoint_path"], map_location="cpu", weights_only=True)
        issues += checkpoint_issues(item, checkpoint, weights_path)
        del checkpoint
        if issues:
            raise ValueError(f"{item['run_dir']}: " + "; ".join(issues))
    sizes = {item["record"]["config"]["image_size"] for item in runs}
    if len(sizes) != 1:
        raise ValueError("Checkpoint runs must use the same input image size.")
    image_size = sizes.pop()
    cohort_counts = {OFFICIAL: len(filenames), FILTERED: len(filenames) - len(excluded)}
    print(
        f"Preflight: {len(runs)} checkpoint(s); "
        f"official={cohort_counts[OFFICIAL]}, overlap-filtered={cohort_counts[FILTERED]}.",
        flush=True,
    )
    if args.check_only:
        return

    device = torch.device(args.device)
    dataset = PetSegmentationDataset(data_root, split="test", image_size=image_size)
    actual_filenames = [Path(dataset.dataset._images[i]).name for i in dataset.indices]
    if actual_filenames != filenames:
        raise ValueError("Dataset loader image order does not match the official test index.")
    loader = DataLoader(
        TaggedTestDataset(dataset, excluded), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
    )
    rows = []
    checkpoint_records = []
    for item in runs:
        model, checkpoint = load_checkpoint_model(item, device)
        record = item["record"]
        issues = checkpoint_issues(item, checkpoint, weights_path)
        if issues:
            raise ValueError(f"{item['run_path']}: " + "; ".join(issues))
        provenance = {
            "experiment": item["experiment"], "seed": item["seed"],
            "selected_epoch": checkpoint["epoch"],
            "checkpoint_path": str(item["checkpoint_path"]),
            "checkpoint_sha256": sha256(item["checkpoint_path"]),
            "run_json_path": str(item["run_path"]),
        }
        checkpoint_records.append({
            **provenance, "training_config": record["config"], "training_metadata": record["metadata"],
        })
        del checkpoint
        batches, cohorts = evaluate_cohorts(model, loader, device)
        for cohort, metrics in cohorts.items():
            count = cohort_counts[cohort]
            if metrics["samples"] != count or metrics["pixels"] != count * image_size**2:
                raise ValueError(f"Inference produced incomplete sample/pixel counts for {cohort}.")
            rows.append({**provenance, "cohort": cohort, "forward_batches": batches, **metrics})
        del model
        print(f"Scored {item['experiment']} seed={item['seed']} in {batches} batches.", flush=True)

    aggregate = aggregate_rows(rows)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "per_run_metrics.csv", rows)
    write_csv(output_dir / "aggregate_metrics.csv", aggregate)
    save_json(output_dir / "test_evaluation.json", {
        "schema_version": 1,
        "dataset": "Oxford-IIIT Pet",
        "evaluation_split": "test",
        "cohort_samples_per_checkpoint": cohort_counts,
        "class_order": CLASS_NAMES,
        "confusion_matrix_orientation": "rows=true classes, columns=predicted classes",
        "image_size": image_size,
        "split_csv_sha256": split_hash,
        "official_test_index_sha256": sha256(test_index),
        "exclusions_path": str(manifest_path),
        "exclusions_sha256": sha256(manifest_path),
        "exclusion_manifest": manifest,
        "environment": {
            "device": str(device), "python": platform.python_version(),
            "torch": str(torch.__version__), "torchvision": version("torchvision"),
            "pillow": version("Pillow"), "batch_size": args.batch_size,
        },
        "checkpoints": checkpoint_records,
        "per_run": rows,
        "aggregate": aggregate,
    })
    print(f"Saved both test cohorts to {output_dir}", flush=True)


if __name__ == "__main__":
    main()

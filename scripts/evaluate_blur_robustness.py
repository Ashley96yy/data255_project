"""Evaluate existing E1-E4 best.pt checkpoints on blurred validation RGB images.

This command never trains and never loads the test split.  It discovers the
12 full E1-E4 runs (seeds 42/43/44), verifies their recorded split/source
provenance, reloads each best checkpoint, and evaluates the same validation
images at fixed Gaussian sigma values measured in resized-input pixels.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.dataset import PetSegmentationDataset
from src.metrics import CLASS_NAMES
from src.models import build_model
from src.robustness import (
    GaussianBlurDataset,
    evaluate_segmentation,
    gaussian_kernel_size,
)
from src.training import save_json


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS = (
    "e1_unet_ce",
    "e2_unet_ce_dice",
    "e3_unet_wce",
    "e4_unet_wce_dice",
)
DEFAULT_SEEDS = (42, 43, 44)
PROVENANCE_FILES = (
    "src/dataset.py",
    "src/metrics.py",
    "src/training.py",
    "src/losses/__init__.py",
    "src/models/__init__.py",
    "src/models/small_fcn.py",
    "src/models/unet.py",
)
METRIC_NAMES = ("miou", "foreground_iou", "background_iou", "border_iou")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def discover_runs(runs_root, run_dirs, experiments, seeds):
    """Find exactly one completed full run for each requested experiment/seed."""
    candidates = []
    if run_dirs:
        candidates = [resolve(path) for path in run_dirs]
    else:
        root = resolve(runs_root)
        if root.is_dir():
            candidates = [path.parent for path in root.rglob("run.json")]

    selected = {}
    ignored = []
    for run_dir in sorted(set(candidates)):
        run_path = run_dir / "run.json"
        if not run_path.is_file():
            ignored.append({"run_dir": str(run_dir), "reason": "missing run.json"})
            continue
        record = load_json(run_path)
        config = record.get("config", {})
        key = (config.get("experiment"), config.get("seed"))
        if key[0] not in experiments or key[1] not in seeds:
            continue
        if record.get("status") != "completed" or config.get("mode") != "full":
            ignored.append({"run_dir": str(run_dir), "reason": "not a completed full run"})
            continue
        if key in selected:
            raise ValueError(
                f"Multiple runs found for {key}: {selected[key]['run_dir']} and {run_dir}. "
                "Pass explicit --run-dir values to disambiguate."
            )
        selected[key] = {
            "experiment": key[0],
            "seed": key[1],
            "run_dir": run_dir,
            "run_path": run_path,
            "checkpoint_path": run_dir / "best.pt",
            "summary_path": run_dir / "summary.json",
            "record": record,
        }

    expected = [(experiment, seed) for experiment in experiments for seed in seeds]
    missing_runs = [key for key in expected if key not in selected]
    missing_checkpoints = [
        key for key in expected
        if key in selected and not selected[key]["checkpoint_path"].is_file()
    ]
    return [selected[key] for key in expected if key in selected], {
        "expected": [{"experiment": exp, "seed": seed} for exp, seed in expected],
        "found_runs": [
            {
                "experiment": item["experiment"],
                "seed": item["seed"],
                "run_dir": str(item["run_dir"]),
                "checkpoint_exists": item["checkpoint_path"].is_file(),
                "summary_exists": item["summary_path"].is_file(),
            }
            for item in (selected[key] for key in expected if key in selected)
        ],
        "missing_runs": [{"experiment": exp, "seed": seed} for exp, seed in missing_runs],
        "missing_checkpoints": [
            {"experiment": exp, "seed": seed} for exp, seed in missing_checkpoints
        ],
        "ignored": ignored,
    }


def provenance_issues(item, split_path):
    metadata = item["record"].get("metadata", {})
    issues = []
    recorded_split = metadata.get("split_sha256")
    actual_split = sha256(split_path)
    if recorded_split != actual_split:
        issues.append(
            f"split SHA mismatch: run={recorded_split!r}, current={actual_split!r}"
        )

    recorded_sources = metadata.get("source_sha256", {})
    for name in PROVENANCE_FILES:
        current_path = REPO_ROOT / name
        recorded = recorded_sources.get(name)
        current = sha256(current_path)
        if recorded != current:
            issues.append(f"source SHA mismatch for {name}: run={recorded!r}, current={current!r}")
    return issues


def load_checkpoint_model(item, device):
    try:
        checkpoint = torch.load(item["checkpoint_path"], map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch before weights_only was added.
        checkpoint = torch.load(item["checkpoint_path"], map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint structure: {item['checkpoint_path']}")

    run_config = item["record"]["config"]
    checkpoint_config = checkpoint.get("config", {})
    comparable = ("model", "base_channels", "depth", "bilinear", "seed", "image_size")
    mismatches = [
        name for name in comparable
        if checkpoint_config.get(name) != run_config.get(name)
    ]
    if mismatches:
        raise ValueError(
            f"Checkpoint/run config mismatch for {item['checkpoint_path']}: {mismatches}"
        )
    if checkpoint.get("epoch") != item["record"].get("best_epoch"):
        raise ValueError(
            f"Checkpoint epoch {checkpoint.get('epoch')!r} does not match run.json best_epoch "
            f"{item['record'].get('best_epoch')!r}: {item['checkpoint_path']}"
        )
    model = build_model(run_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device), checkpoint


def flat_metrics(result):
    per_class = dict(zip(CLASS_NAMES, result["per_class_iou"]))
    return {
        "miou": result["miou"],
        **{f"{name}_iou": per_class[name] for name in CLASS_NAMES},
    }


def add_clean_drops(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["experiment"], row["seed"]), []).append(row)
    for key, group in grouped.items():
        clean = [row for row in group if row["sigma_pixels"] == 0]
        if len(clean) != 1:
            raise ValueError(f"Expected exactly one sigma=0 row for {key}.")
        for row in group:
            for metric in METRIC_NAMES:
                current = row[metric]
                baseline = clean[0][metric]
                row[f"{metric}_drop_from_clean"] = (
                    baseline - current
                    if baseline is not None and current is not None else None
                )


def aggregate_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["experiment"], row["sigma_pixels"]), []).append(row)
    aggregate = []
    for (experiment, sigma), group in sorted(groups.items()):
        output = {
            "experiment": experiment,
            "sigma_pixels": sigma,
            "kernel_size": gaussian_kernel_size(sigma),
            "n_seeds": len(group),
            "seeds": sorted(row["seed"] for row in group),
        }
        for metric in METRIC_NAMES:
            values = [row[metric] for row in group if row[metric] is not None]
            drops = [
                row[f"{metric}_drop_from_clean"] for row in group
                if row[f"{metric}_drop_from_clean"] is not None
            ]
            output[f"{metric}_mean"] = statistics.mean(values) if values else None
            output[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
            output[f"{metric}_drop_mean"] = statistics.mean(drops) if drops else None
            output[f"{metric}_drop_std"] = statistics.stdev(drops) if len(drops) > 1 else None
        aggregate.append(output)
    return aggregate


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty CSV.")
    fieldnames = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, separators=(",", ":"))
                if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            })


def plot_aggregate(rows, path):
    labels = {
        "miou": "mIoU",
        "foreground_iou": "Foreground IoU",
        "background_iou": "Background IoU",
        "border_iou": "Border IoU",
    }
    experiments = list(dict.fromkeys(row["experiment"] for row in rows))
    figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for axis, metric in zip(axes.flat, METRIC_NAMES):
        for experiment in experiments:
            selected = sorted(
                (row for row in rows if row["experiment"] == experiment),
                key=lambda row: row["sigma_pixels"],
            )
            x = [row["sigma_pixels"] for row in selected]
            y = [row[f"{metric}_mean"] for row in selected]
            std = [row[f"{metric}_std"] or 0.0 for row in selected]
            axis.plot(x, y, marker="o", label=experiment)
            axis.fill_between(
                x,
                [mean - spread for mean, spread in zip(y, std)],
                [mean + spread for mean, spread in zip(y, std)],
                alpha=0.15,
            )
        axis.set_title(labels[metric])
        axis.set_ylabel("IoU")
        axis.grid(alpha=0.25)
        # Auto y-limits per panel: differences of a few points would look
        # flat on a shared 0-1 axis.
        axis.margins(y=0.15)
    for axis in axes[-1]:
        axis.set_xlabel("Gaussian blur sigma (pixels at resized model input)")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=2)
    figure.suptitle("Validation Gaussian Blur Robustness (mean +/- sample std over seeds)")
    figure.tight_layout(rect=(0, 0.07, 1, 0.96))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs-root", type=Path, default=Path("results/windows_4090_full"),
        help="Root containing run.json and best.pt files.",
    )
    parser.add_argument(
        "--run-dir", type=Path, action="append",
        help="Explicit run directory; repeat 12 times to bypass recursive discovery.",
    )
    parser.add_argument("--experiments", nargs="+", default=list(DEFAULT_EXPERIMENTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 1.0, 2.0])
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("DATA255_DATA_ROOT", REPO_ROOT / "data")),
    )
    parser.add_argument(
        "--split-csv", type=Path, default=Path("configs/train_val_split_clean.csv")
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--clean-consistency-tolerance", type=float, default=1e-6,
        help="Maximum absolute difference from the saved clean validation summary.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Permit fewer than the requested experiment/seed checkpoints.",
    )
    parser.add_argument(
        "--allow-provenance-mismatch", action="store_true",
        help="Continue despite recorded split/source SHA mismatches (not recommended).",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="Audit run/checkpoint coverage and provenance without loading data or models.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if len(set(args.sigmas)) != len(args.sigmas) or 0.0 not in args.sigmas:
        raise ValueError("--sigmas must be unique and include clean sigma 0.")
    for sigma in args.sigmas:
        gaussian_kernel_size(sigma)
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers non-negative.")
    if args.clean_consistency_tolerance < 0 or not math.isfinite(
        args.clean_consistency_tolerance
    ):
        raise ValueError("clean-consistency-tolerance must be finite and non-negative.")

    split_path = resolve(args.split_csv)
    runs, coverage = discover_runs(
        args.runs_root, args.run_dir, tuple(args.experiments), tuple(args.seeds)
    )
    coverage["split_path"] = str(split_path.resolve())
    coverage["split_sha256"] = sha256(split_path)
    coverage["provenance_issues"] = []
    for item in runs:
        issues = provenance_issues(item, split_path)
        if issues:
            coverage["provenance_issues"].append({
                "experiment": item["experiment"], "seed": item["seed"], "issues": issues,
            })

    print(json.dumps(coverage, indent=2))
    incomplete = coverage["missing_runs"] or coverage["missing_checkpoints"]
    if args.check_only:
        if incomplete and not args.allow_incomplete:
            raise SystemExit(2)
        if coverage["provenance_issues"] and not args.allow_provenance_mismatch:
            raise SystemExit(3)
        return
    if incomplete and not args.allow_incomplete:
        raise FileNotFoundError(
            "Requested run coverage is incomplete. Restore every original best.pt or use "
            "--allow-incomplete for a deliberate partial diagnostic."
        )
    if coverage["provenance_issues"] and not args.allow_provenance_mismatch:
        raise ValueError("Provenance mismatch detected; see the audit printed above.")
    runnable = [item for item in runs if item["checkpoint_path"].is_file()]
    if not runnable:
        raise FileNotFoundError("No requested best.pt checkpoints are available.")
    if not (args.data_root / "oxford-iiit-pet/images").is_dir():
        raise FileNotFoundError(
            f"No Oxford-IIIT Pet data under {args.data_root}. Point --data-root (or "
            "DATA255_DATA_ROOT) to the existing training data; this evaluator never downloads."
        )

    first_size = runnable[0]["record"]["config"]["image_size"]
    if any(item["record"]["config"]["image_size"] != first_size for item in runnable):
        raise ValueError("All evaluated runs must use the same image_size.")
    validation = PetSegmentationDataset(
        args.data_root, split="val", split_csv=split_path,
        image_size=first_size, augment=False, download=False,
    )
    device = torch.device(args.device)
    rows = []
    for item in runnable:
        model, checkpoint = load_checkpoint_model(item, device)
        checkpoint_hash = sha256(item["checkpoint_path"])
        config = item["record"]["config"]
        if not item["summary_path"].is_file():
            raise FileNotFoundError(f"Training summary is missing: {item['summary_path']}")
        training_summary = load_json(item["summary_path"])
        for sigma in sorted(args.sigmas):
            loader = DataLoader(
                GaussianBlurDataset(validation, sigma),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=device.type == "cuda",
            )
            result = evaluate_segmentation(model, loader, device)
            metrics = flat_metrics(result)
            clean_reproduction_delta = None
            if sigma == 0:
                expected = {
                    "miou": training_summary["val_miou"],
                    **{
                        f"{name}_iou": training_summary["val_per_class_iou"][name]
                        for name in CLASS_NAMES
                    },
                }
                clean_reproduction_delta = {
                    name: abs(metrics[name] - expected[name]) for name in METRIC_NAMES
                }
                if max(clean_reproduction_delta.values()) > args.clean_consistency_tolerance:
                    raise ValueError(
                        f"Clean validation metrics do not reproduce {item['summary_path']} "
                        f"within tolerance {args.clean_consistency_tolerance}: "
                        f"{clean_reproduction_delta}"
                    )
            rows.append({
                "experiment": item["experiment"],
                "seed": item["seed"],
                "sigma_pixels": sigma,
                "kernel_size": gaussian_kernel_size(sigma),
                **metrics,
                "samples": result["samples"],
                "pixels": result["pixels"],
                "batches": result["batches"],
                "confusion_matrix": result["confusion_matrix"],
                "selected_epoch": checkpoint.get("epoch"),
                "checkpoint_path": str(item["checkpoint_path"].resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "run_json_path": str(item["run_path"].resolve()),
                "config_file": item["record"].get("metadata", {}).get("config_file"),
                "training_config": config,
                "training_summary_path": str(item["summary_path"].resolve()),
                "clean_reproduction_abs_delta": clean_reproduction_delta,
                "split_sha256": coverage["split_sha256"],
            })
            print(
                f"{item['experiment']} seed={item['seed']} sigma={sigma:g}: "
                f"mIoU={result['miou']:.6f} border={result['per_class_iou'][2]:.6f}",
                flush=True,
            )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    add_clean_drops(rows)
    aggregate = aggregate_rows(rows)
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    output_dir = resolve(args.output_dir or Path("results/blur_robustness") / stamp)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "per_run_metrics.csv", rows)
    write_csv(output_dir / "aggregate_metrics.csv", aggregate)
    plot_aggregate(aggregate, output_dir / "blur_robustness_curves.png")
    payload = {
        "schema_version": 1,
        "evaluation_split": "validation",
        "test_set_used": False,
        "model_selection_or_tuning_performed": False,
        "sigma_definition": (
            "Gaussian standard deviation in pixels after RGB resize to the model input size; "
            "kernel size = 2*ceil(3*sigma)+1, with sigma 0 an exact identity."
        ),
        "preprocessing_order": [
            f"resize RGB to {first_size}x{first_size} with bilinear interpolation",
            "convert RGB to float tensor in [0,1]",
            "apply fixed Gaussian blur to RGB only (mask unchanged)",
            "normalize RGB with mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]",
        ],
        "sigmas_pixels": sorted(args.sigmas),
        "coverage": coverage,
        "per_run": rows,
        "aggregate": aggregate,
    }
    save_json(output_dir / "blur_robustness.json", payload)
    print(f"Saved validation-only robustness outputs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()

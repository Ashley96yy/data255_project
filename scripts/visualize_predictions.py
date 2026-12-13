"""Compare E0-E4 validation predictions image by image, and draw case figures.

Validation split only: the test split is never loaded. The script

1. loads the selected E1-E4 ``best.pt`` checkpoints (one seed, default 42) and,
   optionally, the E0 checkpoint;
2. scores every validation image with every model in one pass and writes
   ``per_image_scores.csv`` (per-image mIoU and class IoUs per model, plus
   image properties used in the error analysis: pet share, border share, and
   pet/background colour contrast);
3. checks that the pooled per-image confusion matrices reproduce each run's
   recorded validation mIoU;
4. draws two figures with columns Input | Ground truth | E0 | E1 | E2 | E3 | E4:
   ``fixed_cases.png``   the six E0 report cases (panels A-F), by default;
   ``changed_cases.png`` the images whose border IoU changed most from E1 to E4.

Usage (from the repository root, on the machine with checkpoints and data):

    python -m scripts.visualize_predictions \\
        --runs-root results/windows_4090_full --data-root data \\
        --e0-run-dir results/e0_small_fcn/full_20261027T171436Z_9f44b7fa \\
        --seed 42 --device cuda --output-dir results/prediction_visualization

Without ``--e0-run-dir`` the E0 column is left out.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import torch
from torch.utils.data import DataLoader

from scripts.evaluate_blur_robustness import (
    DEFAULT_EXPERIMENTS, REPO_ROOT, discover_runs, load_checkpoint_model,
    load_json, provenance_issues, resolve, sha256,
)
from src.dataset import PetSegmentationDataset
from src.metrics import CLASS_NAMES, confusion_matrix, iou_from_confusion
from src.models import build_model
from src.training import save_json


LABELS = {
    "e0": "E0 FCN+CE",
    "e1_unet_ce": "E1 CE",
    "e2_unet_ce_dice": "E2 CE+Dice",
    "e3_unet_wce": "E3 WCE",
    "e4_unet_wce_dice": "E4 WCE+Dice",
}
# Same palette as results/e0_small_fcn/.../e0_validation_examples.png
CLASS_COLORS = ("#d55e00", "#196e82", "#bda3e5")
DISPLAY_NAMES = ("Foreground", "Background", "Ambiguous border")
E0_CASES = Path("results/e0_small_fcn/full_20261027T171436Z_9f44b7fa/e0_validation_example_scores.json")
# Allow up to 0.001 percentage points for cross-device validation reproduction.
MATCH_TOLERANCE = 1e-5


# ---------------------------------------------------------------- scoring

def image_properties(image, mask):
    """Pet share, border share, and RGB contrast for one normalized image."""
    rgb = (image * 0.5 + 0.5).clamp(0, 1)  # undo mean/std 0.5 normalization
    pixels = mask.numel()
    pet, background = mask == 0, mask == 1
    contrast = None
    if pet.any() and background.any():
        pet_mean = rgb[:, pet].mean(dim=1)
        background_mean = rgb[:, background].mean(dim=1)
        contrast = float(torch.linalg.vector_norm(pet_mean - background_mean))
    return {
        "pet_share": float(pet.sum()) / pixels,
        "border_share": float((mask == 2).sum()) / pixels,
        "pet_background_contrast": contrast,
    }


def score_images(models, dataset, device, batch_size=8, num_workers=0):
    """Return per-image rows and the pooled confusion matrix per model."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    n = len(CLASS_NAMES)
    pooled = {name: torch.zeros(n, n, dtype=torch.int64) for name in models}
    rows = []
    position = 0
    for model in models.values():
        model.eval()
    with torch.inference_mode():
        for images, masks in loader:
            predictions = {
                name: model(images.to(device)).argmax(dim=1).cpu()
                for name, model in models.items()
            }
            for i in range(masks.shape[0]):
                row = {"validation_position": position, **image_properties(images[i], masks[i])}
                for name, predicted in predictions.items():
                    matrix = confusion_matrix(predicted[i], masks[i], n)
                    pooled[name] += matrix
                    iou = iou_from_confusion(matrix)
                    row[f"{name}_miou"] = iou["miou"]
                    for class_name, value in zip(CLASS_NAMES, iou["per_class_iou"]):
                        row[f"{name}_{class_name}_iou"] = value
                rows.append(row)
                position += 1
    return rows, pooled


def predict(models, dataset, positions, device):
    """Images, masks and predictions for a few validation positions."""
    cases = []
    with torch.inference_mode():
        for position in positions:
            image, mask = dataset[position]
            batch = image.unsqueeze(0).to(device)
            cases.append({
                "position": position,
                "image": (image * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy(),
                "mask": mask.numpy(),
                "predictions": {
                    name: model(batch).argmax(dim=1)[0].cpu().numpy()
                    for name, model in models.items()
                },
            })
    return cases


# ---------------------------------------------------------------- selection

def border_change_cases(rows, first, last, count):
    """Positions with the largest border-IoU gain and loss from ``first`` to ``last``."""
    changes = []
    for row in rows:
        a, b = row.get(f"{first}_border_iou"), row.get(f"{last}_border_iou")
        if a is not None and b is not None:
            changes.append((b - a, row["validation_position"]))
    changes.sort()
    gains = [position for _, position in reversed(changes[-count:])]
    losses = [position for _, position in changes[:count]]
    return gains, losses


def load_e0_cases(path):
    record = load_json(path)
    return [
        {"position": case["validation_position"], "panel": case["panel"],
         "group": case["group"], "image_id": case["image_id"]}
        for case in record["cases"]
    ]


# ---------------------------------------------------------------- drawing

def fmt(value):
    return "n/a" if value is None else f"{100 * value:.1f}"


def draw_cases(cases, rows_by_position, model_names, titles, path, heading):
    colormap = ListedColormap(CLASS_COLORS)
    columns = 2 + len(model_names)
    figure, axes = plt.subplots(
        len(cases), columns, figsize=(2.05 * columns, 2.35 * len(cases) + 0.9),
        squeeze=False,
    )
    for row_axes, case, title in zip(axes, cases, titles):
        scores = rows_by_position[case["position"]]
        panels = [("Input", case["image"], None), ("Ground truth", case["mask"], None)]
        panels += [
            (LABELS.get(name, name), case["predictions"][name], name) for name in model_names
        ]
        for axis, (label, picture, name) in zip(row_axes, panels):
            if picture.ndim == 3:
                axis.imshow(picture)
            else:
                axis.imshow(picture, cmap=colormap, vmin=0, vmax=2, interpolation="nearest")
            if name is None:
                axis.set_title(label, fontsize=9)
            else:
                axis.set_title(
                    f"{label}\nmIoU {fmt(scores[f'{name}_miou'])} · "
                    f"border {fmt(scores[f'{name}_border_iou'])}",
                    fontsize=8,
                )
            axis.set_xticks([])
            axis.set_yticks([])
        row_axes[0].set_ylabel(title, fontsize=8.5, rotation=0, ha="right", va="center", labelpad=6)
    figure.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(CLASS_COLORS, DISPLAY_NAMES)],
        loc="lower center", ncol=3, frameon=False, fontsize=9,
    )
    figure.suptitle(heading, fontsize=12, x=0.02, ha="left")
    figure.tight_layout(rect=(0, 0.035, 1, 0.97))
    figure.savefig(path, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------- io

def write_rows(path, rows):
    fieldnames = list(rows[0])
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def check_pooled(pooled, expected):
    """Pooled per-image counts must reproduce each run's recorded validation mIoU."""
    report = {}
    for name, matrix in pooled.items():
        actual = iou_from_confusion(matrix)["miou"]
        recorded = expected.get(name)
        report[name] = {"recomputed_miou": actual, "recorded_miou": recorded}
        if recorded is not None and abs(actual - recorded) > MATCH_TOLERANCE:
            raise ValueError(
                f"{name}: recomputed validation mIoU {actual:.6f} does not match "
                f"recorded {recorded:.6f}; checkpoint, data, or code differ."
            )
    return report


def load_e0(run_dir, device):
    run_dir = resolve(run_dir)
    record = load_json(run_dir / "run.json")
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("epoch") != record.get("best_epoch"):
        raise ValueError(f"E0 checkpoint epoch does not match run.json in {run_dir}.")
    model = build_model(record["config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    metrics_path = run_dir / "validation_metrics.json"
    recorded = load_json(metrics_path)["miou"] if metrics_path.is_file() else record.get("best_val_miou")
    return model.to(device), recorded, {
        "run_dir": str(run_dir), "checkpoint_sha256": sha256(run_dir / "best.pt"),
        "selected_epoch": checkpoint["epoch"],
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, default=Path("results/windows_4090_full"))
    parser.add_argument("--experiments", nargs="+", default=list(DEFAULT_EXPERIMENTS),
                        choices=DEFAULT_EXPERIMENTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--e0-run-dir", type=Path)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("DATA255_DATA_ROOT", REPO_ROOT / "data")),
    )
    parser.add_argument("--split-csv", type=Path, default=Path("configs/train_val_split_clean.csv"))
    parser.add_argument("--positions", type=int, nargs="+",
                        help="Validation positions for fixed_cases.png (default: E0 panels A-F).")
    parser.add_argument("--changed-count", type=int, default=3,
                        help="Gains and losses each in changed_cases.png.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_dir = resolve(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    device = torch.device(args.device)
    split_path = resolve(args.split_csv)

    runs, coverage = discover_runs(args.runs_root, None, args.experiments, [args.seed])
    if coverage["missing_runs"] or coverage["missing_checkpoints"]:
        raise FileNotFoundError(
            f"Missing runs: {coverage['missing_runs']}; "
            f"missing checkpoints: {coverage['missing_checkpoints']}"
        )
    for item in runs:
        issues = provenance_issues(item, split_path)
        if issues:
            raise ValueError(f"{item['run_dir']}: " + "; ".join(issues))

    models, recorded, provenance = {}, {}, {}
    if args.e0_run_dir:
        models["e0"], recorded["e0"], provenance["e0"] = load_e0(args.e0_run_dir, device)
    for item in runs:
        model, checkpoint = load_checkpoint_model(item, device)
        name = item["experiment"]
        models[name] = model
        recorded[name] = item["record"].get("best_val_miou")
        provenance[name] = {
            "run_dir": str(item["run_dir"]), "seed": item["seed"],
            "selected_epoch": checkpoint["epoch"],
            "checkpoint_sha256": sha256(item["checkpoint_path"]),
        }
        del checkpoint

    image_sizes = {item["record"]["config"]["image_size"] for item in runs}
    if len(image_sizes) != 1:
        raise ValueError("All runs must use the same image size.")
    dataset = PetSegmentationDataset(
        resolve(args.data_root), split="val", split_csv=split_path,
        image_size=image_sizes.pop(), augment=False,
    )
    image_ids = [Path(dataset.dataset._images[i]).stem for i in dataset.indices]
    print(f"Scoring {len(dataset)} validation images with {list(models)} on {device} ...",
          flush=True)
    rows, pooled = score_images(models, dataset, device, args.batch_size, args.num_workers)
    for row in rows:
        row["image_id"] = image_ids[row["validation_position"]]
        row["breed"] = row["image_id"].rsplit("_", 1)[0]
    match = check_pooled(pooled, recorded)
    rows_by_position = {row["validation_position"]: row for row in rows}

    if args.positions:
        fixed = [{"position": p, "panel": str(i + 1), "group": "",
                  "image_id": image_ids[p]} for i, p in enumerate(args.positions)]
    else:
        fixed = load_e0_cases(resolve(E0_CASES))
        for case in fixed:
            if image_ids[case["position"]] != case["image_id"]:
                raise ValueError(
                    f"Validation position {case['position']} is {image_ids[case['position']]}, "
                    f"but the E0 figure used {case['image_id']}."
                )
    names = list(models)
    first, last = args.experiments[0], args.experiments[-1]
    gains, losses = border_change_cases(rows, first, last, args.changed_count)

    output_dir.mkdir(parents=True)
    write_rows(output_dir / "per_image_scores.csv", rows)
    draw_cases(
        predict(models, dataset, [c["position"] for c in fixed], device), rows_by_position,
        names,
        [f"{c['panel']} {c['group']}\n{c['image_id']}".strip() for c in fixed],
        output_dir / "fixed_cases.png",
        f"Validation predictions, seed {args.seed}: E0 report cases",
    )
    changed = gains + losses
    draw_cases(
        predict(models, dataset, changed, device), rows_by_position, names,
        [f"{'Gain' if p in gains else 'Loss'} {LABELS[first].split()[0]}→"
         f"{LABELS[last].split()[0]}\n{image_ids[p]}" for p in changed],
        output_dir / "changed_cases.png",
        f"Largest border-IoU changes from {LABELS[first]} to {LABELS[last]}, seed {args.seed}",
    )
    save_json(output_dir / "cases.json", {
        "split": "validation", "seed": args.seed, "models": provenance,
        "pooled_miou_check": match,
        "split_csv_sha256": sha256(split_path),
        "fixed_cases": fixed,
        "border_change": {"from": first, "to": last, "gains": gains, "losses": losses},
        "per_image_miou": "mean over classes present in target or prediction of that image",
        "pet_background_contrast": "Euclidean distance between mean pet and mean "
                                   "background RGB in [0, 1] at model input size",
    })
    print(f"Saved per_image_scores.csv, fixed_cases.png, changed_cases.png to {output_dir}",
          flush=True)


if __name__ == "__main__":
    main()

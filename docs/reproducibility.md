# DATA 255 reproducibility guide

The submission snapshot is based on commit `b466291` after PR #8. It includes
the training logs, validation examples, formal test results, and Gaussian
blur results. Run the commands below from the package root using the Python
environment set up in the [main README](../README.md#setup).

## Data and checkpoints

Follow the [dataset download instructions](../data/README.md). Set
`DATA_ROOT` to the directory containing `oxford-iiit-pet/`. The cleaned
train/validation manifest is [train_val_split_clean.csv](../configs/train_val_split_clean.csv).
The official test split is read from the dataset's annotations.

The [team checkpoint archive](https://drive.google.com/file/d/1xhwHrS9HfzfATlzLh3ES0gEiNlTwXNAC/view?usp=drive_link)
may require access from the owner. Extract it and set `RUNS_ROOT` to the
extracted `windows_4090_full` directory. Each of the 12 run directories should
have `best.pt`, `run.json`, `summary.json`, and `history.json`. The
[formal test manifest](../results/formal_test_mps/test_evaluation.json) records
the expected checkpoint SHA-256 values and selected epochs.

```bash
DATA_ROOT=data
RUNS_ROOT="$HOME/Downloads/results/windows_4090_full"
REPRO_DIR="$(mktemp -d)"
```

If the weights are unavailable, the [E1–E4 training instructions](../README.md#e1-e4-loss-comparison-setup)
and checked-in configs specify seeds 42, 43, and 44, a 30-epoch budget, and
selection by validation mIoU. See the [E0 notebook](../notebooks/e0_small_fcn.ipynb)
for the reference baseline. To evaluate the original checkpoints, keep the
packaged `configs/class_weights.json` because E3 and E4 are checked against
its recorded SHA-256. A retrained run produces a new checkpoint and may yield
different scores.

## Held-out test and comparison tables

The saved test outputs in [formal_test_mps](../results/formal_test_mps/) cover
E1–E4 and seeds 42, 43, and 44. PR #8 recorded MPS inference with batch size 2.
The evaluator scores the full official split (3,669 images) and a sensitivity
cohort (3,646 images) during the same inference pass for each checkpoint.
The [exclusion manifest](../configs/test_overlap_exclusions.json) records the
23 omitted images, and the [duplicate audit](../results/duplicate_audit/)
contains the candidate pairs and visual-review record used to define that
manifest. Use validation to make model-selection decisions.

The main results, differences from E1, and overlap sensitivity tables can all
be rebuilt directly from the saved test aggregates.

```bash
python -m scripts.summarize_test_results results/formal_test_mps \
  --output-dir "$REPRO_DIR/test_summary"
```

The following commands reproduce the evaluator settings. Use the preflight
for metadata and checkpoint checks. The second command runs held-out
inference with the already-selected checkpoints and frozen exclusion list.

```bash
python -m scripts.evaluate_test --check-only \
  --runs-root "$RUNS_ROOT" --data-root "$DATA_ROOT" \
  --experiments e1_unet_ce e2_unet_ce_dice e3_unet_wce e4_unet_wce_dice \
  --seeds 42 43 44

python -m scripts.evaluate_test --run-test \
  --runs-root "$RUNS_ROOT" --data-root "$DATA_ROOT" \
  --experiments e1_unet_ce e2_unet_ce_dice e3_unet_wce e4_unet_wce_dice \
  --seeds 42 43 44 --device mps --batch-size 2 \
  --output-dir "$REPRO_DIR/formal_test_mps"
```

## Validation figures and error analysis

The checked-in figures show E1–E4 at seed 42. The fixed gallery uses the
six cases originally selected for the E0 validation report. The gain/loss
gallery ranks cases by the E4 minus E1 change in per-image border IoU.

```bash
python -m scripts.visualize_predictions \
  --runs-root "$RUNS_ROOT" --data-root "$DATA_ROOT" \
  --seed 42 --device mps --batch-size 2 \
  --output-dir "$REPRO_DIR/prediction_visualization_mps"

python -m scripts.analyze_errors \
  results/prediction_visualization_mps/per_image_scores.csv \
  --output-dir "$REPRO_DIR/error_analysis"
```

The second command uses the saved scores and needs no dataset or checkpoints.
The subgroup values are means of per-image border IoU on validation. The
border-area and average-RGB-contrast groups are exploratory for seed 42.
The train-time and recomputed validation mIoUs are recorded in
[`cases.json`](../results/prediction_visualization_mps/cases.json).
The largest observed absolute difference is about 0.00036 percentage points.

## Gaussian blur results

[The saved robustness outputs](../results/blur_robustness/) contain 36
validation evaluations from 12 checkpoints at sigma 0, 1, and 2 pixels. Each
evaluation covers all 736 images in the cleaned validation split. Sigma refers
to pixels at 256 × 256 resolution. Blur is applied to RGB and the target masks
are unchanged. The CSV and JSON retain per-run scores and the variation across
seeds.

Regenerate the plot from the saved aggregates using the current plotting
function. The archived figure uses a common IoU scale. The current function
uses automatic limits for each panel.

```bash
python - "$REPRO_DIR/blur_robustness_curves.png" <<'PY'
import json
from pathlib import Path
import sys

from scripts.evaluate_blur_robustness import plot_aggregate

artifact = Path("results/blur_robustness/blur_robustness.json")
plot_aggregate(json.loads(artifact.read_text())["aggregate"], sys.argv[1])
PY
```

To rerun inference on Apple Silicon, use the archived settings. The tolerance
is an absolute IoU ratio. The largest observed sigma-zero discrepancy for any
recorded metric was about 0.00086 percentage points.

```bash
python -m scripts.evaluate_blur_robustness \
  --runs-root "$RUNS_ROOT" --data-root "$DATA_ROOT" \
  --sigmas 0 1 2 --seeds 42 43 44 --device mps --batch-size 8 \
  --clean-consistency-tolerance 0.0001 \
  --output-dir "$REPRO_DIR/blur_robustness"
```

## Cross-member reproduction

**Component and original result.** The E0 Dice reporting code and
`validation_metrics.json` were added by `carrovo` in
[PR #1](https://github.com/Ashley96yy/data255_project/pull/1) at commit
`86ea93c`. E0 used a Small FCN, seed 42, and the cleaned validation split.
The validation-selected checkpoint was epoch 19.

**Independent check.** Yuyao Ding (`Ashley96yy`) verified the reporting
component using the published training records and reported a byte-for-byte
match in the [PR #1 review](https://github.com/Ashley96yy/data255_project/pull/1#pullrequestreview-6031684143).
The commands below reproduce the check in a temporary directory.

```bash
E0_RUN=results/e0_small_fcn/full_20261027T171436Z_9f44b7fa
E0_CHECK="$(mktemp -d)"
cp "$E0_RUN/run.json" "$E0_RUN/history.json" "$E0_CHECK/"
python -m scripts.summarize_metrics "$E0_CHECK"
cmp "$E0_RUN/validation_metrics.json" "$E0_CHECK/validation_metrics.json"
shasum -a 256 "$E0_CHECK/validation_metrics.json"
```

The packaging recheck used Python 3.9.7 and PyTorch 2.8.0 on the Mac.
It reproduced epoch 19, validation mIoU **60.7613%**, and macro Dice
**73.6560%**. The regenerated JSON matched all recorded values and the
published SHA-256
`30f10998a9ed9523829fcbe2aadb111ede4a7337e0e3935a779ae9fcd49ab208`.
There were no scoring discrepancies or fixes. This check recomputes the
reported metrics from the saved validation confusion matrix.

## Attribution and AI assistance

The [Oxford-IIIT Pet dataset and trimaps](https://www.robots.ox.ac.uk/~vgg/data/pets/)
are from Parkhi et al. See the [dataset card](dataset_card.md) for licensing,
preprocessing, and intended use. Data access uses Torchvision's
`OxfordIIITPet`. The team implemented its U-Net based on
[Ronneberger, Fischer, and Brox](https://arxiv.org/abs/1505.04597).
The team-trained E0 and U-Net models were initialized from scratch.
PyTorch, NumPy, pandas, Pillow, Matplotlib, and ImageHash provide library
functionality.

For Yuyao Ding's work, ChatGPT supplied an initial dataset-loader example.
Codex assisted with checking repository behavior, debugging and verifying
evaluation workflows, preparing figures, and editing the submission guide.
Checks included loader shape and label tests, the saved-run provenance checks,
and regeneration of the filed metrics and tables. This documents assistance
visible in this package. The final report's disclosure should also cover any
additional material assistance used by team members.

# DATA255 U-Net Segmentation

Initial project scaffold for a reproducible DATA255 proposal on U-Net-based semantic segmentation using the Oxford-IIIT Pet dataset.

See the [reproducibility guide](docs/reproducibility.md) for the archived results,
the commands to regenerate the main tables and figures, and the cross-member
reproduction record.

## Project goal

Build and evaluate a U-Net segmentation baseline on pet images and trimap annotations. The planned evaluation includes region-level metrics (Dice and IoU) and boundary-focused error analysis. Research questions, hypotheses, and final experiment variants will be documented before model training begins.

## Repository structure

```text
.
├── configs/                 # Experiment configuration files
├── docs/                    # Proposal, literature matrix, and reports
├── notebooks/
│   └── data_audit.ipynb    # Dataset inspection and validation
├── results/                 # Generated metrics/figures (not tracked)
├── scripts/                 # Training and evaluation entry points
├── src/
│   ├── dataset.py           # Dataset loading and preprocessing
│   ├── losses/              # Segmentation loss implementations
│   ├── metrics.py           # Dice, IoU, and boundary metrics
│   └── models/              # U-Net and model variants
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Python 3.10 or newer is recommended. In a virtual environment or Google Colab runtime:

```bash
python -m pip install -r requirements.txt
```

The initial dependency list is intentionally unpinned until the baseline environment is validated. After validation, record the Python, PyTorch, Torchvision, CUDA, and package versions used for the experiments.

## Data policy

Do not commit datasets, downloaded archives, checkpoints, or model weights. Download the Oxford-IIIT Pet dataset directly in the execution environment and keep it under `data/`, which is ignored by Git.

The data audit should verify at minimum:

- dataset source and download method;
- sample counts and train/test split;
- image and trimap dimensions;
- trimap label meanings and pixel counts;
- image-mask alignment;
- missing, unreadable, or duplicate files;
- class imbalance and representative visual examples.

## Proposed workflow

1. Complete and commit the data audit notebook without embedding raw data.
2. Finalize the research question, hypotheses, split policy, preprocessing, and metrics.
3. Add a baseline configuration and a deterministic training script.
4. Train only on the training split; use validation data for model selection.
5. Evaluate once on the held-out test split and save aggregate and boundary-level metrics.
6. Document environment versions, random seeds, configuration, and limitations.

## Week 3 E0 reference baseline

`src/models/small_fcn.py` implements a lightweight fully convolutional network
for a three-class Cross-Entropy reference baseline:

```text
ConvBlock(3, 32) -> MaxPool -> ConvBlock(32, 64) -> MaxPool
-> ConvBlock(64, 128) -> 1x1 Conv(3 classes) -> bilinear upsampling
```

The output contains raw logits (no softmax) and has the same height and width
as the input. The model intentionally does not use U-Net skip connections.

Open `notebooks/e0_small_fcn.ipynb` for the complete experiment workflow:
cleaned train/validation DataLoaders, the visible model definition, forward/loss
checks, Adam training, validation IoU, best-checkpoint reload, and plots.

Run the notebook top to bottom with `RUN_MODE = "smoke"` first. This performs
one epoch of two training batches and two validation batches on real data.
For the full experiment, set `RUN_MODE = "full"` and restart/run all; the
initial configuration in `configs/e0_small_fcn.json` uses 20 epochs, seed 42,
batch size 8, and learning rate 0.001. These are starter settings, not tuned
results. The notebook has a setup cell for Colab; select a GPU runtime and set
`DOWNLOAD_DATA = True` there if needed.

The data root is detected under `data/` or `notebooks/data/`. Alternatively,
set `E0_DATA_ROOT` to a directory containing `oxford-iiit-pet/`. Both train and
validation use `configs/train_val_split_clean.csv`; the test split is reserved.
IoU uses the aggregate validation confusion matrix, includes background and
border, and excludes a class from the mean only when its union is zero.

Each run creates `results/e0_small_fcn/<mode>_<time>_<id>/` with `run.json`,
`history.json`, `best.pt`, `curves.png`, and `prediction.png`. The checkpoint
is selected by highest validation mIoU. Run metadata includes environment
versions, configuration, split/source hashes, Git state, and run mode. These
artifacts are ignored by Git. Download or persist the run directory before
ending a Colab session. Smoke results are pipeline checks, not formal baseline
scores.

Run the model smoke test from the repository root:

```bash
python -m unittest -v tests/test_small_fcn.py
```

The test uses a synthetic batch with shape `[8, 3, 256, 256]`, checks the
output shape, verifies that the logits and Cross-Entropy loss are finite, and
prints the trainable parameter count. It does not train the model or report an
experimental segmentation score.

Run all model, metric, and training checks with:

```bash
python -m unittest discover -s tests -v
```

## Reproducibility checklist

- Keep experiment parameters in `configs/`.
- Set and report random seeds.
- Record the exact environment after the first validated run.
- Save commands and configuration names with each result.
- Keep generated results and weights outside Git; commit only small summaries needed for the report.

## Validation Dice metrics

Compute per-class Dice and macro Dice from the saved validation confusion
matrix of the checkpoint already selected by validation mIoU:

```bash
python -m scripts.summarize_metrics results/e0_small_fcn/full_20261027T171436Z_9f44b7fa
```

This saves `validation_metrics.json` in the run directory without retraining
or evaluating the test set. Metrics use dataset-level pixel counts.
Classes absent from both targets and predictions are excluded from the
macro average.

For E0 at selected epoch 19, validation mIoU is 60.7613% and macro Dice
is 73.6560%. Foreground, background, and border Dice scores are
79.7332%, 89.6342%, and 51.6006%, respectively.

## E1-E4 loss comparison setup

`src/losses/` implements the four loss settings from the proposal. Every
setting is selected by the `loss` block of its config:

| Experiment | Config | `loss.name` |
|---|---|---|
| E1 U-Net + CE | `configs/e1_unet_ce.json` | `ce` |
| E2 U-Net + CE + Dice | `configs/e2_unet_ce_dice.json` | `ce_dice` |
| E3 U-Net + weighted CE | `configs/e3_unet_wce.json` | `wce` |
| E4 U-Net + weighted CE + Dice | `configs/e4_unet_wce_dice.json` | `wce_dice` |

```python
from src.losses import build_loss
criterion = build_loss(config["loss"])
history = fit(model, train_loader, val_loader, optimizer, device,
              config, output_dir, metadata, criterion=criterion)
```

`run_epoch` and `fit` default to plain Cross-Entropy, so the E0 notebook is
unchanged. Each epoch now also logs per-class/macro Dice and, for the combined
losses, the separate `loss_ce` and `loss_dice` terms. Dice loss is soft
multi-class Dice on softmax probabilities, pooled over the batch, averaged over
all three classes, with `smooth = 1`. `dice_weight` (default 1.0) and
`class_weight_scheme` should be tuned on validation only.

Class weights for E3/E4 are computed from the 2,937 **training** images only,
at 256 x 256 after nearest-neighbour mask resizing. Run this once on the
machine that has the data before E3/E4:

```bash
python -m scripts.compute_class_weights --data-root data
```

It writes `configs/class_weights.json` with pixel counts and two schemes:
`median_frequency` (default) and `inverse_frequency` (mean 1). Weighted losses
refuse a weights file whose `source_split` is not `train`.

## U-Net and command-line training

`src/models/unet.py` follows Ronneberger et al. (2015): 4 down-sampling stages,
64 base channels doubling to 1024, 2x2 transposed-convolution up-sampling and
concatenated skip connections. Two standard changes keep it consistent with
E0: "same" padding (logits have the input size, no cropping) and batch
normalization in every `ConvBlock`. With the default settings it has
31,037,763 trainable parameters. It is the team's own implementation of the
paper's architecture; no third-party code is copied. `build_model(config)`
selects `small_fcn` or `unet` from the config's `"model"` field.

`scripts/train.py` trains any config for one or more seeds without the
notebook. Check the pipeline on real data first, then run the full experiments:

```bash
python -m scripts.compute_class_weights --data-root data        # once, before E3/E4
python -m scripts.train configs/e1_unet_ce.json --mode smoke    # 1 epoch, 2+2 batches

for c in e1_unet_ce e2_unet_ce_dice e3_unet_wce e4_unet_wce_dice; do
    python -m scripts.train configs/$c.json --seeds 42 43 44 --num-workers 4
done
```

Each run writes `results/<config>/<mode>_seed<seed>_<time>_<id>/` with
`run.json`, `history.json`, `best.pt` (not tracked) and `summary.json`
(selected-epoch validation mIoU, per-class IoU/Dice, parameter count, and
seconds per epoch). Checkpoints are selected by validation mIoU; the test split
is never loaded during training. `--data-root` (or `DATA255_DATA_ROOT`) points
to the directory that contains `oxford-iiit-pet/`.

## Duplicate check

```bash
python -m scripts.check_duplicates --data-root data --save-grid
```

Hashes all 7,349 images (pHash + MD5) and writes candidate pairs within and
across train/val/test to `results/data_audit/duplicate_pairs.csv` and
`duplicate_summary.json` (default threshold: pHash distance <= 6 of 64 bits).
Candidates need visual review; the script does not change the split.

## Validation Gaussian blur robustness

Evaluate the already-selected E1-E4 `best.pt` checkpoints on the **validation
split only** at fixed Gaussian blur strengths. This command does not train,
select a model, tune sigma, or load the test split:

```bash
python -m scripts.evaluate_blur_robustness \
  --runs-root results/windows_4090_full \
  --data-root data \
  --sigmas 0 1 2 \
  --seeds 42 43 44 \
  --device cuda \
  --num-workers 4
```

Run a checkpoint/provenance audit without loading data first:

```bash
python -m scripts.evaluate_blur_robustness \
  --runs-root results/windows_4090_full \
  --check-only
```

Sigma is measured in pixels after the RGB image is resized to the 256 x 256
model input. The Gaussian kernel spans approximately +/-3 sigma (1, 7, and 13
pixels for sigma 0, 1, and 2); sigma 0 is an exact identity. The evaluator
explicitly reverses the training normalization, blurs only the RGB tensor in
the [0, 1] space, then reapplies mean/std 0.5 normalization. The segmentation
mask is never blurred or otherwise changed.

All 12 original checkpoint files must normally be present: E1-E4 x seeds
42/43/44. The evaluator verifies the saved split and source SHA-256 values,
loads each saved model state strictly, accumulates a dataset-level confusion
matrix, and requires the sigma-0 scores to reproduce the saved clean validation
summary (default absolute tolerance `1e-6`). It then writes:

- `blur_robustness.json` with preprocessing/provenance and per-run results;
- `per_run_metrics.csv` with mIoU, per-class IoU, clean drops, confusion
  matrices, training configs, checkpoint paths, and checkpoint SHA-256 values;
- `aggregate_metrics.csv` with mean and sample standard deviation over seeds;
- `blur_robustness_curves.png` comparing mIoU and all three class IoUs.

The submitted MPS results are included in `results/blur_robustness/`. Use the
[reproducibility guide](docs/reproducibility.md#gaussian-blur-results) for the
archived settings and for rebuilding the plot from the saved scores.

## Formal test evaluation

Freeze the checkpoint runs and overlap manifest before inspecting test scores.
The evaluator scores two cohorts in a single inference pass per checkpoint:
`official_full` (all 3,669 official test images) and `overlap_filtered`
(3,646 test images, excluding the 23 known overlaps).

E0 (Small FCN) is intentionally excluded from the test evaluation: it was
trained with a different architecture, epoch budget (20 vs. 30), seed count
(1 vs. 3) and GPU, so a test score would not be a fair comparison with E1-E4.
It is reported as a validation-only reference. This was decided before any
test evaluation was run. The independent
`configs/test_overlap_exclusions.json` manifest records official row indices,
filenames, and audit provenance. Training and validation split files are
read-only inputs.

Preflight checks the run records, checkpoint paths, split/source hashes, and
official test filenames. It also opens each `best.pt` and checks that its saved
config, metadata and epoch match `run.json`. The class-weights path is compared
by file name only, because `best.pt` stores the absolute training-machine path
and the published `run.json` stores `configs/class_weights.json`. For E3/E4, the
current `configs/class_weights.json` must match the recorded SHA-256. Preflight
does not open sample images or masks or run inference.
Replace the paths with the local dataset and checkpoint locations:

```text
python -m scripts.evaluate_test --check-only --runs-root PATH_TO_RUNS --data-root PATH_TO_DATA --experiments e1_unet_ce e2_unet_ce_dice e3_unet_wce e4_unet_wce_dice --seeds 42 43 44
```

When the team is ready for formal evaluation, use the frozen experiment and seed
list. Choose a new output directory and the desired device (`mps` on a compatible
Mac, `cuda` on the RTX machine, or `cpu`):

```text
python -m scripts.evaluate_test --run-test --runs-root PATH_TO_RUNS --data-root PATH_TO_DATA --experiments e1_unet_ce e2_unet_ce_dice e3_unet_wce e4_unet_wce_dice --seeds 42 43 44 --device mps --output-dir results/formal_test
```

The output contains `test_evaluation.json`, `per_run_metrics.csv`, and
`aggregate_metrics.csv`. Both cohorts include dataset-level confusion counts,
mIoU, macro Dice, and all class IoU/Dice scores in the per-run output. The
aggregate CSV gives the mean and sample standard deviation across seeds per
cohort. The JSON also records checkpoint hashes, training metadata, the
exclusion manifest, and cohort sizes.

## E0-E4 validation prediction figures

`scripts/visualize_predictions.py` compares the selected checkpoints image by
image on the **validation split only** (the test split is never loaded):

```bash
python -m scripts.visualize_predictions \
  --runs-root results/windows_4090_full --data-root data \
  --e0-run-dir results/e0_small_fcn/full_20261027T171436Z_9f44b7fa \
  --seed 42 --device cuda --output-dir results/prediction_visualization
```

It writes:

- `per_image_scores.csv`: per-image mIoU and class IoUs for every model, plus
  pet share, border share and pet/background RGB contrast for each image (the
  inputs for the contrast and thin-border error-analysis tests);
- `fixed_cases.png`: Input | Ground truth | E0 | E1 | E2 | E3 | E4 for the six
  E0 report cases (panels A-F), or for `--positions` if given;
- `changed_cases.png`: the images whose border IoU rose or fell most from E1
  to E4 (`--changed-count` of each);
- `cases.json`: checkpoint hashes, selected cases, and a check that the pooled
  per-image counts reproduce each run's recorded validation mIoU.

It needs the same `best.pt` files as the blur and test evaluators. Without
`--e0-run-dir` the E0 column is omitted. Colours match the E0 example figure.

"""Summarize exploratory validation subgroups from visualization CSV output."""

import argparse
from pathlib import Path

import pandas as pd


def summarize(frame):
    """Compare paired E1/E4 border IoUs in each validation subgroup."""
    rows = []
    for feature in ("pet_background_contrast", "border_share"):
        valid = frame.dropna(subset=[feature])
        if valid.empty:
            raise ValueError(f"No defined values for {feature}")
        threshold = float(valid[feature].median())
        groups = {
            "at_or_below_median": valid[feature] <= threshold,
            "above_median": valid[feature] > threshold,
        }
        for label, selected in groups.items():
            group = valid.loc[selected]
            paired = group.dropna(subset=["e1_unet_ce_border_iou", "e4_unet_wce_dice_border_iou"])
            delta = paired["e4_unet_wce_dice_border_iou"] - paired["e1_unet_ce_border_iou"]
            rows.append({
                "feature": feature,
                "group": label,
                "threshold": threshold,
                "n_images": len(group),
                "n_paired_scores": len(paired),
                "n_missing_feature": len(frame) - len(valid),
                "e1_mean_image_border_iou": paired["e1_unet_ce_border_iou"].mean(),
                "e4_mean_image_border_iou": paired["e4_unet_wce_dice_border_iou"].mean(),
                "mean_delta_pp": delta.mean() * 100,
                "improved": int((delta > 0).sum()),
                "worsened": int((delta < 0).sum()),
                "tied": int((delta == 0).sum()),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.input_csv)
    numeric = [
        "pet_background_contrast", "border_share",
        "e1_unet_ce_border_iou", "e4_unet_wce_dice_border_iou",
    ]
    required = {"validation_position", *numeric}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame["validation_position"].isna().any():
        raise ValueError("Expected nonempty rows with validation positions")
    if frame["validation_position"].duplicated().any():
        raise ValueError("Duplicate validation positions")
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        upper = 3 ** 0.5 if column == "pet_background_contrast" else 1.0
        values = frame[column].dropna()
        if ((values < 0) | (values > upper + 1e-6)).any():
            raise ValueError(f"Out-of-range values in {column}")
    summary = summarize(frame)
    ranked = frame.dropna(subset=["e1_unet_ce_border_iou", "e4_unet_wce_dice_border_iou"]).copy()
    ranked["border_delta_pp"] = (
        ranked["e4_unet_wce_dice_border_iou"] - ranked["e1_unet_ce_border_iou"]
    ) * 100
    ranked = ranked.sort_values(
        ["border_delta_pp", "validation_position"], kind="stable"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "subgroup_summary.csv", index=False)
    ranked.to_csv(args.output_dir / "ranked_cases.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved subgroup_summary.csv and ranked_cases.csv in {args.output_dir}")
    print("Exploratory validation analysis using per-image mean IoU.")
    print("Median border share measures area proportion, not contour thickness.")


if __name__ == "__main__":
    main()

"""Create report-ready tables from saved formal-test aggregates."""

import argparse
import ast
from pathlib import Path

import pandas as pd


EXPERIMENTS = [
    "e1_unet_ce",
    "e2_unet_ce_dice",
    "e3_unet_wce",
    "e4_unet_wce_dice",
]
COHORTS = ["official_full", "overlap_filtered"]
METRICS = [
    "miou",
    "macro_dice",
    "foreground_iou",
    "background_iou",
    "border_iou",
    "foreground_dice",
    "background_dice",
    "border_dice",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input_dir / "aggregate_metrics.csv")

    expected = {(e, c) for e in EXPERIMENTS for c in COHORTS}
    actual = set(zip(df["experiment"], df["cohort"]))

    if actual != expected or len(df) != len(expected):
        raise ValueError("Expected exactly four experiments and two cohorts.")

    for _, row in df.iterrows():
        if row["n_seeds"] != 3:
            raise ValueError("Expected three seeds per experiment and cohort.")
        if sorted(ast.literal_eval(row["seeds"])) != [42, 43, 44]:
            raise ValueError("Unexpected seed list.")
        expected_samples = 3669 if row["cohort"] == "official_full" else 3646
        if row["samples_per_seed"] != expected_samples:
            raise ValueError("Unexpected cohort size.")

    score_columns = [
        f"{metric}_{stat}"
        for metric in METRICS
        for stat in ("mean", "std")
    ]
    values = df[score_columns].apply(pd.to_numeric, errors="raise")
    if values.isna().any().any():
        raise ValueError("Missing metric values.")
    if ((values < 0) | (values > 1)).any().any():
        raise ValueError("Metrics must lie between zero and one.")

    main_table = df[
        ["experiment", "cohort", "samples_per_seed", "n_seeds", "seeds"]
    ].copy()
    for column in score_columns:
        main_table[f"{column}_pct"] = values[column] * 100

    comparison_rows = []
    for cohort in COHORTS:
        group = df[df["cohort"] == cohort].set_index("experiment")
        baseline = group.loc["e1_unet_ce"]
        for experiment in EXPERIMENTS[1:]:
            row = {"experiment": experiment, "cohort": cohort}
            for metric in METRICS:
                row[f"{metric}_delta_pp"] = (
                    group.loc[experiment, f"{metric}_mean"]
                    - baseline[f"{metric}_mean"]
                ) * 100
            comparison_rows.append(row)

    sensitivity_rows = []
    for experiment in EXPERIMENTS:
        group = df[df["experiment"] == experiment].set_index("cohort")
        row = {"experiment": experiment}
        for metric in METRICS:
            row[f"{metric}_filtered_minus_full_pp"] = (
                group.loc["overlap_filtered", f"{metric}_mean"]
                - group.loc["official_full", f"{metric}_mean"]
            ) * 100
        sensitivity_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    main_table.to_csv(
        args.output_dir / "main_results_percent.csv",
        index=False,
        float_format="%.6f",
    )
    pd.DataFrame(comparison_rows).to_csv(
        args.output_dir / "comparisons_vs_e1.csv",
        index=False,
        float_format="%.6f",
    )
    pd.DataFrame(sensitivity_rows).to_csv(
        args.output_dir / "overlap_sensitivity.csv",
        index=False,
        float_format="%.6f",
    )

    print("Validated 8 aggregate rows, 3 seeds, and both cohort sizes.")
    print(f"Saved three summary tables to {args.output_dir}")
    print("Percentage-point differences are differences of seed means.")
    print("Standard deviations describe variation across training seeds.")


if __name__ == "__main__":
    main()
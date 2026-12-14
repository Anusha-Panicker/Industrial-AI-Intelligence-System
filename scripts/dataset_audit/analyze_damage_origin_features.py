
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "interim"

FEATURE_FILE = DATA_DIR / "label_coverage" / "paderborn_labeled_features.csv"
OUTPUT_DIR = DATA_DIR / "damage_origin_eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["artificial", "lifetime_test"]

FEATURE_COLUMNS = [
    "mean",
    "standard_deviation",
    "variance",
    "rms",
    "maximum",
    "minimum",
    "peak_to_peak",
    "crest_factor",
    "skewness",
    "kurtosis",
    "shape_factor",
    "impulse_factor",
]


def main() -> None:
    df = pd.read_csv(FEATURE_FILE)

    df = df[df["damage_origin"].isin(TARGET_CLASSES)].copy()

    if df.empty:
        raise ValueError("No labelled feature records found.")

    print("\n=== DATASET ===")
    print(f"Feature records: {len(df)}")
    print(f"Bearings: {df['bearing_id'].nunique()}")
    print(f"Classes: {df['damage_origin'].value_counts().to_dict()}")

    for channel in sorted(df["channel_name"].unique()):
        channel_df = df[df["channel_name"] == channel]

        print(f"\n{'=' * 65}")
        print(f"CHANNEL: {channel}")
        print(f"{'=' * 65}")

        summary = (
            channel_df.groupby("damage_origin")[FEATURE_COLUMNS]
            .agg(["mean", "std", "median"])
            .round(4)
        )

        print("\n=== FEATURE DISTRIBUTIONS ===")
        print(summary.to_string())

        condition_summary = (
            channel_df.groupby(
                ["operating_condition", "damage_origin"]
            )[FEATURE_COLUMNS]
            .mean()
            .round(4)
        )

        print("\n=== FEATURE MEANS BY CONDITION AND CLASS ===")
        print(condition_summary.to_string())

        summary.to_csv(
            OUTPUT_DIR / f"{channel}_feature_summary.csv"
        )
        condition_summary.to_csv(
            OUTPUT_DIR / f"{channel}_condition_summary.csv"
        )

    print(f"\nReports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

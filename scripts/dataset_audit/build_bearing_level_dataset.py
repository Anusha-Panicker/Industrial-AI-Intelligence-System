
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "interim"

INPUT_FILE = (
    DATA_DIR
    / "label_coverage"
    / "paderborn_labeled_features.csv"
)

OUTPUT_DIR = DATA_DIR / "bearing_level"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

GROUP_COLUMNS = [
    "bearing_id",
    "health_status",
    "damage_origin",
    "operating_condition",
    "channel_name",
]


def main() -> None:
    df = pd.read_csv(INPUT_FILE)

    required_columns = set(GROUP_COLUMNS + FEATURE_COLUMNS)
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df[
        df["damage_origin"].isin(["artificial", "lifetime_test"])
    ].copy()

    if df.empty:
        raise ValueError("No labelled feature records available.")

    aggregated = (
        df.groupby(GROUP_COLUMNS, as_index=False)
        .agg(
            **{
                feature: (feature, "median")
                for feature in FEATURE_COLUMNS
            },
            accepted_window_count=("window_index", "count"),
            unique_recording_count=("recording_filename", "nunique"),
        )
    )

    if aggregated.duplicated(GROUP_COLUMNS).any():
        raise ValueError("Duplicate bearing-level groups detected.")

    if aggregated[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Aggregated features contain missing values.")

    print("\n=== BEARING-LEVEL DATASET ===")
    print(f"Rows: {len(aggregated)}")
    print(f"Bearings: {aggregated['bearing_id'].nunique()}")
    print(f"Damage-origin classes:")
    print(aggregated["damage_origin"].value_counts().to_string())

    print("\n=== CHANNEL COVERAGE ===")
    print(
        pd.crosstab(
            aggregated["damage_origin"],
            aggregated["channel_name"],
        ).to_string()
    )

    print("\n=== ACCEPTED WINDOWS PER GROUP ===")
    print(
        aggregated["accepted_window_count"]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n=== OPERATING-CONDITION COVERAGE ===")
    print(
        pd.crosstab(
            aggregated["operating_condition"],
            aggregated["damage_origin"],
        ).to_string()
    )

    output_file = OUTPUT_DIR / "paderborn_bearing_level_features.csv"
    aggregated.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file}")


if __name__ == "__main__":
    main()

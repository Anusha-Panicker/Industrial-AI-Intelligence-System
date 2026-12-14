
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "interim"

FEATURE_FILE = DATA_DIR / "paderborn_features.csv"
LABEL_FILE = DATA_DIR / "paderborn_bearing_labels.csv"

OUTPUT_DIR = DATA_DIR / "label_coverage"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(FEATURE_FILE)
    labels = pd.read_csv(LABEL_FILE)

    required_feature_columns = {
        "bearing_id",
        "operating_condition",
        "recording_filename",
        "channel_name",
        "window_index",
    }
    required_label_columns = {
        "bearing_id",
        "health_status",
        "damage_origin",
    }

    missing_features = required_feature_columns - set(features.columns)
    missing_labels = required_label_columns - set(labels.columns)

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {sorted(missing_features)}"
        )

    if missing_labels:
        raise ValueError(
            f"Missing label columns: {sorted(missing_labels)}"
        )

    return features, labels


def main() -> None:
    features, labels = load_datasets()

    if labels["bearing_id"].duplicated().any():
        raise ValueError("Bearing labels contain duplicate bearing IDs.")

    merged = features.merge(
        labels,
        on="bearing_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = merged[merged["_merge"] != "both"]

    if not unmatched.empty:
        raise ValueError(
            "Some feature records have no matching bearing label: "
            f"{unmatched['bearing_id'].unique().tolist()}"
        )

    merged = merged.drop(columns="_merge")

    print("\n=== DATASET OVERVIEW ===")
    print(f"Feature records: {len(features)}")
    print(f"Label records: {len(labels)}")
    print(f"Bearings in features: {features['bearing_id'].nunique()}")
    print(f"Bearings in labels: {labels['bearing_id'].nunique()}")
    print(f"Bearings represented after merge: {merged['bearing_id'].nunique()}")

    print("\n=== BEARING COUNTS BY HEALTH STATUS ===")
    bearing_health = (
        labels.groupby("health_status")["bearing_id"]
        .nunique()
        .rename("bearing_count")
        .reset_index()
    )
    print(bearing_health.to_string(index=False))

    print("\n=== FEATURE RECORDS BY HEALTH STATUS ===")
    feature_health = (
        merged.groupby("health_status")
        .agg(
            feature_records=("bearing_id", "size"),
            bearings=("bearing_id", "nunique"),
        )
        .reset_index()
    )
    print(feature_health.to_string(index=False))

    print("\n=== BEARING COUNTS BY DAMAGE ORIGIN ===")
    origin_bearings = (
        labels.groupby("damage_origin")["bearing_id"]
        .nunique()
        .rename("bearing_count")
        .reset_index()
    )
    print(origin_bearings.to_string(index=False))

    print("\n=== FEATURE RECORDS BY DAMAGE ORIGIN ===")
    origin_features = (
        merged.groupby("damage_origin")
        .agg(
            feature_records=("bearing_id", "size"),
            bearings=("bearing_id", "nunique"),
        )
        .reset_index()
    )
    print(origin_features.to_string(index=False))

    print("\n=== OPERATING CONDITIONS BY DAMAGE ORIGIN ===")
    condition_coverage = pd.crosstab(
        merged["damage_origin"],
        merged["operating_condition"],
    )
    print(condition_coverage.to_string())

    print("\n=== CHANNEL COVERAGE BY DAMAGE ORIGIN ===")
    channel_coverage = pd.crosstab(
        merged["damage_origin"],
        merged["channel_name"],
    )
    print(channel_coverage.to_string())

    print("\n=== FEATURE RECORDS PER BEARING ===")
    per_bearing = (
        merged.groupby(
            ["bearing_id", "health_status", "damage_origin"]
        )
        .agg(
            feature_records=("window_index", "size"),
            recordings=("recording_filename", "nunique"),
            operating_conditions=("operating_condition", "nunique"),
        )
        .reset_index()
    )

    print(per_bearing.to_string(index=False))

    merged.to_csv(
        OUTPUT_DIR / "paderborn_labeled_features.csv",
        index=False,
    )
    bearing_health.to_csv(
        OUTPUT_DIR / "bearing_health_coverage.csv",
        index=False,
    )
    origin_features.to_csv(
        OUTPUT_DIR / "damage_origin_feature_coverage.csv",
        index=False,
    )
    condition_coverage.to_csv(
        OUTPUT_DIR / "damage_origin_condition_coverage.csv",
    )
    per_bearing.to_csv(
        OUTPUT_DIR / "feature_records_per_bearing.csv",
        index=False,
    )

    print("\n=== OUTPUTS ===")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Labeled feature records exported successfully.")


if __name__ == "__main__":
    main()

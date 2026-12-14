
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"

FEATURE_FILE = INTERIM_ROOT / "paderborn_features.csv"

OUTPUT_DIR = INTERIM_ROOT / "feature_eda"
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
    "channel_name",
    "operating_condition",
]


def main() -> None:
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    df = pd.read_csv(FEATURE_FILE)

    print("=" * 70)
    print("PADERBORN FEATURE EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    print("\n1. Dataset dimensions")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\n2. Dataset coverage")
    print(f"Bearings: {df['bearing_id'].nunique()}")
    print(f"Recordings: {df['recording_filename'].nunique()}")
    print(f"Channels: {df['channel_name'].nunique()}")
    print(
        "Operating conditions:",
        df["operating_condition"].nunique(),
    )

    print("\n3. Overall feature statistics")

    statistics = df[FEATURE_COLUMNS].describe().T
    print(statistics.to_string())

    statistics.to_csv(
        OUTPUT_DIR / "overall_feature_statistics.csv"
    )

    print("\n4. Feature statistics by channel")

    channel_statistics = (
        df.groupby("channel_name")[FEATURE_COLUMNS]
        .agg(["mean", "std", "min", "median", "max"])
    )

    print(channel_statistics.to_string())

    channel_statistics.to_csv(
        OUTPUT_DIR / "feature_statistics_by_channel.csv"
    )

    print("\n5. Feature statistics by operating condition")

    condition_statistics = (
        df.groupby("operating_condition")[FEATURE_COLUMNS]
        .agg(["mean", "std", "min", "median", "max"])
    )

    print(condition_statistics.to_string())

    condition_statistics.to_csv(
        OUTPUT_DIR / "feature_statistics_by_condition.csv"
    )

    print("\n6. Feature statistics by channel and condition")

    grouped_statistics = (
        df.groupby(GROUP_COLUMNS)[FEATURE_COLUMNS]
        .mean()
    )

    print(grouped_statistics.to_string())

    grouped_statistics.to_csv(
        OUTPUT_DIR / "feature_means_by_channel_and_condition.csv"
    )

    print("\n7. Feature correlation")

    correlation = df[FEATURE_COLUMNS].corr(method="pearson")

    print(correlation.round(3).to_string())

    correlation.to_csv(
        OUTPUT_DIR / "feature_correlation_matrix.csv"
    )

    print("\n8. Constant or near-constant features")

    feature_std = df[FEATURE_COLUMNS].std()

    constant_features = feature_std[
        np.isclose(feature_std, 0.0)
    ].index.tolist()

    if constant_features:
        print(constant_features)
    else:
        print("No globally constant features detected.")

    print("\n9. Potential outliers using the IQR rule")

    outlier_summary = []

    for channel_name, group in df.groupby("channel_name"):
        for feature in FEATURE_COLUMNS:
            values = group[feature]

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = (
                (values < lower_bound)
                | (values > upper_bound)
            )

            outlier_summary.append(
                {
                    "channel_name": channel_name,
                    "feature": feature,
                    "outlier_count": int(outliers.sum()),
                    "outlier_percentage": (
                        float(outliers.mean() * 100)
                    ),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                }
            )

    outlier_df = pd.DataFrame(outlier_summary)

    print(
        outlier_df.sort_values(
            "outlier_percentage",
            ascending=False,
        ).head(20).to_string(index=False)
    )

    outlier_df.to_csv(
        OUTPUT_DIR / "feature_outlier_summary.csv",
        index=False,
    )

    print("\n10. Missing and non-finite values")

    print("Missing values:")
    print(df[FEATURE_COLUMNS].isna().sum().to_string())

    numeric_values = df[FEATURE_COLUMNS].to_numpy(dtype=float)

    print(
        "Non-finite values:",
        int((~np.isfinite(numeric_values)).sum()),
    )

    print("\nEDA outputs saved to:")
    print(OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("EDA COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()

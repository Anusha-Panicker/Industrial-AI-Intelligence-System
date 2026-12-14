
from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"

FEATURE_FILE = INTERIM_ROOT / "paderborn_features.csv"
REJECTED_FILE = INTERIM_ROOT / "paderborn_rejected_windows.csv"
ERROR_FILE = INTERIM_ROOT / "paderborn_processing_errors.csv"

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

IDENTITY_COLUMNS = [
    "bearing_id",
    "operating_condition",
    "recording_filename",
    "channel_name",
    "window_index",
]


def main() -> None:
    features = pd.read_csv(FEATURE_FILE)
    rejected = pd.read_csv(REJECTED_FILE)
    errors = pd.read_csv(ERROR_FILE)

    print("=" * 65)
    print("FEATURE DATASET VALIDATION")
    print("=" * 65)

    print(f"Feature records: {len(features)}")
    print(f"Rejected windows: {len(rejected)}")
    print(f"Processing errors: {len(errors)}")

    print("\n1. Missing values")

    print("Feature dataset:")
    print(features.isna().sum().to_string())

    print("\n2. Non-finite feature values")

    numeric_features = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    nonfinite_count = int((~np.isfinite(numeric_features)).sum())

    print(f"Non-finite feature values: {nonfinite_count}")

    print("\n3. Timing status")

    print(features["timing_status"].value_counts().to_string())

    print("\n4. Channel distribution")

    print(features["channel_name"].value_counts().to_string())

    print("\n5. Operating-condition distribution")

    print(
        features["operating_condition"]
        .value_counts()
        .to_string()
    )

    print("\n6. Recording coverage")

    print(
        "Unique bearings:",
        features["bearing_id"].nunique(),
    )

    print(
        "Unique recordings:",
        features["recording_filename"].nunique(),
    )

    print("\n7. Duplicate feature-record identities")

    duplicate_count = int(
        features.duplicated(subset=IDENTITY_COLUMNS).sum()
    )

    print(f"Duplicate records: {duplicate_count}")

    print("\n8. Windows per recording and channel")

    window_counts = (
        features.groupby(
            ["recording_filename", "channel_name"]
        )["window_index"]
        .nunique()
    )

    print(window_counts.describe().to_string())

    print("\n9. Rejected-window statuses")

    print(rejected["timing_status"].value_counts().to_string())

    print("\n10. Recording-level errors")

    if errors.empty:
        print("No recording-level errors.")
    else:
        print(errors.to_string(index=False))

    print("\n11. Validation assertions")

    assert len(features) > 0, "Feature dataset is empty."
    assert nonfinite_count == 0, "Non-finite feature values found."
    assert duplicate_count == 0, "Duplicate feature records found."
    assert features[IDENTITY_COLUMNS].notna().all().all()
    assert (features["timing_status"] == "valid_regular").all()

    print("Core validation checks PASSED.")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()



from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "interim"
LABEL_FILE = DATA_DIR / "paderborn_bearing_labels.csv"
FEATURE_FILE = DATA_DIR / "paderborn_features.csv"


def main() -> None:
    labels = pd.read_csv(LABEL_FILE)
    features = pd.read_csv(FEATURE_FILE)

    labelled = labels[
        labels["damage_origin"].isin(["artificial", "lifetime_test"])
    ].copy()

    labelled["bearing_prefix"] = labelled["bearing_id"].str.extract(
        r"^([A-Z]+)"
    )

    print("\n=== BEARING COUNTS BY DAMAGE ORIGIN ===")
    print(
        pd.crosstab(
            labelled["bearing_prefix"],
            labelled["damage_origin"],
            margins=True,
        ).to_string()
    )

    print("\n=== BEARING COUNTS BY OPERATING CONDITION ===")
    recording_conditions = (
        features[["bearing_id", "operating_condition"]]
        .drop_duplicates()
        .merge(
            labelled[["bearing_id", "damage_origin"]],
            on="bearing_id",
            how="inner",
            validate="many_to_one",
        )
    )

    condition_bearings = pd.crosstab(
        recording_conditions["operating_condition"],
        recording_conditions["damage_origin"],
        margins=True,
    )
    print(condition_bearings.to_string())

    print("\n=== BEARING COUNTS BY PREFIX AND CONDITION ===")
    prefix_condition = (
        recording_conditions.assign(
            bearing_prefix=recording_conditions["bearing_id"].str.extract(
                r"^([A-Z]+)"
            )
        )
        .groupby(
            ["bearing_prefix", "operating_condition", "damage_origin"]
        )["bearing_id"]
        .nunique()
        .unstack("damage_origin", fill_value=0)
    )
    print(prefix_condition.to_string())

    print("\n=== FEATURE RECORD COUNTS PER BEARING ===")
    records = (
        features.groupby("bearing_id")
        .size()
        .rename("feature_records")
        .reset_index()
        .merge(
            labelled[["bearing_id", "damage_origin"]],
            on="bearing_id",
            how="inner",
            validate="one_to_one",
        )
    )
    print(
        records.groupby("damage_origin")["feature_records"]
        .describe()
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    main()

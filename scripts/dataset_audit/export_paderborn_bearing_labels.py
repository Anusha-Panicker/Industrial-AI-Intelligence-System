
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LABEL_OUTPUT = PROJECT_ROOT / "data/interim/paderborn_bearing_labels.csv"
DAMAGE_OUTPUT = PROJECT_ROOT / "data/interim/paderborn_damage_records.csv"

# Each tuple represents one documented damage entry:
# (damage_mode, sub_mode, symptom, component, damage_method)

DAMAGE_PROFILES = {
    "KA01": [
        ("artificial", "n/a", "n/a", "OR", "EDM machining"),
    ],
    "KA03": [
        ("artificial", "n/a", "n/a", "OR", "electric engraver"),
    ],
    "KA04": [
        ("fatigue", "n/a", "Pitting", "OR", "lifetime test"),
    ],
    "KA05": [
        ("artificial", "n/a", "n/a", "OR", "electric engraver"),
    ],
    "KA06": [
        ("artificial", "n/a", "n/a", "OR", "electric engraver"),
    ],
    "KA07": [
        ("artificial", "n/a", "n/a", "OR", "drilled"),
    ],
    "KA08": [
        ("artificial", "n/a", "n/a", "AR", "drilled"),
    ],
    "KA09": [
        ("artificial", "n/a", "n/a", "OR", "drilled"),
    ],
    "KA15": [
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
    ],
    "KA16": [
        ("fatigue", "n/a", "Pitting", "OR", "lifetime test"),
        ("fatigue", "n/a", "Pitting", "OR", "lifetime test"),
    ],
    "KA22": [
        ("fatigue", "n/a", "Pitting", "OR", "lifetime test"),
    ],
    "KA30": [
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
    ],
    "KB23": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
        ("fatigue", "n/a", "Pitting", "OR", "lifetime test"),
    ],
    "KB24": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
    ],
    "KB27": [
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "IR",
            "lifetime test",
        ),
    ],
    "KI01": [
        ("artificial", "n/a", "n/a", "IR", "n/a"),
    ],
    "KI03": [
        ("artificial", "n/a", "n/a", "IR", "electric engraver"),
    ],
    "KI04": [
        ("fatigue", "fatigue below the surface", "Pitting", "IR", "lifetime test"),
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
    ],
    "KI05": [
        ("artificial", "n/a", "n/a", "IR", "electric engraver"),
    ],
    "KI07": [
        ("artificial", "n/a", "n/a", "IR", "electric engraver"),
    ],
    "KI08": [
        ("artificial", "n/a", "n/a", "IR", "electric engraver"),
    ],
    "KI14": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
        (
            "plastic deformation",
            "deformation by foreign objects",
            "particle-caused indentations",
            "OR",
            "lifetime test",
        ),
    ],
    "KI16": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
    ],
    "KI17": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
    ],
    "KI18": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
    ],
    "KI21": [
        ("fatigue", "n/a", "Pitting", "IR", "lifetime test"),
    ],
}

# All 32 bearing IDs represented in the supplied documentation.
ALL_BEARING_IDS = [
    "K001", "K002", "K003", "K004", "K005", "K006",
    "KA01", "KA03", "KA04", "KA05", "KA06", "KA07",
    "KA08", "KA09", "KA15", "KA16", "KA22", "KA30",
    "KB23", "KB24", "KB27",
    "KI01", "KI03", "KI04", "KI05", "KI07", "KI08",
    "KI14", "KI16", "KI17", "KI18", "KI21",
]


def build_bearing_labels() -> pd.DataFrame:
    records = []

    for bearing_id in ALL_BEARING_IDS:
        damages = DAMAGE_PROFILES.get(bearing_id, [])

        if not damages:
            health_status = "unknown"
            damage_origin = "unknown"
            label_confidence = "incomplete"
        else:
            health_status = "damaged"

            origins = {
                damage[0] for damage in damages
            }

            if origins == {"artificial"}:
                damage_origin = "artificial"
            elif origins == {"fatigue", "plastic deformation"}:
                damage_origin = "lifetime_test"
            elif origins == {"fatigue"}:
                damage_origin = "lifetime_test"
            elif origins == {"plastic deformation"}:
                damage_origin = "lifetime_test"
            else:
                damage_origin = "mixed"

            label_confidence = "explicit"

        records.append(
            {
                "bearing_id": bearing_id,
                "health_status": health_status,
                "damage_origin": damage_origin,
                "documented_damage_count": len(damages),
                "label_confidence": label_confidence,
                "source_document": f"{bearing_id}.pdf",
                "source_page": 2 if damages else 1,
            }
        )

    return pd.DataFrame(records)


def build_damage_records() -> pd.DataFrame:
    records = []

    for bearing_id, damages in DAMAGE_PROFILES.items():
        for index, damage in enumerate(damages, start=1):
            mode, sub_mode, symptom, component, method = damage

            records.append(
                {
                    "bearing_id": bearing_id,
                    "damage_number": index,
                    "damage_mode": mode,
                    "sub_mode": sub_mode,
                    "symptom": symptom,
                    "component": component,
                    "damage_method": method,
                    "source_document": f"{bearing_id}.pdf",
                    "source_page": 2,
                    "evidence_status": "manually_curated",
                }
            )

    return pd.DataFrame(records)


def validate_outputs(
    labels: pd.DataFrame,
    damages: pd.DataFrame,
) -> None:
    assert len(labels) == 32, "Expected 32 bearing labels."
    assert labels["bearing_id"].nunique() == 32

    assert len(damages) == 34, "Expected 34 damage records."

    assert not labels["bearing_id"].duplicated().any()

    assert not damages.duplicated(
        subset=["bearing_id", "damage_number"]
    ).any()

    damage_counts = damages.groupby("bearing_id").size()

    for _, row in labels.iterrows():
        expected = int(damage_counts.get(row["bearing_id"], 0))
        assert row["documented_damage_count"] == expected

    assert (labels["health_status"] == "damaged").sum() == 26
    assert (labels["health_status"] == "unknown").sum() == 6

    assert (damages["damage_mode"] == "artificial").sum() == 12

    lifetime_modes = {"fatigue", "plastic deformation"}
    assert damages["damage_mode"].isin(lifetime_modes).sum() == 22


def main() -> None:
    labels = build_bearing_labels()
    damages = build_damage_records()

    validate_outputs(labels, damages)

    LABEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    labels.to_csv(LABEL_OUTPUT, index=False)
    damages.to_csv(DAMAGE_OUTPUT, index=False)

    print("Paderborn bearing-label export completed.")
    print(f"Bearing records: {len(labels)}")
    print(f"Documented damaged bearings: {(labels['health_status'] == 'damaged').sum()}")
    print(f"Unknown health status: {(labels['health_status'] == 'unknown').sum()}")
    print(f"Damage records: {len(damages)}")
    print(f"Artificial damage entries: {(damages['damage_mode'] == 'artificial').sum()}")
    print(f"Lifetime-test damage entries: {damages['damage_mode'].isin({'fatigue', 'plastic deformation'}).sum()}")
    print(f"\nSaved: {LABEL_OUTPUT}")
    print(f"Saved: {DAMAGE_OUTPUT}")


if __name__ == "__main__":
    main()

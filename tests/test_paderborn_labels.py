
from scripts.dataset_audit.export_paderborn_bearing_labels import (
    build_bearing_labels,
    build_damage_records,
    validate_outputs,
)


def test_bearing_label_count():
    labels = build_bearing_labels()

    assert len(labels) == 32
    assert labels["bearing_id"].nunique() == 32


def test_unknown_bearings_are_not_marked_healthy():
    labels = build_bearing_labels()

    unknown = labels[labels["health_status"] == "unknown"]

    assert len(unknown) == 6
    assert set(unknown["bearing_id"]) == {
        "K001", "K002", "K003", "K004", "K005", "K006"
    }


def test_damage_record_count():
    damages = build_damage_records()

    assert len(damages) == 34


def test_multiple_damage_entries_are_preserved():
    damages = build_damage_records()

    kb23 = damages[damages["bearing_id"] == "KB23"]

    assert len(kb23) == 3
    assert list(kb23["damage_number"]) == [1, 2, 3]


def test_damage_origins_are_distinguished():
    damages = build_damage_records()

    assert (damages["damage_mode"] == "artificial").sum() == 12
    assert damages["damage_mode"].isin(
        {"fatigue", "plastic deformation"}
    ).sum() == 22


def test_validation_passes():
    labels = build_bearing_labels()
    damages = build_damage_records()

    validate_outputs(labels, damages)

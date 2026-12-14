
from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

from ml.features.dataset_builder import extract_recording_features
from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "paderborn" / "extracted"
INTERIM_ROOT = PROJECT_ROOT / "data" / "interim"

INVENTORY_FILE = INTERIM_ROOT / "paderborn_file_inventory.csv"
AUDIT_FILE = INTERIM_ROOT / "paderborn_complete_hostservice_audit.csv"

FEATURE_OUTPUT = INTERIM_ROOT / "paderborn_features.csv"
REJECTED_OUTPUT = INTERIM_ROOT / "paderborn_rejected_windows.csv"
ERROR_OUTPUT = INTERIM_ROOT / "paderborn_processing_errors.csv"

CHANNEL_NAMES = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
)

WINDOW_SECONDS = 1.0
STEP_SECONDS = 0.5


def read_csv_records(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    INTERIM_ROOT.mkdir(parents=True, exist_ok=True)

    inventory = read_csv_records(INVENTORY_FILE)
    audit = read_csv_records(AUDIT_FILE)

    audit_by_filename = {
        row["filename"]: row
        for row in audit
    }

    recordings = [
        row
        for row in inventory
        if row["Extension"].lower() == ".mat"
        and row["Name"].endswith("_1.mat")
    ]

    recordings.sort(key=lambda row: (row["Bearing_ID"], row["Name"]))

    feature_rows: list[dict[str, object]] = []
    rejected_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []

    print(f"Recordings selected: {len(recordings)}")

    for index, item in enumerate(recordings, start=1):
        filename = item["Name"]
        bearing_id = item["Bearing_ID"]
        mat_file = Path(item["FullName"])

        audit_record = audit_by_filename.get(filename)

        print(f"\n[{index}/{len(recordings)}] {bearing_id}: {filename}")

        if audit_record is None:
            error_rows.append(
                {
                    "bearing_id": bearing_id,
                    "filename": filename,
                    "condition": "",
                    "error_type": "missing_audit_record",
                    "error_message": "Recording is absent from the dataset audit.",
                }
            )
            continue

        if audit_record["parse_status"] != "success":
            error_rows.append(
                {
                    "bearing_id": bearing_id,
                    "filename": filename,
                    "condition": audit_record["condition"],
                    "error_type": audit_record["parse_status"],
                    "error_message": audit_record["parse_error"],
                }
            )
            continue

        if not mat_file.is_file():
            error_rows.append(
                {
                    "bearing_id": bearing_id,
                    "filename": filename,
                    "condition": audit_record["condition"],
                    "error_type": "missing_file",
                    "error_message": str(mat_file),
                }
            )
            continue

        condition = audit_record["condition"]

        try:
            recording = load_paderborn_recording(mat_file)

            result = extract_recording_features(
                recording,
                operating_condition=condition,
                channel_names=CHANNEL_NAMES,
                window_seconds=WINDOW_SECONDS,
                step_seconds=STEP_SECONDS,
            )

            for record in result.feature_records:
                row: dict[str, object] = {
                    "bearing_id": record.bearing_id,
                    "operating_condition": record.operating_condition,
                    "recording_filename": record.recording_filename,
                    "channel_name": record.channel_name,
                    "window_index": record.window.window_index,
                    "start_timestamp": record.window.start_timestamp,
                    "end_timestamp": record.window.end_timestamp,
                    "start_sample_index": record.window.start_sample_index,
                    "stop_sample_index": record.window.stop_sample_index,
                    "sample_count": record.window.sample_count,
                    "timing_status": record.window.timing_status,
                    "actual_duration_seconds": (
                        record.window.actual_duration_seconds
                    ),
                    "observed_sampling_rate_hz": (
                        record.window.observed_sampling_rate_hz
                    ),
                }

                row.update(asdict(record.window.features))
                feature_rows.append(row)

            for rejected in result.rejected_windows:
                rejected_rows.append(asdict(rejected))

            print(
                f"  Accepted: {len(result.feature_records)}"
                f" | Rejected: {len(result.rejected_windows)}"
            )

        except Exception as exc:
            error_rows.append(
                {
                    "bearing_id": bearing_id,
                    "filename": filename,
                    "condition": condition,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
            )

            print(f"  ERROR: {type(exc).__name__}: {exc}")

    feature_fields = [
        "bearing_id",
        "operating_condition",
        "recording_filename",
        "channel_name",
        "window_index",
        "start_timestamp",
        "end_timestamp",
        "start_sample_index",
        "stop_sample_index",
        "sample_count",
        "timing_status",
        "actual_duration_seconds",
        "observed_sampling_rate_hz",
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

    rejected_fields = [
        "bearing_id",
        "operating_condition",
        "recording_filename",
        "channel_name",
        "window_index",
        "timing_status",
        "reason",
    ]

    error_fields = [
        "bearing_id",
        "filename",
        "condition",
        "error_type",
        "error_message",
    ]

    write_csv(FEATURE_OUTPUT, feature_rows, feature_fields)
    write_csv(REJECTED_OUTPUT, rejected_rows, rejected_fields)
    write_csv(ERROR_OUTPUT, error_rows, error_fields)

    print("\n" + "=" * 65)
    print("BATCH FEATURE EXTRACTION SUMMARY")
    print("=" * 65)
    print(f"Recordings selected: {len(recordings)}")
    print(f"Feature records: {len(feature_rows)}")
    print(f"Rejected windows: {len(rejected_rows)}")
    print(f"Recording errors: {len(error_rows)}")
    print(f"\nFeature dataset: {FEATURE_OUTPUT}")
    print(f"Rejected windows: {REJECTED_OUTPUT}")
    print(f"Processing errors: {ERROR_OUTPUT}")


if __name__ == "__main__":
    main()


from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = PROJECT_ROOT / "data/raw/paderborn/extracted"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/interim/paderborn_hostservice_timing_audit.csv"
)

EXPECTED_CONDITIONS = {
    "N09_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N15_M07_F10",
}

RELATIVE_DEVIATION_THRESHOLD = 0.05

FILENAME_PATTERN = re.compile(
    r"(?P<condition>N\d+_M\d+_F\d+)_"
    r"(?P<bearing>[^_]+)_1$"
)


def find_consecutive_groups(indices: np.ndarray) -> list[np.ndarray]:
    """Split sorted indices into consecutive groups."""

    if indices.size == 0:
        return []

    split_positions = np.where(np.diff(indices) > 1)[0] + 1

    return list(np.split(indices, split_positions))


def audit_recording(path: Path) -> dict:
    """Calculate HostService timestamp statistics for one recording."""

    recording = load_paderborn_recording(path)

    axis = next(
        (
            axis
            for axis in recording.time_axes
            if axis.raster == "HostService"
        ),
        None,
    )

    if axis is None:
        raise ValueError("HostService time axis not found.")

    timestamps = np.asarray(axis.timestamps, dtype=float)

    if timestamps.size < 2:
        raise ValueError("Insufficient HostService timestamps.")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Non-finite timestamps detected.")

    intervals = np.diff(timestamps)

    if np.any(intervals <= 0):
        raise ValueError("Non-positive timestamp intervals detected.")

    median_interval = float(np.median(intervals))

    if median_interval <= 0:
        raise ValueError("Median interval must be positive.")

    relative_deviations = (
        np.abs(intervals - median_interval) / median_interval
    )

    irregular_indices = np.flatnonzero(
        relative_deviations > RELATIVE_DEVIATION_THRESHOLD
    )

    groups = find_consecutive_groups(irregular_indices)

    group_durations_ms = [
        float(
            (timestamps[group[-1] + 1] - timestamps[group[0]]) * 1000
        )
        for group in groups
    ]

    filename_match = FILENAME_PATTERN.fullmatch(path.stem)

    if filename_match is None:
        raise ValueError(f"Unexpected filename format: {path.name}")

    return {
        "bearing_id": filename_match.group("bearing"),
        "condition": filename_match.group("condition"),
        "filename": path.name,
        "samples": int(timestamps.size),
        "total_intervals": int(intervals.size),
        "duration_seconds": float(timestamps[-1] - timestamps[0]),
        "median_interval_us": median_interval * 1e6,
        "estimated_median_frequency_hz": 1 / median_interval,
        "mean_interval_us": float(np.mean(intervals) * 1e6),
        "irregular_intervals": int(irregular_indices.size),
        "irregular_percentage": (
            irregular_indices.size / intervals.size * 100
        ),
        "irregular_group_count": len(groups),
        "largest_group_count": max(
            (int(group.size) for group in groups),
            default=0,
        ),
        "largest_group_duration_ms": max(
            group_durations_ms,
            default=0.0,
        ),
        "first_irregular_time_seconds": (
            float(timestamps[irregular_indices[0]])
            if irregular_indices.size
            else None
        ),
        "status": "success",
        "error": "",
    }


def main() -> None:
    recording_paths = sorted(
        DATASET_ROOT.rglob("*_1.mat")
    )

    if not recording_paths:
        raise FileNotFoundError(
            f"No recording files found under {DATASET_ROOT}"
        )

    print(f"Discovered recordings: {len(recording_paths)}")

    bearing_ids = set()
    discovered_combinations = set()

    rows = []

    for index, path in enumerate(recording_paths, start=1):
        print(
            f"[{index}/{len(recording_paths)}] "
            f"Auditing {path.name}"
        )

        match = FILENAME_PATTERN.fullmatch(path.stem)

        if match is None:
            rows.append({
                "bearing_id": "",
                "condition": "",
                "filename": path.name,
                "status": "error",
                "error": "Unexpected filename format",
            })
            continue

        bearing_id = match.group("bearing")
        condition = match.group("condition")

        bearing_ids.add(bearing_id)
        discovered_combinations.add((bearing_id, condition))

        try:
            rows.append(audit_recording(path))

        except Exception as exc:
            rows.append({
                "bearing_id": bearing_id,
                "condition": condition,
                "filename": path.name,
                "status": "error",
                "error": str(exc),
            })

    expected_combinations = {
        (bearing, condition)
        for bearing in bearing_ids
        for condition in EXPECTED_CONDITIONS
    }

    missing_combinations = (
        expected_combinations - discovered_combinations
    )

    successful_rows = [
        row for row in rows
        if row.get("status") == "success"
    ]

    failed_rows = [
        row for row in rows
        if row.get("status") != "success"
    ]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = [
        "bearing_id",
        "condition",
        "filename",
        "samples",
        "total_intervals",
        "duration_seconds",
        "median_interval_us",
        "estimated_median_frequency_hz",
        "mean_interval_us",
        "irregular_intervals",
        "irregular_percentage",
        "irregular_group_count",
        "largest_group_count",
        "largest_group_duration_ms",
        "first_irregular_time_seconds",
        "status",
        "error",
    ]

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)

    condition_counts = Counter(
        row["condition"]
        for row in successful_rows
    )

    print("\n" + "=" * 75)
    print("DATASET-WIDE HOSTSERVICE TIMING AUDIT")
    print("=" * 75)

    print(f"Discovered recordings: {len(recording_paths)}")
    print(f"Unique bearing identities: {len(bearing_ids)}")
    print(f"Successful audits: {len(successful_rows)}")
    print(f"Failed audits: {len(failed_rows)}")
    print(f"Missing bearing-condition combinations: {len(missing_combinations)}")

    print("\nSuccessful recordings per condition:")

    for condition in sorted(EXPECTED_CONDITIONS):
        print(
            f"{condition}: "
            f"{condition_counts.get(condition, 0)}"
        )

    print("\nIRREGULAR TIMING SUMMARY")

    irregular_recordings = [
        row for row in successful_rows
        if row["irregular_intervals"] > 0
    ]

    print(
        f"Recordings containing irregular intervals: "
        f"{len(irregular_recordings)}"
    )

    if successful_rows:
        print(
            f"Mean irregular interval percentage: "
            f"{np.mean([row['irregular_percentage'] for row in successful_rows]):.6f}%"
        )

    if missing_combinations:
        print("\nMISSING COMBINATIONS:")

        for bearing, condition in sorted(missing_combinations):
            print(f"{bearing} - {condition}")

    if failed_rows:
        print("\nFAILED RECORDINGS:")

        for row in failed_rows:
            print(f"{row['filename']}: {row['error']}")

    print(f"\nCSV report saved to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()

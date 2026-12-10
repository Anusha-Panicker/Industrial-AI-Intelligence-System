
from pathlib import Path

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    PROJECT_ROOT
    / "data/raw/paderborn/extracted/K001/K001/N09_M07_F10_K001_1.mat",
    PROJECT_ROOT
    / "data/raw/paderborn/extracted/KA04/KA04/N15_M07_F04_KA04_1.mat",
]

RELATIVE_DEVIATION_THRESHOLD = 0.05


def analyze_hostservice(recording_path: Path) -> None:
    """Analyze timestamp interval distribution for HostService."""

    recording = load_paderborn_recording(recording_path)

    axis = next(
        axis
        for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    timestamps = axis.timestamps
    intervals = np.diff(timestamps)

    median_interval = float(np.median(intervals))

    relative_deviations = (
        np.abs(intervals - median_interval) / median_interval
    )

    irregular_mask = (
        relative_deviations > RELATIVE_DEVIATION_THRESHOLD
    )

    irregular_indices = np.flatnonzero(irregular_mask)

    print("\n" + "=" * 85)
    print(f"Bearing: {recording.metadata.bearing_id}")
    print(f"Recording: {recording.metadata.filename}")
    print("=" * 85)

    print(f"Total intervals: {intervals.size}")
    print(f"Irregular intervals: {irregular_indices.size}")

    print("\nINTERVAL DISTRIBUTION")
    print("-" * 85)

    rounded_intervals = np.round(intervals, decimals=9)
    unique_values, counts = np.unique(
        rounded_intervals,
        return_counts=True,
    )

    order = np.argsort(counts)[::-1]

    for index in order[:10]:
        print(
            f"{unique_values[index] * 1e6:.6f} us: "
            f"{counts[index]} occurrences"
        )

    print("\nIRREGULAR INTERVAL LOCATIONS")
    print("-" * 85)

    if irregular_indices.size == 0:
        print("No irregular intervals detected.")
        return

    print(f"{'Index':<12} {'Timestamp (s)':<20} {'Interval (us)':<18}")
    print("-" * 55)

    for index in irregular_indices[:30]:
        print(
            f"{index:<12} "
            f"{timestamps[index + 1]:<20.9f} "
            f"{intervals[index] * 1e6:<18.6f}"
        )

    print("\nConsecutive irregular interval groups:")

    split_positions = np.where(
        np.diff(irregular_indices) > 1
    )[0] + 1

    groups = np.split(irregular_indices, split_positions)

    for group in groups:
        print(
            f"Start index: {group[0]}, "
            f"End index: {group[-1]}, "
            f"Count: {group.size}, "
            f"Start time: {timestamps[group[0]]:.9f} s"
        )


def main() -> None:
    for recording_path in RECORDINGS:
        if not recording_path.is_file():
            raise FileNotFoundError(recording_path)

        analyze_hostservice(recording_path)


if __name__ == "__main__":
    main()

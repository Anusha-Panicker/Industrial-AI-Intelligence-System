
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


def find_consecutive_groups(indices: np.ndarray) -> list[np.ndarray]:
    """Split sorted indices into consecutive groups."""

    if indices.size == 0:
        return []

    split_positions = np.where(np.diff(indices) > 1)[0] + 1

    return list(np.split(indices, split_positions))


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

    if intervals.size == 0:
        raise ValueError("Recording contains insufficient timestamps.")

    if not np.all(np.isfinite(intervals)):
        raise ValueError("Non-finite timestamp intervals detected.")

    median_interval = float(np.median(intervals))

    if median_interval <= 0:
        raise ValueError("Median timestamp interval must be positive.")

    relative_deviations = (
        np.abs(intervals - median_interval) / median_interval
    )

    irregular_mask = (
        relative_deviations > RELATIVE_DEVIATION_THRESHOLD
    )

    irregular_indices = np.flatnonzero(irregular_mask)

    groups = find_consecutive_groups(irregular_indices)

    print("\n" + "=" * 90)
    print(f"Bearing: {recording.metadata.bearing_id}")
    print(f"Recording: {recording.metadata.filename}")
    print("=" * 90)

    print("\nRECORDING SUMMARY")
    print("-" * 90)

    print(f"Total samples: {timestamps.size:,}")
    print(f"Total intervals: {intervals.size:,}")
    print(f"Recording duration: {timestamps[-1] - timestamps[0]:.9f} s")
    print(f"Median interval: {median_interval * 1e6:.6f} us")
    print(
        f"Estimated median sampling frequency: "
        f"{1 / median_interval:.3f} Hz"
    )

    print("\nIRREGULAR INTERVAL SUMMARY")
    print("-" * 90)

    print(f"Threshold: {RELATIVE_DEVIATION_THRESHOLD:.1%}")
    print(f"Irregular intervals: {irregular_indices.size:,}")
    print(
        f"Irregular percentage: "
        f"{irregular_indices.size / intervals.size * 100:.6f}%"
    )
    print(f"Consecutive groups: {len(groups)}")

    print("\nINTERVAL DISTRIBUTION")
    print("-" * 90)

    rounded_intervals = np.round(intervals, decimals=9)

    unique_values, counts = np.unique(
        rounded_intervals,
        return_counts=True,
    )

    order = np.argsort(counts)[::-1]

    for index in order[:10]:
        print(
            f"{unique_values[index] * 1e6:.6f} us: "
            f"{counts[index]:,} occurrences"
        )

    print("\nIRREGULAR GROUP DETAILS")
    print("-" * 90)

    if not groups:
        print("No irregular intervals detected.")
        return

    print(
        f"{'Group':<8}"
        f"{'Start index':<15}"
        f"{'End index':<15}"
        f"{'Count':<12}"
        f"{'Start time (s)':<20}"
        f"{'End time (s)':<20}"
        f"{'Duration (ms)':<15}"
    )

    for group_number, group in enumerate(groups, start=1):
        start_index = int(group[0])
        end_index = int(group[-1])

        start_time = float(timestamps[start_index])
        end_time = float(timestamps[end_index + 1])

        duration_ms = (end_time - start_time) * 1000

        print(
            f"{group_number:<8}"
            f"{start_index:<15}"
            f"{end_index:<15}"
            f"{group.size:<12}"
            f"{start_time:<20.9f}"
            f"{end_time:<20.9f}"
            f"{duration_ms:<15.6f}"
        )


def main() -> None:
    for recording_path in RECORDINGS:
        if not recording_path.is_file():
            raise FileNotFoundError(recording_path)

        analyze_hostservice(recording_path)


if __name__ == "__main__":
    main()

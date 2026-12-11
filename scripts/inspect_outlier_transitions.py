
from pathlib import Path

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "data/raw/paderborn/extracted"

TARGETS = [
    ("KI16", "N15_M07_F04"),
    ("KI16", "N15_M01_F10"),
    ("KI18", "N15_M07_F04"),
    ("KA07", "N15_M07_F04"),
]

THRESHOLD = 0.05
CONTEXT_SAMPLES = 200


def inspect_region(
    label: str,
    timestamps: np.ndarray,
    intervals: np.ndarray,
    start: int,
    end: int,
) -> None:
    """Print timing statistics for an interval-index region."""

    region = intervals[start:end]

    if region.size == 0:
        return

    print(f"\n{label}")
    print("-" * 75)
    print(f"Interval indices: {start} to {end - 1}")
    print(f"Interval count: {region.size:,}")
    print(f"Start timestamp: {timestamps[start]:.9f} s")
    print(f"End timestamp: {timestamps[end]:.9f} s")
    print(
        f"Elapsed time: "
        f"{(timestamps[end] - timestamps[start]) * 1000:.6f} ms"
    )
    print(f"Mean interval: {np.mean(region) * 1e6:.6f} us")
    print(f"Median interval: {np.median(region) * 1e6:.6f} us")
    print(f"Minimum interval: {np.min(region) * 1e6:.6f} us")
    print(f"Maximum interval: {np.max(region) * 1e6:.6f} us")


def inspect_recording(bearing: str, condition: str) -> None:
    filename = f"{condition}_{bearing}_1.mat"
    matches = list(DATASET_ROOT.rglob(filename))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one file for {filename}; found {len(matches)}"
        )

    recording = load_paderborn_recording(matches[0])

    axis = next(
        axis for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    timestamps = np.asarray(axis.timestamps, dtype=float)
    intervals = np.diff(timestamps)

    median = float(np.median(intervals))
    irregular = np.abs(intervals - median) / median > THRESHOLD

    indices = np.flatnonzero(irregular)

    split_positions = np.where(np.diff(indices) > 1)[0] + 1
    groups = np.split(indices, split_positions) if indices.size else []

    # Select the largest sustained irregular group.
    sustained_groups = [
        group for group in groups
        if group.size >= 100
    ]

    if not sustained_groups:
        print(f"No sustained irregular group found: {filename}")
        return

    group = max(sustained_groups, key=lambda item: item.size)

    start = int(group[0])
    end = int(group[-1]) + 1

    print("\n" + "=" * 90)
    print(f"{bearing} | {condition}")
    print(f"File: {filename}")
    print("=" * 90)

    print(f"Selected group: {start:,} to {end - 1:,}")
    print(f"Group interval count: {group.size:,}")

    context_start = max(0, start - CONTEXT_SAMPLES)
    context_end = min(intervals.size, end + CONTEXT_SAMPLES)

    inspect_region(
        "BEFORE TRANSITION",
        timestamps,
        intervals,
        context_start,
        start,
    )

    inspect_region(
        "SUSTAINED IRREGULAR REGION",
        timestamps,
        intervals,
        start,
        end,
    )

    inspect_region(
        "AFTER TRANSITION",
        timestamps,
        intervals,
        end,
        context_end,
    )

    print("\nBOUNDARY INTERVALS")
    print("-" * 75)

    boundary_indices = list(
        range(max(0, start - 5), min(intervals.size, start + 5))
    ) + list(
        range(max(0, end - 5), min(intervals.size, end + 5))
    )

    for index in boundary_indices:
        print(
            f"Index {index:>9,} | "
            f"Timestamp {timestamps[index]:.9f} s | "
            f"Interval {intervals[index] * 1e6:.6f} us"
        )

    print("\nAVAILABLE HOSTSERVICE CHANNELS")
    print("-" * 75)

    for channel in recording.channels:
        if channel.raster != "HostService":
            continue

        data = np.asarray(channel.data, dtype=float)

        if data.size != timestamps.size:
            print(
                f"{channel.name}: sample count mismatch "
                f"({data.size} vs {timestamps.size})"
            )
            continue

        before = data[max(0, start - 100):start]
        during = data[start:end]
        after = data[end:min(data.size, end + 100)]

        print(
            f"{channel.name}: "
            f"before RMS={np.sqrt(np.mean(before ** 2)):.6f}, "
            f"during RMS={np.sqrt(np.mean(during ** 2)):.6f}, "
            f"after RMS={np.sqrt(np.mean(after ** 2)):.6f}"
        )


def main() -> None:
    for bearing, condition in TARGETS:
        inspect_recording(bearing, condition)


if __name__ == "__main__":
    main()

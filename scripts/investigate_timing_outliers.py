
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


def find_groups(indices: np.ndarray) -> list[np.ndarray]:
    if indices.size == 0:
        return []

    split_positions = np.where(np.diff(indices) > 1)[0] + 1
    return list(np.split(indices, split_positions))


def investigate(bearing: str, condition: str) -> None:
    pattern = f"{condition}_{bearing}_1.mat"
    matches = list(DATASET_ROOT.rglob(pattern))

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one file for {bearing} {condition}; "
            f"found {len(matches)}."
        )

    recording = load_paderborn_recording(matches[0])

    axis = next(
        axis for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    timestamps = np.asarray(axis.timestamps, dtype=float)
    intervals = np.diff(timestamps)

    median = float(np.median(intervals))
    deviations = np.abs(intervals - median) / median

    irregular_indices = np.flatnonzero(deviations > THRESHOLD)
    groups = find_groups(irregular_indices)

    print("\n" + "=" * 90)
    print(f"BEARING: {bearing} | CONDITION: {condition}")
    print("=" * 90)

    print(f"Total intervals: {intervals.size:,}")
    print(f"Median interval: {median * 1e6:.6f} us")
    print(f"Irregular intervals: {irregular_indices.size:,}")
    print(f"Irregular percentage: {irregular_indices.size / intervals.size * 100:.6f}%")
    print(f"Consecutive groups: {len(groups):,}")

    print("\nINTERVAL DISTRIBUTION")
    print("-" * 90)

    values, counts = np.unique(
        np.round(intervals, decimals=9),
        return_counts=True,
    )

    order = np.argsort(counts)[::-1]

    for index in order[:15]:
        print(
            f"{values[index] * 1e6:12.6f} us "
            f"{counts[index]:12,} occurrences"
        )

    print("\nIRREGULAR GROUP SIZE DISTRIBUTION")
    print("-" * 90)

    group_sizes = np.array(
        [group.size for group in groups],
        dtype=int,
    )

    if group_sizes.size:
        print(f"Smallest group: {group_sizes.min():,}")
        print(f"Median group size: {np.median(group_sizes):,.1f}")
        print(f"Largest group: {group_sizes.max():,}")
        print(f"Groups of one interval: {np.count_nonzero(group_sizes == 1):,}")

        print("\nLargest 10 groups:")

        largest_indices = np.argsort(group_sizes)[-10:][::-1]

        for index in largest_indices:
            group = groups[index]

            start = float(timestamps[group[0]])
            end = float(timestamps[group[-1] + 1])

            print(
                f"Count={group.size:8,} "
                f"Start={start:.9f}s "
                f"End={end:.9f}s "
                f"Duration={(end - start) * 1000:.6f}ms"
            )


def main() -> None:
    for bearing, condition in TARGETS:
        investigate(bearing, condition)


if __name__ == "__main__":
    main()

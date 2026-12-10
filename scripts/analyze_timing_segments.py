
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BEARINGS = ["K001", "KA04", "KI04"]

FILENAME_TEMPLATE = "N09_M07_F10_{bearing}_1.mat"


def analyze_segments(bearing_id: str) -> None:
    """Identify consecutive runs of distinct timestamp intervals."""

    file_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "paderborn"
        / "extracted"
        / bearing_id
        / bearing_id
        / FILENAME_TEMPLATE.format(bearing=bearing_id)
    )

    mat = loadmat(file_path)

    variable_name = next(
        key for key in mat if not key.startswith("__")
    )

    record = mat[variable_name][0, 0]

    host_axis = next(
        axis
        for axis in record["X"].flat
        if axis["Raster"].squeeze().item() == "HostService"
    )

    timestamps = np.asarray(host_axis["Data"]).squeeze()
    intervals = np.diff(timestamps)

    # Round to nanoseconds to group repeated interval values.
    rounded = np.round(intervals, 9)

    changes = np.flatnonzero(rounded[1:] != rounded[:-1]) + 1

    boundaries = np.concatenate(([0], changes, [len(rounded)]))

    print(f"\n{'=' * 75}")
    print(f"Bearing: {bearing_id}")
    print(f"{'=' * 75}")

    print(
        f"{'Start index':>12} "
        f"{'End index':>12} "
        f"{'Count':>10} "
        f"{'Interval (µs)':>18} "
        f"{'Start time (s)':>18}"
    )

    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        count = end - start

        # Only display segments containing at least 10 intervals.
        if count < 10:
            continue

        interval_us = np.median(intervals[start:end]) * 1e6

        print(
            f"{start:>12} "
            f"{end:>12} "
            f"{count:>10} "
            f"{interval_us:>18.6f} "
            f"{timestamps[start]:>18.9f}"
        )


def main() -> None:
    for bearing_id in BEARINGS:
        analyze_segments(bearing_id)


if __name__ == "__main__":
    main()

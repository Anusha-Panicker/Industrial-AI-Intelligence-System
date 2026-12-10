
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    ("K001", "N09_M07_F10_K001_1.mat", 212442),
    ("KA04", "N09_M07_F10_KA04_1.mat", 223323),
    ("KI04", "N09_M07_F10_KI04_1.mat", 186271),
]


def inspect_region(
    bearing_id: str,
    filename: str,
    interval_index: int,
    radius: int = 5,
) -> None:
    """Print signal values and timestamps around a flagged interval."""

    file_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "paderborn"
        / "extracted"
        / bearing_id
        / bearing_id
        / filename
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

    vibration_channel = next(
        channel
        for channel in record["Y"].flat
        if channel["Name"].squeeze().item() == "vibration_1"
    )

    vibration = np.asarray(
        vibration_channel["Data"]
    ).squeeze()

    start = max(0, interval_index - radius)
    end = min(len(intervals), interval_index + radius + 1)

    print(f"\n{'=' * 75}")
    print(f"Bearing: {bearing_id}")
    print(f"{'=' * 75}")

    print(
        f"{'Index':>10} "
        f"{'Timestamp (s)':>18} "
        f"{'Interval (µs)':>16} "
        f"{'Vibration':>16}"
    )

    for index in range(start, end):
        print(
            f"{index:>10} "
            f"{timestamps[index]:>18.9f} "
            f"{intervals[index] * 1e6:>16.6f} "
            f"{vibration[index]:>16.8f}"
        )


def main() -> None:
    for bearing_id, filename, interval_index in RECORDINGS:
        inspect_region(bearing_id, filename, interval_index)


if __name__ == "__main__":
    main()

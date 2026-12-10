
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BEARINGS = ["K001", "KA04", "KI04"]
FILENAME_TEMPLATE = "N09_M07_F10_{bearing}_1.mat"


def inspect_hostservice(bearing_id: str) -> None:
    """Inspect unusual HostService timestamp intervals."""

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

    median_interval = np.median(intervals)

    # Flag intervals differing from the median by more than 5%.
    deviation = np.abs(intervals - median_interval) / median_interval
    anomaly_indices = np.flatnonzero(deviation > 0.05)

    print(f"\n{'=' * 70}")
    print(f"Bearing: {bearing_id}")
    print(f"{'=' * 70}")

    print(f"Total intervals: {intervals.size}")
    print(f"Median interval: {median_interval * 1e6:.6f} µs")
    print(f"Flagged intervals: {anomaly_indices.size}")

    print("\nFirst 15 flagged intervals:")

    for index in anomaly_indices[:15]:
        print(
            f"Index: {index:>8} | "
            f"Time: {timestamps[index]:.9f} s | "
            f"Interval: {intervals[index] * 1e6:.6f} µs | "
            f"Deviation: {deviation[index] * 100:.2f}%"
        )


def main() -> None:
    for bearing_id in BEARINGS:
        inspect_hostservice(bearing_id)


if __name__ == "__main__":
    main()

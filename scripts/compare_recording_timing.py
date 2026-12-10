
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    ("K001", "N09_M07_F10_K001_1.mat"),
    ("KA04", "N09_M07_F10_KA04_1.mat"),
    ("KI04", "N09_M07_F10_KI04_1.mat"),
]


def get_sampling_statistics(timestamps: np.ndarray) -> dict:
    """Calculate timestamp statistics."""

    timestamps = np.asarray(timestamps).squeeze()
    intervals = np.diff(timestamps)

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Non-finite timestamps found.")

    if np.any(intervals <= 0):
        raise ValueError("Non-increasing timestamps found.")

    median_interval = np.median(intervals)

    return {
        "samples": timestamps.size,
        "mean_interval_us": np.mean(intervals) * 1e6,
        "median_interval_us": median_interval * 1e6,
        "estimated_rate_hz": 1 / median_interval,
        "minimum_interval_us": np.min(intervals) * 1e6,
        "maximum_interval_us": np.max(intervals) * 1e6,
        "std_interval_us": np.std(intervals) * 1e6,
    }


def inspect_recording(bearing_id: str, filename: str) -> None:
    """Inspect timing characteristics of one recording."""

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

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    mat = loadmat(file_path)

    variable_names = [
        key for key in mat if not key.startswith("__")
    ]

    record = mat[variable_names[0]][0, 0]

    print(f"\n{'=' * 75}")
    print(f"Bearing: {bearing_id}")
    print(f"File: {filename}")
    print(f"{'=' * 75}")

    for axis in record["X"].flat:
        raster = axis["Raster"].squeeze().item()
        timestamps = axis["Data"]

        stats = get_sampling_statistics(timestamps)

        print(f"\nRaster: {raster}")

        for key, value in stats.items():
            print(f"  {key}: {value:.6f}")


def main() -> None:
    for bearing_id, filename in RECORDINGS:
        inspect_recording(bearing_id, filename)


if __name__ == "__main__":
    main()


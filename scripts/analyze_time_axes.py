
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "K001"
    / "K001"
    / "N09_M07_F10_K001_1.mat"
)


def analyze_axis(name: str, timestamps: np.ndarray) -> None:
    """Analyze timestamp intervals and irregularities."""

    timestamps = np.asarray(timestamps).squeeze()

    differences = np.diff(timestamps)

    if not np.all(np.isfinite(timestamps)):
        print(f"{name}: Non-finite timestamps detected.")
        return

    if np.any(differences <= 0):
        print(f"{name}: Non-increasing timestamps detected.")
        return

    median_interval = np.median(differences)

    print(f"\n{name}")
    print("-" * 65)
    print(f"Interval count: {differences.size}")
    print(f"Minimum interval: {differences.min():.12f} seconds")
    print(f"Maximum interval: {differences.max():.12f} seconds")
    print(f"Mean interval: {differences.mean():.12f} seconds")
    print(f"Median interval: {median_interval:.12f} seconds")
    print(f"Standard deviation: {differences.std():.12f} seconds")

    print("\nInterval percentiles:")

    for percentile in [1, 5, 25, 50, 75, 95, 99]:
        value = np.percentile(differences, percentile)
        print(f"  {percentile:>2}%: {value:.12f} seconds")

    print("\nMost frequent interval values:")

    rounded = np.round(differences, 9)
    values, counts = np.unique(rounded, return_counts=True)

    order = np.argsort(counts)[::-1]

    for index in order[:10]:
        print(
            f"  {values[index]:.9f} seconds "
            f"({counts[index]} occurrences)"
        )


def main() -> None:
    """Load and analyze all three time axes."""

    mat = loadmat(MAT_FILE)

    variable_names = [
        key for key in mat if not key.startswith("__")
    ]

    record = mat[variable_names[0]][0, 0]

    time_axes = record["X"]

    for axis in time_axes.flat:
        raster = axis["Raster"].squeeze().item()
        timestamps = axis["Data"]

        analyze_axis(raster, timestamps)


if __name__ == "__main__":
    main()

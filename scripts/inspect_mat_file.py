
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


def extract_text(value: np.ndarray) -> str:
    """Convert a MATLAB character array into readable text."""

    if value.size == 0:
        return ""

    return str(value.squeeze().item())


def inspect_time_axes(record: np.void) -> None:
    """Inspect time axes and estimate their sampling frequencies."""

    print("\nTime-axis inspection:")
    print("-" * 85)

    time_axes = record["X"]

    for index, axis in enumerate(time_axes.flat, start=1):
        raster = extract_text(axis["Raster"])
        timestamps = np.asarray(axis["Data"]).squeeze()

        if timestamps.ndim != 1 or timestamps.size < 2:
            print(f"X{index}: Insufficient time samples")
            continue

        differences = np.diff(timestamps)

        if not np.all(np.isfinite(timestamps)):
            print(f"X{index}: Invalid timestamp values")
            continue

        if np.any(differences <= 0):
            print(f"X{index}: Timestamps are not strictly increasing")
            continue

        median_interval = np.median(differences)
        sampling_rate = 1.0 / median_interval

        relative_variation = (
            np.max(np.abs(differences - median_interval))
            / median_interval
        )

        print(f"\nTime axis X{index}")
        print(f"  Raster: {raster}")
        print(f"  Samples: {timestamps.size}")
        print(f"  Start: {timestamps[0]:.9f} seconds")
        print(f"  End: {timestamps[-1]:.9f} seconds")
        print(f"  Median interval: {median_interval:.12f} seconds")
        print(f"  Estimated sampling rate: {sampling_rate:.3f} Hz")
        print(f"  Maximum relative interval deviation: "
              f"{relative_variation:.6%}")


def inspect_mat_file(file_path: Path) -> None:
    """Inspect measurement channels and recording metadata."""

    if not file_path.exists():
        raise FileNotFoundError(f"MAT file not found: {file_path}")

    mat = loadmat(file_path, squeeze_me=False)

    variable_names = [
        key for key in mat if not key.startswith("__")
    ]

    if len(variable_names) != 1:
        raise ValueError(
            f"Expected one MATLAB variable, found {len(variable_names)}"
        )

    variable_name = variable_names[0]
    record = mat[variable_name][0, 0]

    print(f"\nFile: {file_path.name}")
    print(f"MATLAB variable: {variable_name}")

    print("\nMeasurement channels:")
    print("-" * 85)
    print(f"{'Channel':<25} {'Samples':<12} {'Shape':<18} Raster")
    print("-" * 85)

    for channel in record["Y"].flat:
        name = extract_text(channel["Name"])
        raster = extract_text(channel["Raster"])
        signal = channel["Data"]

        print(
            f"{name:<25} "
            f"{signal.size:<12} "
            f"{str(signal.shape):<18} "
            f"{raster}"
        )

    inspect_time_axes(record)

    info = record["Info"][0, 0]

    print("\nMeasurement information:")
    print(f"Revision major: {info['RevisionMajor'].item()}")
    print(f"Revision minor: {info['RevisionMinor'].item()}")
    print(f"Measurement ID: {info['MeasurementID'].item()}")

    description = record["Description"][0, 0]
    general = description["General"][0, 0]
    measurement = description["Measurement"][0, 0]

    print("\nRecording metadata:")
    print(f"Date/time: {extract_text(general['DateTime'])}")
    print(f"Recording length: {measurement['Length'].item()} seconds")
    print(f"Start timestamp: {measurement['StartTimestamp'].item()}")
    print(f"Stop timestamp: {measurement['StopTimestamp'].item()}")


if __name__ == "__main__":
    inspect_mat_file(MAT_FILE)

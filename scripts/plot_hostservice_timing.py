
from pathlib import Path

import matplotlib.pyplot as plt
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


def plot_recording(recording_path: Path) -> None:
    """Plot vibration samples and timestamp intervals."""

    recording = load_paderborn_recording(recording_path)

    time_axis = next(
        axis
        for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    vibration = next(
        channel
        for channel in recording.channels
        if channel.name == "vibration_1"
    )

    timestamps = time_axis.timestamps
    signal = vibration.data

    intervals = np.diff(timestamps)
    median_interval = np.median(intervals)

    relative_deviation = (
        np.abs(intervals - median_interval) / median_interval
    )

    irregular_indices = np.flatnonzero(
        relative_deviation > RELATIVE_DEVIATION_THRESHOLD
    )

    if irregular_indices.size == 0:
        print(f"No irregular intervals: {recording.metadata.filename}")
        return

    groups = np.split(
        irregular_indices,
        np.where(np.diff(irregular_indices) > 1)[0] + 1,
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(15, 9),
        sharex=False,
    )

    # Plot the full waveform.
    axes[0].plot(timestamps, signal, linewidth=0.5)

    for group in groups:
        start = timestamps[group[0]]
        end = timestamps[group[-1] + 1]

        axes[0].axvspan(
            start,
            end,
            alpha=0.25,
        )

    axes[0].set_title(
        f"Vibration waveform — {recording.metadata.bearing_id}"
    )
    axes[0].set_xlabel("Time (seconds)")
    axes[0].set_ylabel("Vibration amplitude")
    axes[0].grid(True)

    # Plot timestamp intervals.
    axes[1].plot(
        timestamps[1:],
        intervals * 1e6,
        linewidth=0.5,
    )

    axes[1].axhline(
        median_interval * 1e6,
        linestyle="--",
        label="Median interval",
    )

    for group in groups:
        start = timestamps[group[0]]
        end = timestamps[group[-1] + 1]

        axes[1].axvspan(
            start,
            end,
            alpha=0.25,
        )

    axes[1].set_title("Timestamp intervals")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Interval (microseconds)")
    axes[1].legend()
    axes[1].grid(True)

    figure.tight_layout()

    output_directory = PROJECT_ROOT / "data" / "interim" / "timing_plots"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_directory
        / f"{recording.metadata.bearing_id}_timing_diagnostic.png"
    )

    figure.savefig(output_file, dpi=150)
    plt.close(figure)

    print(f"Saved: {output_file}")


def main() -> None:
    for recording_path in RECORDINGS:
        if not recording_path.is_file():
            raise FileNotFoundError(recording_path)

        plot_recording(recording_path)


if __name__ == "__main__":
    main()

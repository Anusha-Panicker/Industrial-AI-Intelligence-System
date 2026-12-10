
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
CONTEXT_SECONDS = 0.001


def inspect_transition(recording_path: Path) -> None:
    recording = load_paderborn_recording(recording_path)

    axis = next(
        axis
        for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    vibration = next(
        channel
        for channel in recording.channels
        if channel.name == "vibration_1"
    )

    timestamps = axis.timestamps
    signal = vibration.data

    intervals = np.diff(timestamps)
    median_interval = np.median(intervals)

    deviations = np.abs(intervals - median_interval) / median_interval

    irregular_indices = np.flatnonzero(
        deviations > RELATIVE_DEVIATION_THRESHOLD
    )

    groups = np.split(
        irregular_indices,
        np.where(np.diff(irregular_indices) > 1)[0] + 1,
    )

    long_groups = [
        group for group in groups if group.size > 10
    ]

    if not long_groups:
        print(f"No sustained transition found: {recording_path.name}")
        return

    group = long_groups[0]

    start_index = int(group[0])
    end_index = int(group[-1] + 1)

    start_time = timestamps[start_index]
    end_time = timestamps[end_index]

    lower_time = start_time - CONTEXT_SECONDS
    upper_time = end_time + CONTEXT_SECONDS

    sample_mask = (
        (timestamps >= lower_time)
        & (timestamps <= upper_time)
    )

    indices = np.flatnonzero(sample_mask)

    local_times = timestamps[indices]
    local_signal = signal[indices]

    local_intervals = np.diff(local_times) * 1e6

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(15, 11),
    )

    axes[0].plot(
        indices,
        local_signal,
        linewidth=0.8,
    )
    axes[0].axvspan(
        start_index,
        end_index,
        alpha=0.2,
    )
    axes[0].set_title("Vibration against sample index")
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True)

    axes[1].plot(
        local_times,
        local_signal,
        linewidth=0.8,
    )
    axes[1].axvspan(
        start_time,
        end_time,
        alpha=0.2,
    )
    axes[1].set_title("Vibration against original timestamps")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    axes[2].plot(
        local_times[1:],
        local_intervals,
        linewidth=0.8,
    )
    axes[2].axhline(
        median_interval * 1e6,
        linestyle="--",
        label="Recording median interval",
    )
    axes[2].axvspan(
        start_time,
        end_time,
        alpha=0.2,
    )
    axes[2].set_title("Local timestamp intervals")
    axes[2].set_xlabel("Time (seconds)")
    axes[2].set_ylabel("Interval (microseconds)")
    axes[2].legend()
    axes[2].grid(True)

    figure.suptitle(
        f"{recording.metadata.bearing_id} — "
        "HostService timing transition"
    )

    figure.tight_layout()

    output_directory = (
        PROJECT_ROOT
        / "data"
        / "interim"
        / "timing_plots"
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_directory
        / f"{recording.metadata.bearing_id}_transition_zoom.png"
    )

    figure.savefig(output_file, dpi=180)
    plt.close(figure)

    print(f"Saved: {output_file}")
    print(f"Transition start: {start_time:.9f} s")
    print(f"Transition end: {end_time:.9f} s")
    print(f"Samples in zoom window: {indices.size}")


def main() -> None:
    for recording_path in RECORDINGS:
        inspect_transition(recording_path)


if __name__ == "__main__":
    main()


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


DATA_ROOT = Path("data/raw/paderborn/extracted")
OUTPUT_DIR = Path("data/interim/sample_transition_plots")

TARGETS = [
    ("KI16", "N15_M07_F04"),
    ("KI16", "N15_M01_F10"),
    ("KI18", "N15_M07_F04"),
    ("KA07", "N15_M07_F04"),
]

CHANNEL_NAME = "vibration_1"
CONTEXT_SAMPLES = 1500
THRESHOLD = 0.05
MIN_GROUP_SIZE = 100


def find_recording(bearing_id, condition):
    filename = f"{condition}_{bearing_id}_1.mat"
    matches = list(DATA_ROOT.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file named {filename}; found {len(matches)}."
        )

    return matches[0]


def find_transition(timestamps):
    intervals = np.diff(timestamps)
    median_interval = np.median(intervals)

    irregular = (
        np.abs(intervals - median_interval) / median_interval
        > THRESHOLD
    )

    indices = np.flatnonzero(irregular)

    groups = np.split(
        indices,
        np.where(np.diff(indices) != 1)[0] + 1,
    )

    groups = [g for g in groups if len(g) >= MIN_GROUP_SIZE]

    if not groups:
        raise ValueError("No sustained irregular region found.")

    group = max(groups, key=len)

    return int(group[0]), int(group[-1] + 1)


def plot_recording(bearing_id, condition):
    path = find_recording(bearing_id, condition)
    recording = load_paderborn_recording(path)

    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    channel = channels[CHANNEL_NAME]

    signal = np.asarray(channel.data).reshape(-1)
    timestamps = np.asarray(channel.timestamps)

    start, end = find_transition(timestamps)

    left = max(0, start - CONTEXT_SAMPLES)
    right = min(signal.size, end + CONTEXT_SAMPLES)

    local_signal = signal[left:right]
    local_times = timestamps[left:right]
    local_indices = np.arange(left, right)

    local_intervals = np.diff(local_times) * 1_000_000
    interval_indices = local_indices[:-1]

    transition_start = timestamps[start]
    transition_end = timestamps[end]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    fig.suptitle(
        f"{bearing_id} | {condition} | {CHANNEL_NAME}",
        fontsize=14,
    )

    axes[0].plot(local_indices, local_signal, linewidth=0.7)
    axes[0].axvline(start, linestyle="--", label="Transition start")
    axes[0].axvline(end, linestyle="--", label="Transition end")
    axes[0].set_title("Signal amplitude against sample index")
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(
        local_times,
        local_signal,
        linewidth=0.7,
    )
    axes[1].axvline(transition_start, linestyle="--")
    axes[1].axvline(transition_end, linestyle="--")
    axes[1].set_title("Signal amplitude against recorded timestamp")
    axes[1].set_xlabel("Timestamp (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True)

    axes[2].plot(
        interval_indices,
        local_intervals,
        linewidth=0.7,
    )
    axes[2].axhline(
        np.median(np.diff(timestamps)) * 1_000_000,
        linestyle="--",
        label="Overall median interval",
    )
    axes[2].axvline(start, linestyle="--")
    axes[2].axvline(end, linestyle="--")
    axes[2].set_title("Timestamp interval against sample index")
    axes[2].set_xlabel("Sample index")
    axes[2].set_ylabel("Interval (microseconds)")
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / f"{bearing_id}_{condition}_transition.png"
    )

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    for bearing_id, condition in TARGETS:
        try:
            plot_recording(bearing_id, condition)
        except Exception as exc:
            print(f"ERROR: {bearing_id} / {condition}: {exc}")


if __name__ == "__main__":
    main()

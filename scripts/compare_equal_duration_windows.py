
from pathlib import Path

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


DATA_ROOT = Path("data/raw/paderborn/extracted")

TARGETS = [
    ("KI16", "N15_M07_F04"),
    ("KI16", "N15_M01_F10"),
    ("KI18", "N15_M07_F04"),
    ("KA07", "N15_M07_F04"),
]

WINDOW_SECONDS = 0.020
IRREGULAR_THRESHOLD = 0.05
MIN_GROUP_SIZE = 100

CHANNEL_NAMES = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
)


def find_recording(bearing_id: str, condition: str) -> Path:
    filename = f"{condition}_{bearing_id}_1.mat"
    matches = list(DATA_ROOT.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file named {filename}; found {len(matches)}."
        )

    return matches[0]


def find_largest_irregular_group(timestamps: np.ndarray):
    intervals = np.diff(timestamps)

    if intervals.size == 0:
        raise ValueError("Recording has insufficient timestamps.")

    median_interval = np.median(intervals)

    if not np.isfinite(median_interval) or median_interval <= 0:
        raise ValueError("Invalid median timestamp interval.")

    irregular = (
        np.abs(intervals - median_interval) / median_interval
        > IRREGULAR_THRESHOLD
    )

    indices = np.flatnonzero(irregular)

    if indices.size == 0:
        raise ValueError("No irregular intervals detected.")

    groups = np.split(
        indices,
        np.where(np.diff(indices) != 1)[0] + 1,
    )

    groups = [group for group in groups if len(group) >= MIN_GROUP_SIZE]

    if not groups:
        raise ValueError("No sustained irregular interval group found.")

    group = max(groups, key=len)

    start_index = int(group[0])
    end_index = int(group[-1] + 1)

    return start_index, end_index


def calculate_window_metrics(
    timestamps: np.ndarray,
    signal: np.ndarray,
    start_time: float,
    end_time: float,
):
    mask = (timestamps >= start_time) & (timestamps < end_time)

    selected_times = timestamps[mask]
    selected_signal = signal[mask]

    if selected_signal.size == 0:
        return None

    finite_mask = (
        np.isfinite(selected_times)
        & np.isfinite(selected_signal)
    )

    selected_times = selected_times[finite_mask]
    selected_signal = selected_signal[finite_mask]

    if selected_signal.size == 0:
        return None

    intervals = np.diff(selected_times)
    median_interval = (
        float(np.median(intervals))
        if intervals.size
        else float("nan")
    )

    return {
        "samples": int(selected_signal.size),
        "elapsed_ms": (
            float(selected_times[-1] - selected_times[0]) * 1000
            if selected_times.size > 1
            else 0.0
        ),
        "median_interval_us": median_interval * 1_000_000,
        "estimated_frequency_hz": (
            1.0 / median_interval
            if median_interval > 0
            else float("nan")
        ),
        "rms": float(np.sqrt(np.mean(selected_signal**2))),
        "std": float(np.std(selected_signal)),
        "minimum": float(np.min(selected_signal)),
        "maximum": float(np.max(selected_signal)),
    }


def print_metrics(label: str, metrics):
    print(f"\n{label}")
    print("-" * 65)

    if metrics is None:
        print("UNAVAILABLE: no valid samples in this time window.")
        return

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:28s}: {value:.8f}")
        else:
            print(f"{key:28s}: {value}")


def analyse_recording(bearing_id: str, condition: str):
    print("\n" + "=" * 85)
    print(f"BEARING: {bearing_id} | CONDITION: {condition}")
    print("=" * 85)

    path = find_recording(bearing_id, condition)
    recording = load_paderborn_recording(path)

    # The loader exposes channels as a tuple of MeasurementChannel objects.
    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    reference_channel = channels["vibration_1"]
    timestamps = np.asarray(reference_channel.timestamps)

    start_index, end_index = find_largest_irregular_group(timestamps)

    transition_start = float(timestamps[start_index])
    transition_end = float(timestamps[end_index])

    print(f"File: {path.name}")
    print(f"Transition start: {transition_start:.9f} s")
    print(f"Transition end:   {transition_end:.9f} s")
    print(
        f"Region duration:  "
        f"{(transition_end - transition_start) * 1000:.6f} ms"
    )
    print(f"Irregular intervals: {end_index - start_index}")

    windows = {
        "BEFORE (20 ms)": (
            transition_start - WINDOW_SECONDS,
            transition_start,
        ),
        "DURING (20 ms)": (
            transition_start,
            transition_start + WINDOW_SECONDS,
        ),
        "AFTER (20 ms)": (
            transition_end,
            transition_end + WINDOW_SECONDS,
        ),
    }

    for channel_name in CHANNEL_NAMES:
        channel = channels[channel_name]

        print("\n" + "#" * 75)
        print(f"CHANNEL: {channel_name}")
        print("#" * 75)

        channel_times = np.asarray(channel.timestamps)
        channel_signal = np.asarray(channel.data).reshape(-1)

        if channel_times.size != channel_signal.size:
            print("ERROR: timestamp and signal lengths do not match.")
            continue

        for window_name, (window_start, window_end) in windows.items():
            metrics = calculate_window_metrics(
                channel_times,
                channel_signal,
                window_start,
                window_end,
            )

            print_metrics(window_name, metrics)


def main():
    for bearing_id, condition in TARGETS:
        try:
            analyse_recording(bearing_id, condition)
        except Exception as exc:
            print(
                f"\nERROR analysing {bearing_id} / {condition}: {exc}"
            )


if __name__ == "__main__":
    main()

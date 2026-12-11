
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

WINDOW_SAMPLES = 1280
IRREGULAR_THRESHOLD = 0.05
MIN_GROUP_SIZE = 100

CHANNEL_NAMES = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
)


def find_recording(bearing_id, condition):
    filename = f"{condition}_{bearing_id}_1.mat"
    matches = list(DATA_ROOT.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file named {filename}; found {len(matches)}."
        )

    return matches[0]


def find_largest_irregular_group(timestamps):
    intervals = np.diff(timestamps)
    median_interval = np.median(intervals)

    if not np.isfinite(median_interval) or median_interval <= 0:
        raise ValueError("Invalid median timestamp interval.")

    irregular = (
        np.abs(intervals - median_interval) / median_interval
        > IRREGULAR_THRESHOLD
    )

    indices = np.flatnonzero(irregular)

    groups = np.split(
        indices,
        np.where(np.diff(indices) != 1)[0] + 1,
    )

    groups = [g for g in groups if len(g) >= MIN_GROUP_SIZE]

    if not groups:
        raise ValueError("No sustained irregular group found.")

    group = max(groups, key=len)

    return int(group[0]), int(group[-1] + 1)


def calculate_sample_metrics(signal, timestamps):
    signal = np.asarray(signal, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    if signal.size < 2:
        return None

    differences = np.diff(signal)
    timestamp_intervals = np.diff(timestamps)

    finite_differences = differences[np.isfinite(differences)]
    finite_intervals = timestamp_intervals[
        np.isfinite(timestamp_intervals)
    ]

    if finite_differences.size == 0:
        return None

    # Exact and near-duplicate sample measurements.
    exact_duplicates = np.count_nonzero(differences == 0)

    scale = max(float(np.max(np.abs(signal))), 1.0)
    near_duplicates = np.count_nonzero(
        np.abs(differences) <= 1e-8 * scale
    )

    correlation = float("nan")

    if np.std(signal[:-1]) > 0 and np.std(signal[1:]) > 0:
        correlation = float(
            np.corrcoef(signal[:-1], signal[1:])[0, 1]
        )

    median_interval = (
        float(np.median(finite_intervals))
        if finite_intervals.size
        else float("nan")
    )

    return {
        "samples": int(signal.size),
        "timestamp_duration_ms": float(
            (timestamps[-1] - timestamps[0]) * 1000
        ),
        "median_interval_us": median_interval * 1_000_000,
        "signal_rms": float(np.sqrt(np.mean(signal**2))),
        "signal_std": float(np.std(signal)),
        "mean_absolute_difference": float(
            np.mean(np.abs(finite_differences))
        ),
        "difference_rms": float(
            np.sqrt(np.mean(finite_differences**2))
        ),
        "exact_duplicate_pairs": int(exact_duplicates),
        "near_duplicate_pairs": int(near_duplicates),
        "lag1_correlation": correlation,
        "minimum": float(np.min(signal)),
        "maximum": float(np.max(signal)),
    }


def print_metrics(label, metrics):
    print(f"\n{label}")
    print("-" * 65)

    if metrics is None:
        print("UNAVAILABLE: insufficient valid samples.")
        return

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:30s}: {value:.8f}")
        else:
            print(f"{key:30s}: {value}")


def analyse_recording(bearing_id, condition):
    print("\n" + "=" * 85)
    print(f"BEARING: {bearing_id} | CONDITION: {condition}")
    print("=" * 85)

    path = find_recording(bearing_id, condition)
    recording = load_paderborn_recording(path)

    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    reference = channels["vibration_1"]
    timestamps = np.asarray(reference.timestamps)

    start, end = find_largest_irregular_group(timestamps)

    print(f"File: {path.name}")
    print(f"Transition start index: {start:,}")
    print(f"Transition end index:   {end:,}")
    print(f"Irregular interval count: {end - start:,}")

    windows = {
        "BEFORE": (
            start - WINDOW_SAMPLES,
            start,
        ),
        "DURING": (
            start,
            start + WINDOW_SAMPLES,
        ),
        "AFTER": (
            end,
            end + WINDOW_SAMPLES,
        ),
    }

    for channel_name in CHANNEL_NAMES:
        channel = channels[channel_name]

        signal = np.asarray(channel.data).reshape(-1)
        channel_times = np.asarray(channel.timestamps)

        print("\n" + "#" * 75)
        print(f"CHANNEL: {channel_name}")
        print("#" * 75)

        if signal.size != channel_times.size:
            print("ERROR: signal and timestamp lengths differ.")
            continue

        for label, (window_start, window_end) in windows.items():
            if window_start < 0 or window_end > signal.size:
                print_metrics(label, None)
                continue

            selected_signal = signal[window_start:window_end]
            selected_times = channel_times[window_start:window_end]

            metrics = calculate_sample_metrics(
                selected_signal,
                selected_times,
            )

            print_metrics(label, metrics)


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

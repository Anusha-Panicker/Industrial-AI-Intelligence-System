
from pathlib import Path

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    PROJECT_ROOT
    / "data/raw/paderborn/extracted/K001/K001/N09_M07_F10_K001_1.mat",
    PROJECT_ROOT
    / "data/raw/paderborn/extracted/KA04/KA04/N15_M07_F04_KA04_1.mat",
]

CHANNEL_NAMES = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
]

RELATIVE_DEVIATION_THRESHOLD = 0.05
CONTEXT_SAMPLES = 100


def calculate_signal_statistics(signal: np.ndarray) -> dict[str, float]:
    """Calculate basic statistics for a signal segment."""

    return {
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "rms": float(np.sqrt(np.mean(signal**2))),
        "minimum": float(np.min(signal)),
        "maximum": float(np.max(signal)),
        "max_abs": float(np.max(np.abs(signal))),
    }


def inspect_recording(recording_path: Path) -> None:
    """Inspect signal behaviour around irregular timestamp regions."""

    recording = load_paderborn_recording(recording_path)

    print("\n" + "=" * 95)
    print(f"Bearing: {recording.metadata.bearing_id}")
    print(f"Recording: {recording.metadata.filename}")
    print("=" * 95)

    axis = next(
        axis
        for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    timestamps = axis.timestamps
    intervals = np.diff(timestamps)

    median_interval = float(np.median(intervals))

    relative_deviations = (
        np.abs(intervals - median_interval) / median_interval
    )

    irregular_mask = (
        relative_deviations > RELATIVE_DEVIATION_THRESHOLD
    )

    irregular_indices = np.flatnonzero(irregular_mask)

    if irregular_indices.size == 0:
        print("No irregular intervals found.")
        return

    split_positions = np.where(
        np.diff(irregular_indices) > 1
    )[0] + 1

    groups = np.split(irregular_indices, split_positions)

    channels = {
        channel.name: channel
        for channel in recording.channels
        if channel.name in CHANNEL_NAMES
    }

    for group_number, group in enumerate(groups, start=1):
        first_interval = int(group[0])
        last_interval = int(group[-1])

        # An interval at index i lies between samples i and i + 1.
        region_start = first_interval
        region_end = last_interval + 1

        context_start = max(
            0,
            region_start - CONTEXT_SAMPLES,
        )

        context_end = min(
            timestamps.size,
            region_end + CONTEXT_SAMPLES + 1,
        )

        before_start = context_start
        before_end = region_start

        event_start = region_start
        event_end = region_end + 1

        after_start = event_end
        after_end = context_end

        print(f"\nIRREGULAR REGION {group_number}")
        print("-" * 95)
        print(f"First interval index: {first_interval}")
        print(f"Last interval index: {last_interval}")
        print(f"Number of irregular intervals: {group.size}")
        print(f"Start time: {timestamps[region_start]:.9f} seconds")
        print(f"End time: {timestamps[region_end]:.9f} seconds")
        print(
            f"Observed region duration: "
            f"{timestamps[region_end] - timestamps[region_start]:.9f} seconds"
        )

        for channel_name in CHANNEL_NAMES:
            channel = channels[channel_name]
            signal = channel.data

            before = signal[before_start:before_end]
            event = signal[event_start:event_end]
            after = signal[after_start:after_end]

            print(f"\nChannel: {channel_name}")
            print("-" * 65)

            segments = {
                "Before": before,
                "During": event,
                "After": after,
            }

            for segment_name, segment in segments.items():
                if segment.size == 0:
                    print(f"{segment_name}: insufficient context")
                    continue

                stats = calculate_signal_statistics(segment)

                print(
                    f"{segment_name:<8} "
                    f"Samples={segment.size:<5} "
                    f"Mean={stats['mean']:.8f} "
                    f"Std={stats['std']:.8f} "
                    f"RMS={stats['rms']:.8f} "
                    f"Min={stats['minimum']:.8f} "
                    f"Max={stats['maximum']:.8f}"
                )

            # Compare adjacent sample changes at the region boundaries.
            if region_start > 0 and region_end < signal.size:
                print(
                    "Boundary sample changes: "
                    f"before={signal[region_start] - signal[region_start - 1]:.8f}, "
                    f"after={signal[region_end] - signal[region_end - 1]:.8f}"
                )


def main() -> None:
    for recording_path in RECORDINGS:
        if not recording_path.is_file():
            raise FileNotFoundError(recording_path)

        inspect_recording(recording_path)


if __name__ == "__main__":
    main()


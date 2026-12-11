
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

NOMINAL_FREQUENCY = 64_000
EXPECTED_DURATION = 4.0


def find_recording(bearing_id, condition):
    filename = f"{condition}_{bearing_id}_1.mat"
    matches = list(DATA_ROOT.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one file named {filename}; found {len(matches)}."
        )

    return matches[0]


def audit_recording(bearing_id, condition):
    path = find_recording(bearing_id, condition)
    recording = load_paderborn_recording(path)

    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    vibration = channels["vibration_1"]
    current = channels["phase_current_1"]
    mechanical = channels["speed"]

    timestamps = np.asarray(vibration.timestamps)
    intervals = np.diff(timestamps)

    median_interval = np.median(intervals)

    short_mask = intervals < (0.5 / NOMINAL_FREQUENCY)
    normal_mask = (
        (intervals >= 0.9 / NOMINAL_FREQUENCY)
        & (intervals <= 1.1 / NOMINAL_FREQUENCY)
    )

    expected_samples = round(
        EXPECTED_DURATION * NOMINAL_FREQUENCY
    )

    print("\n" + "=" * 75)
    print(f"{bearing_id} | {condition}")
    print("=" * 75)

    print(f"File: {path.name}")
    print(
        f"Metadata duration: "
        f"{recording.metadata.recording_length_seconds:.6f} s"
    )

    print("\nHOSTSERVICE")
    print("-" * 50)
    print(f"Vibration samples:       {vibration.data.size:,}")
    print(f"Current samples:         {current.data.size:,}")
    print(f"Timestamp count:         {timestamps.size:,}")
    print(f"Expected at 64 kHz:      {expected_samples:,}")
    print(
        f"Difference from expected: "
        f"{vibration.data.size - expected_samples:+,}"
    )
    print(
        f"Median interval:         "
        f"{median_interval * 1_000_000:.6f} us"
    )
    print(
        f"Timestamp duration:      "
        f"{timestamps[-1] - timestamps[0]:.9f} s"
    )
    print(f"Intervals below half nominal: {short_mask.sum():,}")
    print(f"Intervals near nominal:       {normal_mask.sum():,}")

    print("\nMECHANICAL RASTER")
    print("-" * 50)
    print(f"Speed samples:           {mechanical.data.size:,}")
    print(
        f"Speed timestamp duration: "
        f"{mechanical.timestamps[-1] - mechanical.timestamps[0]:.9f} s"
    )

    print("\nMETADATA")
    print("-" * 50)
    print(f"Measurement ID: {recording.metadata.measurement_id}")
    print(f"MATLAB variable: {recording.metadata.matlab_variable}")
    print(f"Start timestamp: {recording.metadata.start_timestamp}")
    print(f"Stop timestamp:  {recording.metadata.stop_timestamp}")


def main():
    for bearing_id, condition in TARGETS:
        try:
            audit_recording(bearing_id, condition)
        except Exception as exc:
            print(f"ERROR: {bearing_id} / {condition}: {exc}")


if __name__ == "__main__":
    main()

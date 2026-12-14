
from pathlib import Path

from ml.preprocessing.paderborn_loader import load_paderborn_recording
from ml.preprocessing.windowing import create_signal_windows


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
)

RECORDINGS = [
    (
        "K001",
        "N09_M07_F10",
        "N09_M07_F10_K001_1.mat",
    ),
    (
        "KI16",
        "N15_M07_F04",
        "N15_M07_F04_KI16_1.mat",
    ),
]

CHANNELS = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
]

WINDOW_SECONDS = 1.0
STEP_SECONDS = 0.5


def audit_recording(
    bearing_id: str,
    condition: str,
    filename: str,
) -> None:
    mat_file = (
        DATA_ROOT
        / bearing_id
        / bearing_id
        / filename
    )

    print("\n" + "=" * 80)
    print(f"Bearing: {bearing_id}")
    print(f"Condition: {condition}")
    print(f"File: {filename}")
    print("=" * 80)

    recording = load_paderborn_recording(mat_file)

    channel_map = {
        channel.name: channel
        for channel in recording.channels
    }

    for channel_name in CHANNELS:
        channel = channel_map[channel_name]

        windows = create_signal_windows(
            channel,
            window_seconds=WINDOW_SECONDS,
            step_seconds=STEP_SECONDS,
        )

        print(f"\nChannel: {channel_name}")
        print(f"Original samples: {channel.data.size}")
        print(f"Generated windows: {len(windows)}")

        for window in windows:
            timing = window.timing_report

            print(
                  f"Window {window.window_index}: "
                  f"start={window.start_timestamp:.6f}s, "
                  f"end={window.end_timestamp:.6f}s, "
                  f"samples={window.sample_count}, "
                  f"actual_duration={window.actual_duration_seconds:.6f}s, "
                  f"observed_rate={window.observed_sampling_rate_hz}, "
                  f"timing={timing.status}, "
                  f"irregular_intervals={timing.irregular_interval_count}, "
                  f"usable={window.is_timing_usable}"
)


def main() -> None:
    for bearing_id, condition, filename in RECORDINGS:
        audit_recording(
            bearing_id,
            condition,
            filename,
        )


if __name__ == "__main__":
    main()


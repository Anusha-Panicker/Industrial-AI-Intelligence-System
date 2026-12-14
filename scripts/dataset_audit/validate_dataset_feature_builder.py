
from __future__ import annotations

from pathlib import Path

from ml.features.dataset_builder import extract_recording_features
from ml.preprocessing.paderborn_loader import load_paderborn_recording


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "paderborn" / "extracted"

CHANNEL_NAMES = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
)

RECORDINGS = (
    {
        "bearing_id": "K001",
        "condition": "N09_M07_F10",
        "filename": "N09_M07_F10_K001_1.mat",
    },
    {
        "bearing_id": "KI16",
        "condition": "N15_M07_F04",
        "filename": "N15_M07_F04_KI16_1.mat",
    },
)


def main() -> None:
    total_features = 0
    total_rejected = 0

    for item in RECORDINGS:
        bearing_id = item["bearing_id"]
        condition = item["condition"]
        filename = item["filename"]

        mat_file = (
            DATA_ROOT
            / bearing_id
            / bearing_id
            / filename
        )

        print("\n" + "=" * 70)
        print(f"Bearing: {bearing_id}")
        print(f"Condition: {condition}")
        print(f"File: {filename}")

        if not mat_file.exists():
            print(f"ERROR: Recording not found: {mat_file}")
            continue

        recording = load_paderborn_recording(mat_file)

        result = extract_recording_features(
            recording,
            operating_condition=condition,
            channel_names=CHANNEL_NAMES,
            window_seconds=1.0,
            step_seconds=0.5,
        )

        total_features += len(result.feature_records)
        total_rejected += len(result.rejected_windows)

        print("\nFeature extraction summary:")

        for channel_name in CHANNEL_NAMES:
            channel_records = [
                record
                for record in result.feature_records
                if record.channel_name == channel_name
            ]

            channel_rejected = [
                record
                for record in result.rejected_windows
                if record.channel_name == channel_name
            ]

            print(f"\nChannel: {channel_name}")
            print(f"  Accepted windows: {len(channel_records)}")
            print(f"  Rejected windows: {len(channel_rejected)}")

            if channel_records:
                first = channel_records[0]

                print(f"  First window RMS: {first.window.features.rms:.6f}")
                print(
                    "  First window crest factor: "
                    f"{first.window.features.crest_factor:.6f}"
                )

            if channel_rejected:
                statuses = sorted(
                    {
                        record.timing_status
                        for record in channel_rejected
                    }
                )
                print(f"  Rejection statuses: {statuses}")

    print("\n" + "=" * 70)
    print("OVERALL SUMMARY")
    print(f"Total accepted feature records: {total_features}")
    print(f"Total rejected windows: {total_rejected}")
    print("=" * 70)


if __name__ == "__main__":
    main()

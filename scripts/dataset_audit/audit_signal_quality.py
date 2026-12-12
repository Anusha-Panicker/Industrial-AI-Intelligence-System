
from pathlib import Path

import pandas as pd

from ml.preprocessing.paderborn_loader import load_paderborn_recording
from ml.preprocessing.signal_validation import validate_signal

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data/raw/paderborn/extracted"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data/interim/paderborn_signal_quality_audit.csv"
)

RECORDINGS = [
    ("K001", "N09_M07_F10"),
    ("KA04", "N15_M07_F04"),
    ("KI16", "N15_M07_F04"),
    ("KA07", "N15_M07_F04"),
]


def main() -> None:
    """Audit signal quality for selected Paderborn recordings."""

    results = []

    for bearing_id, condition in RECORDINGS:
        filename = f"{condition}_{bearing_id}_1.mat"

        mat_path = (
            DATA_ROOT
            / bearing_id
            / bearing_id
            / filename
        )

        print(f"\nAuditing: {filename}")

        recording = load_paderborn_recording(mat_path)

        for channel in recording.channels:
            report = validate_signal(channel)

            timing = report.timing_report

            timing_status = (
                timing.status
                if timing is not None
                else "unavailable"
            )

            warnings_text = " | ".join(report.warnings)
            errors_text = " | ".join(report.integrity_errors)

            results.append({
                "filename": filename,
                "bearing_id": bearing_id,
                "condition": condition,
                "channel": report.channel_name,

                "status": report.status,

                "sample_count": report.sample_count,
                "finite_sample_count": report.finite_sample_count,
                "non_finite_sample_count": (
                    report.non_finite_sample_count
                ),

                "minimum": report.minimum,
                "maximum": report.maximum,
                "mean": report.mean,
                "standard_deviation": report.standard_deviation,
                "rms": report.rms,

                "unique_value_count": report.unique_value_count,
                "constant_signal": report.constant_signal,
                "consecutive_duplicate_count": (
                    report.consecutive_duplicate_count
                ),

                "timestamp_count": report.timestamp_count,
                "timestamp_length_matches": (
                    report.timestamp_length_matches
                ),

                "timing_status": timing_status,

                "warnings": warnings_text,
                "integrity_errors": errors_text,

                "estimated_sampling_rate_hz": (
                timing.estimated_sampling_rate_hz
                if timing is not None
                else None
                ),
                "irregular_interval_count": (
                timing.irregular_interval_count
                if timing is not None
                else None
           ),
            })

            print(
                f"  {report.channel_name:25} "
                f"status={report.status:8} "
                f"samples={report.sample_count:>8} "
                f"warnings={len(report.warnings)} "
                f"errors={len(report.integrity_errors)}"
            )

            for warning in report.warnings:
                print(f"      WARNING: {warning}")

            for error in report.integrity_errors:
                print(f"      ERROR: {error}")

            if timing is not None:
                print(
                    f"      TIMING: {timing_status}"
                )

    df = pd.DataFrame(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\nAUDIT SUMMARY")
    print("=" * 65)

    print("Recordings:", len(RECORDINGS))
    print("Channels audited:", len(df))

    print("\nStatus distribution:")
    print(df["status"].value_counts(dropna=False))

    print("\nTiming status distribution:")
    print(df["timing_status"].value_counts(dropna=False))

    print("\nChannels with warnings:")
    print(
        df.groupby("channel")["warnings"]
        .apply(lambda values: values.ne("").sum())
        .sort_values(ascending=False)
    )

    print("\nChannels with integrity errors:")
    print(
        df.groupby("channel")["integrity_errors"]
        .apply(lambda values: values.ne("").sum())
        .sort_values(ascending=False)
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

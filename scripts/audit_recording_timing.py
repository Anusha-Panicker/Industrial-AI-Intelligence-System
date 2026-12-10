
from pathlib import Path

from ml.preprocessing.paderborn_loader import load_paderborn_recording
from ml.preprocessing.timing_validation import validate_time_axis


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RECORDINGS = [
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "K001"
    / "K001"
    / "N09_M07_F10_K001_1.mat",
    PROJECT_ROOT
    / "data"
    / "raw"
    / "paderborn"
    / "extracted"
    / "KA04"
    / "KA04"
    / "N15_M07_F04_KA04_1.mat",
]

RELATIVE_DEVIATION_THRESHOLD = 0.05


def audit_recording(mat_file: Path) -> None:
    """Audit timestamp quality for every time axis in a recording."""

    recording = load_paderborn_recording(mat_file)

    print("\n" + "=" * 90)
    print(f"BEARING: {recording.metadata.bearing_id}")
    print(f"RECORDING: {recording.metadata.filename}")
    print("=" * 90)

    for axis in recording.time_axes:
        report = validate_time_axis(
            axis,
            relative_deviation_threshold=RELATIVE_DEVIATION_THRESHOLD,
        )

        print(f"\nTime axis: X{axis.index} ({report.raster})")
        print("-" * 60)
        print(f"Samples: {report.sample_count}")
        print(f"Finite timestamps: {report.is_finite}")
        print(f"Strictly increasing: {report.is_strictly_increasing}")
        print(f"Status: {report.status}")

        if report.median_interval_seconds is None:
            print("Interval statistics unavailable.")
            continue

        print(
            f"Mean interval: "
            f"{report.mean_interval_seconds * 1e6:.6f} microseconds"
        )
        print(
            f"Median interval: "
            f"{report.median_interval_seconds * 1e6:.6f} microseconds"
        )
        print(
            f"Minimum interval: "
            f"{report.minimum_interval_seconds * 1e6:.6f} microseconds"
        )
        print(
            f"Maximum interval: "
            f"{report.maximum_interval_seconds * 1e6:.6f} microseconds"
        )
        print(
            f"Estimated sampling rate: "
            f"{report.estimated_sampling_rate_hz:.3f} Hz"
        )
        print(
            f"Interval standard deviation: "
            f"{report.interval_std_seconds * 1e6:.6f} microseconds"
        )
        print(
            f"Maximum relative deviation: "
            f"{report.maximum_relative_deviation:.6%}"
        )
        print(
            f"Irregular intervals (> "
            f"{RELATIVE_DEVIATION_THRESHOLD:.0%}): "
            f"{report.irregular_interval_count}"
        )


def main() -> None:
    """Audit all configured recordings."""

    for mat_file in RECORDINGS:
        if not mat_file.is_file():
            raise FileNotFoundError(
                f"Recording not found: {mat_file}"
            )

        audit_recording(mat_file)


if __name__ == "__main__":
    main()

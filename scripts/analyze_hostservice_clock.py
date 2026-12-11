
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

NOMINAL_SAMPLING_RATE = 64_000.0
NOMINAL_INTERVAL = 1.0 / NOMINAL_SAMPLING_RATE


def analyze_recording(path: Path) -> None:
    recording = load_paderborn_recording(path)

    axis = next(
        axis for axis in recording.time_axes
        if axis.raster == "HostService"
    )

    timestamps = axis.timestamps

    intervals = np.diff(timestamps)

    expected_intervals = np.full_like(
        intervals,
        NOMINAL_INTERVAL,
    )

    deviations = intervals - expected_intervals

    print("\n" + "=" * 80)
    print(f"Bearing: {recording.metadata.bearing_id}")
    print(f"Recording: {recording.metadata.filename}")
    print("=" * 80)

    print(f"Samples: {timestamps.size}")
    print(f"Nominal sampling rate: {NOMINAL_SAMPLING_RATE:.0f} Hz")
    print(f"Nominal interval: {NOMINAL_INTERVAL * 1e6:.6f} us")

    print("\nINTERVAL COMPARISON")
    print("-" * 80)

    print(
        f"Mean interval: {np.mean(intervals) * 1e6:.6f} us"
    )
    print(
        f"Median interval: {np.median(intervals) * 1e6:.6f} us"
    )
    print(
        f"Mean deviation from nominal: "
        f"{np.mean(deviations) * 1e6:.6f} us"
    )
    print(
        f"Median absolute deviation from nominal: "
        f"{np.median(np.abs(deviations)) * 1e6:.6f} us"
    )

    print("\nTIMESTAMP SPAN")
    print("-" * 80)

    print(
        f"Observed duration: "
        f"{timestamps[-1] - timestamps[0]:.9f} seconds"
    )

    print(
        f"Duration expected at nominal rate: "
        f"{(timestamps.size - 1) / NOMINAL_SAMPLING_RATE:.9f} seconds"
    )

    print("\nINTERVAL CATEGORIES")
    print("-" * 80)

    non_finite = ~np.isfinite(intervals)
    finite = np.isfinite(intervals)

    nonpositive = finite & (intervals <= 0)

    short = (
        finite
        & (intervals > 0)
        & (intervals < NOMINAL_INTERVAL * 0.5)
    )

    below_nominal = (
        finite
        & (intervals >= NOMINAL_INTERVAL * 0.5)
        & (intervals < NOMINAL_INTERVAL * 0.9)
    )

    near_nominal = (
        finite
        & (intervals >= NOMINAL_INTERVAL * 0.9)
        & (intervals <= NOMINAL_INTERVAL * 1.1)
    )

    long = (
        finite
        & (intervals > NOMINAL_INTERVAL * 1.1)
    )

    categories = {
        "Non-finite intervals": non_finite,
        "Non-positive intervals": nonpositive,
        "Short intervals (<50%)": short,
        "Below nominal (50%-90%)": below_nominal,
        "Near nominal (90%-110%)": near_nominal,
        "Long intervals (>110%)": long,
    }

    print("\nInterval classification:")
    classified_count = 0

    for label, mask in categories.items():
        count = int(np.count_nonzero(mask))
        classified_count += count
        percentage = count / intervals.size * 100

        print(f"{label}: {count:,} ({percentage:.4f}%)")

    print(f"\nTotal intervals: {intervals.size:,}")
    print(f"Classified intervals: {classified_count:,}")

    if classified_count != intervals.size:
        raise RuntimeError(
            "Interval classification is incomplete."
        )

    print("Classification check: PASSED")



def main() -> None:
    for path in RECORDINGS:
        if not path.is_file():
            raise FileNotFoundError(path)

        analyze_recording(path)


if __name__ == "__main__":
    main()

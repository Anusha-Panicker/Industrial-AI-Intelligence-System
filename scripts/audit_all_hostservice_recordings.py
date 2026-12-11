
import csv
import re
from pathlib import Path

import numpy as np

from ml.preprocessing.paderborn_loader import load_paderborn_recording


DATA_ROOT = Path("data/raw/paderborn/extracted")
OUTPUT_PATH = Path(
    "data/interim/paderborn_complete_hostservice_audit.csv"
)

NOMINAL_FREQUENCY = 64_000
SHORT_INTERVAL_THRESHOLD = 0.5 / NOMINAL_FREQUENCY
IRREGULAR_THRESHOLD = 0.05

FILENAME_PATTERN = re.compile(
    r"^(N\d+_M\d+_F\d+)_(K[AIB]?\d+|K\d+)_([1-9]\d*)\.mat$"
)


def audit_recording(path):
    recording = load_paderborn_recording(path)

    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    channel = channels["vibration_1"]
    timestamps = np.asarray(channel.timestamps, dtype=float)
    signal = np.asarray(channel.data)

    intervals = np.diff(timestamps)

    finite = np.isfinite(intervals)
    positive = finite & (intervals > 0)

    if not np.any(positive):
        raise ValueError("No valid positive timestamp intervals.")

    valid_intervals = intervals[positive]
    median_interval = float(np.median(valid_intervals))

    short = intervals < SHORT_INTERVAL_THRESHOLD

    irregular = (
        np.abs(intervals - median_interval) / median_interval
        > IRREGULAR_THRESHOLD
    )

    short_indices = np.flatnonzero(short)
    groups = (
        np.split(
            short_indices,
            np.where(np.diff(short_indices) != 1)[0] + 1,
        )
        if short_indices.size
        else []
    )

    largest_group = max(
        (len(group) for group in groups),
        default=0,
    )

    return {
        "filename": path.name,
        "bearing_id": recording.metadata.bearing_id,
        "measurement_id": recording.metadata.measurement_id,
        "condition": path.name.split("_")[0]
        + "_"
        + path.name.split("_")[1]
        + "_"
        + path.name.split("_")[2],
        "recording_number": int(
            FILENAME_PATTERN.match(path.name).group(3)
        ),
        "sample_count": int(signal.size),
        "timestamp_count": int(timestamps.size),
        "duration_seconds": float(
            timestamps[-1] - timestamps[0]
        ),
        "median_interval_us": median_interval * 1_000_000,
        "estimated_median_frequency_hz": (
            1.0 / median_interval
        ),
        "short_interval_count": int(short.sum()),
        "short_interval_percentage": (
            float(short.mean()) * 100
        ),
        "irregular_interval_count": int(irregular.sum()),
        "irregular_interval_percentage": (
            float(irregular.mean()) * 100
        ),
        "short_interval_group_count": len(groups),
        "largest_short_interval_group": largest_group,
        "nonfinite_interval_count": int((~finite).sum()),
        "nonpositive_interval_count": int(
            (finite & (intervals <= 0)).sum()
        ),
    }


def main():
    paths = sorted(DATA_ROOT.rglob("*.mat"))

    print(f"Discovered MATLAB files: {len(paths):,}")

    rows = []
    failures = []

    for index, path in enumerate(paths, start=1):
        match = FILENAME_PATTERN.match(path.name)

        if not match:
            continue

        try:
            rows.append(audit_recording(path))
        except Exception as exc:
            failures.append((path.name, str(exc)))

        if index % 100 == 0 or index == len(paths):
            print(
                f"Processed {index:,}/{len(paths):,} files | "
                f"Successful: {len(rows):,} | "
                f"Failed: {len(failures):,}"
            )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        with OUTPUT_PATH.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=list(rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(rows)

    print("\n" + "=" * 75)
    print("COMPLETE DATASET AUDIT")
    print("=" * 75)
    print(f"Successful recordings: {len(rows):,}")
    print(f"Failed recordings:     {len(failures):,}")
    print(f"CSV output:            {OUTPUT_PATH}")

    if rows:
        percentages = np.array(
            [row["short_interval_percentage"] for row in rows]
        )

        affected = sum(
            row["short_interval_count"] > 0
            for row in rows
        )

        print(f"Recordings with short intervals: {affected:,}")
        print(f"Mean short interval percentage:  {percentages.mean():.6f}%")
        print(f"Median short interval percentage: {np.median(percentages):.6f}%")
        print(f"Maximum short interval percentage: {percentages.max():.6f}%")

    if failures:
        print("\nFIRST 20 FAILURES")

        for filename, error in failures[:20]:
            print(f"{filename}: {error}")


if __name__ == "__main__":
    main()

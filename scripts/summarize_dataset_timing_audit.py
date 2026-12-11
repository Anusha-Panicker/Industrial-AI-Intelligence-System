
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/interim/paderborn_hostservice_timing_audit.csv"
)


def summarize_group(label: str, rows: list[dict]) -> None:
    """Print summary statistics for a group of recordings."""

    if not rows:
        print(f"\n{label}: No recordings found.")
        return

    percentages = np.array(
        [float(row["irregular_percentage"]) for row in rows]
    )

    affected = sum(
        int(row["irregular_intervals"]) > 0
        for row in rows
    )

    total_intervals = sum(
        int(row["total_intervals"])
        for row in rows
    )

    total_irregular = sum(
        int(row["irregular_intervals"])
        for row in rows
    )

    weighted_percentage = (
        total_irregular / total_intervals * 100
        if total_intervals
        else 0.0
    )

    print(f"\n{label}")
    print("-" * 85)
    print(f"Recordings: {len(rows)}")
    print(f"Recordings with irregular intervals: {affected}")
    print(f"Mean irregular percentage: {np.mean(percentages):.6f}%")
    print(f"Median irregular percentage: {np.median(percentages):.6f}%")
    print(f"Maximum irregular percentage: {np.max(percentages):.6f}%")
    print(f"Weighted irregular percentage: {weighted_percentage:.6f}%")


def main() -> None:
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(INPUT_PATH)

    with INPUT_PATH.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    successful_rows = [
        row for row in rows
        if row["status"] == "success"
    ]

    by_condition = defaultdict(list)
    by_bearing = defaultdict(list)

    for row in successful_rows:
        by_condition[row["condition"]].append(row)
        by_bearing[row["bearing_id"]].append(row)

    print("=" * 85)
    print("PADERBORN HOSTSERVICE TIMING AUDIT SUMMARY")
    print("=" * 85)

    summarize_group("OVERALL", successful_rows)

    print("\n\nOPERATING CONDITION COMPARISON")

    for condition in sorted(by_condition):
        summarize_group(
            condition,
            by_condition[condition],
        )

    print("\n\nBEARING COMPARISON")

    bearing_results = []

    for bearing, bearing_rows in by_bearing.items():
        values = [
            float(row["irregular_percentage"])
            for row in bearing_rows
        ]

        bearing_results.append(
            (
                bearing,
                len(bearing_rows),
                sum(
                    int(row["irregular_intervals"]) > 0
                    for row in bearing_rows
                ),
                float(np.mean(values)),
                max(values),
            )
        )

    print(
        f"{'Bearing':<12}"
        f"{'Recordings':<14}"
        f"{'Affected':<12}"
        f"{'Mean (%)':<16}"
        f"{'Maximum (%)':<16}"
    )

    for result in sorted(
        bearing_results,
        key=lambda item: item[3],
        reverse=True,
    ):
        print(
            f"{result[0]:<12}"
            f"{result[1]:<14}"
            f"{result[2]:<12}"
            f"{result[3]:<16.6f}"
            f"{result[4]:<16.6f}"
        )

    print("\n\nTOP 15 RECORDINGS BY IRREGULAR INTERVAL PERCENTAGE")

    top_rows = sorted(
        successful_rows,
        key=lambda row: float(row["irregular_percentage"]),
        reverse=True,
    )[:15]

    for row in top_rows:
        print(
            f"{row['bearing_id']:<8} "
            f"{row['condition']:<14} "
            f"{float(row['irregular_percentage']):.6f}% "
            f"Groups={row['irregular_group_count']} "
            f"Largest group={row['largest_group_count']}"
        )


if __name__ == "__main__":
    main()

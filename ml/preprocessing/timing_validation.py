
from dataclasses import dataclass

import numpy as np

from ml.preprocessing.paderborn_loader import TimeAxis


@dataclass(frozen=True)
class TimingQualityReport:
    """Summary of timestamp quality for one time axis."""

    raster: str
    sample_count: int
    is_finite: bool
    is_strictly_increasing: bool
    mean_interval_seconds: float | None
    median_interval_seconds: float | None
    minimum_interval_seconds: float | None
    maximum_interval_seconds: float | None
    estimated_sampling_rate_hz: float | None
    interval_std_seconds: float | None
    maximum_relative_deviation: float | None
    irregular_interval_count: int
    status: str


def validate_time_axis(
    time_axis: TimeAxis,
    relative_deviation_threshold: float = 0.05,
) -> TimingQualityReport:
    """Assess timestamp validity and interval regularity."""

    if relative_deviation_threshold < 0:
        raise ValueError(
            "Relative deviation threshold must be non-negative."
        )

    timestamps = np.asarray(
        time_axis.timestamps,
        dtype=np.float64,
    ).reshape(-1)

    sample_count = timestamps.size

    if sample_count == 0:
        return TimingQualityReport(
            raster=time_axis.raster,
            sample_count=0,
            is_finite=False,
            is_strictly_increasing=False,
            mean_interval_seconds=None,
            median_interval_seconds=None,
            minimum_interval_seconds=None,
            maximum_interval_seconds=None,
            estimated_sampling_rate_hz=None,
            interval_std_seconds=None,
            maximum_relative_deviation=None,
            irregular_interval_count=0,
            status="invalid_empty",
        )

    is_finite = bool(np.all(np.isfinite(timestamps)))

    if not is_finite:
        return TimingQualityReport(
            raster=time_axis.raster,
            sample_count=sample_count,
            is_finite=False,
            is_strictly_increasing=False,
            mean_interval_seconds=None,
            median_interval_seconds=None,
            minimum_interval_seconds=None,
            maximum_interval_seconds=None,
            estimated_sampling_rate_hz=None,
            interval_std_seconds=None,
            maximum_relative_deviation=None,
            irregular_interval_count=0,
            status="invalid_non_finite",
        )

    if sample_count < 2:
        return TimingQualityReport(
            raster=time_axis.raster,
            sample_count=sample_count,
            is_finite=True,
            is_strictly_increasing=False,
            mean_interval_seconds=None,
            median_interval_seconds=None,
            minimum_interval_seconds=None,
            maximum_interval_seconds=None,
            estimated_sampling_rate_hz=None,
            interval_std_seconds=None,
            maximum_relative_deviation=None,
            irregular_interval_count=0,
            status="insufficient_samples",
        )

    intervals = np.diff(timestamps)

    is_strictly_increasing = bool(
        np.all(intervals > 0)
    )

    if not is_strictly_increasing:
        return TimingQualityReport(
            raster=time_axis.raster,
            sample_count=sample_count,
            is_finite=True,
            is_strictly_increasing=False,
            mean_interval_seconds=None,
            median_interval_seconds=None,
            minimum_interval_seconds=None,
            maximum_interval_seconds=None,
            estimated_sampling_rate_hz=None,
            interval_std_seconds=None,
            maximum_relative_deviation=None,
            irregular_interval_count=0,
            status="invalid_non_monotonic",
        )

    mean_interval = float(np.mean(intervals))
    median_interval = float(np.median(intervals))
    minimum_interval = float(np.min(intervals))
    maximum_interval = float(np.max(intervals))
    interval_std = float(np.std(intervals))

    estimated_sampling_rate = 1.0 / median_interval

    relative_deviations = (
        np.abs(intervals - median_interval) / median_interval
    )

    maximum_relative_deviation = float(
        np.max(relative_deviations)
    )

    irregular_interval_count = int(
        np.count_nonzero(
            relative_deviations > relative_deviation_threshold
        )
    )

    status = (
        "valid_regular"
        if irregular_interval_count == 0
        else "valid_irregular"
    )

    return TimingQualityReport(
        raster=time_axis.raster,
        sample_count=sample_count,
        is_finite=True,
        is_strictly_increasing=True,
        mean_interval_seconds=mean_interval,
        median_interval_seconds=median_interval,
        minimum_interval_seconds=minimum_interval,
        maximum_interval_seconds=maximum_interval,
        estimated_sampling_rate_hz=estimated_sampling_rate,
        interval_std_seconds=interval_std,
        maximum_relative_deviation=maximum_relative_deviation,
        irregular_interval_count=irregular_interval_count,
        status=status,
    )

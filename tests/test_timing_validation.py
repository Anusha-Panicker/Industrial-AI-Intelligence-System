
import numpy as np
import pytest

from ml.preprocessing.paderborn_loader import TimeAxis
from ml.preprocessing.timing_validation import validate_time_axis


def create_time_axis(
    timestamps: list[float],
    raster: str = "Test_1kHz",
) -> TimeAxis:
    """Create a time axis for unit testing."""

    return TimeAxis(
        index=1,
        raster=raster,
        timestamps=np.asarray(timestamps, dtype=np.float64),
    )


def test_regular_timestamps() -> None:
    axis = create_time_axis(
        [0.0, 0.001, 0.002, 0.003, 0.004]
    )

    report = validate_time_axis(axis)

    assert report.status == "valid_regular"
    assert report.is_finite
    assert report.is_strictly_increasing
    assert report.sample_count == 5
    assert report.estimated_sampling_rate_hz == pytest.approx(1000.0)
    assert report.irregular_interval_count == 0


def test_irregular_timestamps() -> None:
    axis = create_time_axis(
        [0.0, 0.001, 0.002, 0.004, 0.005]
    )

    report = validate_time_axis(axis)

    assert report.status == "valid_irregular"
    assert report.is_strictly_increasing
    assert report.irregular_interval_count > 0
    assert report.maximum_relative_deviation > 0.05


def test_duplicate_timestamps() -> None:
    axis = create_time_axis(
        [0.0, 0.001, 0.001, 0.002]
    )

    report = validate_time_axis(axis)

    assert report.status == "invalid_non_monotonic"
    assert not report.is_strictly_increasing


def test_decreasing_timestamps() -> None:
    axis = create_time_axis(
        [0.0, 0.002, 0.001, 0.003]
    )

    report = validate_time_axis(axis)

    assert report.status == "invalid_non_monotonic"
    assert not report.is_strictly_increasing


def test_nan_timestamps() -> None:
    axis = create_time_axis(
        [0.0, 0.001, float("nan"), 0.003]
    )

    report = validate_time_axis(axis)

    assert report.status == "invalid_non_finite"
    assert not report.is_finite


def test_empty_timestamps() -> None:
    axis = create_time_axis([])

    report = validate_time_axis(axis)

    assert report.status == "invalid_empty"
    assert report.sample_count == 0


def test_single_timestamp() -> None:
    axis = create_time_axis([0.0])

    report = validate_time_axis(axis)

    assert report.status == "insufficient_samples"
    assert report.sample_count == 1
    assert report.estimated_sampling_rate_hz is None


def test_negative_deviation_threshold_raises_error() -> None:
    axis = create_time_axis(
        [0.0, 0.001, 0.002]
    )

    with pytest.raises(ValueError):
        validate_time_axis(
            axis,
            relative_deviation_threshold=-0.1,
        )

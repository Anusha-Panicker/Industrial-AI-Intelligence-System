
from types import SimpleNamespace

import numpy as np
import pytest

from ml.preprocessing.signal_validation import validate_signal


def make_channel(
    data,
    timestamps=None,
    name="vibration_1",
):
    data = np.asarray(data, dtype=float)

    if timestamps is None:
        timestamps = np.arange(data.size, dtype=float)

    return SimpleNamespace(
        name=name,
        data=data,
        timestamps=np.asarray(timestamps, dtype=float),
        raster="TestRaster",
        time_axis_index=1,
    )


def test_valid_signal():
    channel = make_channel([1.0, 2.0, 3.0, 4.0])

    report = validate_signal(channel)

    assert report.status == "valid"
    assert report.sample_count == 4
    assert report.non_finite_sample_count == 0
    assert report.minimum == 1.0
    assert report.maximum == 4.0


def test_detects_nan_and_infinity():
    channel = make_channel([1.0, np.nan, np.inf, 4.0])

    report = validate_signal(channel)

    assert report.status == "invalid"
    assert report.non_finite_sample_count == 2


def test_detects_constant_signal():
    channel = make_channel([5.0, 5.0, 5.0, 5.0])

    report = validate_signal(channel)

    assert report.constant_signal is True
    assert report.status == "warning"


def test_detects_consecutive_duplicates():
    channel = make_channel([1.0, 1.0, 2.0, 2.0, 3.0])

    report = validate_signal(channel)

    assert report.consecutive_duplicate_count == 2


def test_detects_timestamp_length_mismatch():
    channel = make_channel(
        [1.0, 2.0, 3.0],
        timestamps=[0.0, 1.0],
    )

    report = validate_signal(channel)

    assert report.status == "invalid"
    assert report.timestamp_length_matches is False


def test_empty_signal():
    channel = make_channel([])

    report = validate_signal(channel)

    assert report.status == "empty"
    assert report.sample_count == 0


def test_potential_clipping_indicator():
    channel = make_channel(
        [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0]
    )

    report = validate_signal(
        channel,
        clipping_tolerance=0.25,
    )

    assert any(
        "Potential clipping indicator" in warning
        for warning in report.warnings
    )


def test_invalid_clipping_tolerance():
    channel = make_channel([1.0, 2.0])

    with pytest.raises(ValueError):
        validate_signal(channel, clipping_tolerance=1.5)


def test_irregular_timestamps_produce_warning():
    channel = make_channel(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        timestamps=[0.0, 1.0, 2.0, 3.5, 4.5],
    )

    report = validate_signal(channel)

    assert report.status == "warning"
    assert report.timing_report is not None
    assert report.timing_report.status == "valid_irregular"
    assert any(
        "sampling irregularity" in warning
        for warning in report.warnings
    )


def test_non_monotonic_timestamps_produce_invalid_status():
    channel = make_channel(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        timestamps=[0.0, 1.0, 2.0, 1.5, 4.0],
    )

    report = validate_signal(channel)

    assert report.status == "invalid"
    assert report.timing_report is not None
    assert report.timing_report.status == "invalid_non_monotonic"
    assert len(report.integrity_errors) > 0


def test_timestamp_length_mismatch_produces_invalid_status():
    channel = make_channel(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        timestamps=[0.0, 1.0, 2.0],
    )

    report = validate_signal(channel)

    assert report.status == "invalid"
    assert report.timing_report is None
    assert any(
        "length" in error.lower()
        for error in report.integrity_errors
    )

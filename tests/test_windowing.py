
from types import SimpleNamespace

import numpy as np
import pytest

from ml.preprocessing.windowing import create_signal_windows


def make_channel(data, timestamps):
    return SimpleNamespace(
        name="vibration_1",
        data=np.asarray(data, dtype=np.float64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        raster="TestRaster",
        time_axis_index=1,
    )


def test_creates_correct_number_of_windows():
    timestamps = np.arange(0.0, 5.0, 0.1)
    channel = make_channel(np.arange(timestamps.size), timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=2.0,
        step_seconds=2.0,
    )

    assert len(windows) == 2
    assert windows[0].window_index == 0
    assert windows[1].window_index == 1


def test_preserves_original_samples_and_timestamps():
    timestamps = np.arange(0.0, 4.0, 0.1)
    data = np.sin(2 * np.pi * timestamps)
    channel = make_channel(data, timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=2.0,
        step_seconds=2.0,
    )

    np.testing.assert_array_equal(
        windows[0].data,
        data[:20],
    )

    np.testing.assert_array_equal(
        windows[0].timestamps,
        timestamps[:20],
    )


def test_creates_overlapping_windows():
    timestamps = np.arange(0.0, 5.0, 0.1)
    channel = make_channel(np.arange(timestamps.size), timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=2.0,
        step_seconds=1.0,
    )

    assert len(windows) == 3

    assert windows[0].start_sample_index == 0
    assert windows[1].start_sample_index == 10
    assert windows[2].start_sample_index == 20

    assert windows[0].start_sample_index < windows[1].stop_sample_index


def test_regular_window_has_usable_timing():
    timestamps = np.arange(0.0, 5.0, 0.1)
    channel = make_channel(np.ones(timestamps.size), timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=2.0,
        step_seconds=2.0,
    )

    assert windows[0].timing_report.status == "valid_regular"
    assert windows[0].is_timing_usable is True


def test_irregular_window_is_retained_but_flagged():
    timestamps = np.arange(0.0, 10.0, 1.0)
    timestamps[3] += 0.2

    channel = make_channel(np.arange(timestamps.size), timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=5.0,
        step_seconds=5.0,
    )

    assert len(windows) == 1
    assert windows[0].timing_report.status == "valid_irregular"
    assert windows[0].is_timing_usable is False


@pytest.mark.parametrize(
    ("window_seconds", "step_seconds"),
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 0.0),
        (1.0, -1.0),
    ],
)
def test_rejects_invalid_window_parameters(window_seconds, step_seconds):
    timestamps = np.arange(0.0, 5.0, 0.1)
    channel = make_channel(np.ones(timestamps.size), timestamps)

    with pytest.raises(ValueError):
        create_signal_windows(
            channel,
            window_seconds=window_seconds,
            step_seconds=step_seconds,
        )


def test_rejects_mismatched_signal_and_timestamp_lengths():
    channel = make_channel(
        data=[1.0, 2.0, 3.0],
        timestamps=[0.0, 1.0],
    )

    with pytest.raises(ValueError, match="lengths do not match"):
        create_signal_windows(
            channel,
            window_seconds=1.0,
            step_seconds=1.0,
        )


def test_rejects_non_monotonic_timestamps():
    channel = make_channel(
        data=[1.0, 2.0, 3.0, 4.0],
        timestamps=[0.0, 1.0, 0.5, 3.0],
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        create_signal_windows(
            channel,
            window_seconds=1.0,
            step_seconds=1.0,
        )


def test_includes_final_window_with_subsample_boundary_difference():
    timestamps = np.arange(0.0, 4.0, 0.1)
    timestamps[-1] = 3.999995

    channel = make_channel(
        np.arange(timestamps.size),
        timestamps,
    )

    windows = create_signal_windows(
        channel,
        window_seconds=1.0,
        step_seconds=0.5,
    )

    assert len(windows) == 7
    assert windows[-1].start_timestamp >= 3.0
    assert windows[-1].timestamps[-1] == timestamps[-1]
    assert windows[-1].sample_count > 0


def test_window_reports_actual_duration_and_sampling_rate():
    timestamps = np.arange(0.0, 2.0, 0.01)
    channel = make_channel(
        np.ones(timestamps.size),
        timestamps,
    )

    windows = create_signal_windows(
        channel,
        window_seconds=1.0,
        step_seconds=1.0,
    )

    assert windows[0].actual_duration_seconds == pytest.approx(0.99)
    assert windows[0].observed_sampling_rate_hz == pytest.approx(100.0)
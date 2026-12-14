
import numpy as np
import pytest

from ml.features.feature_pipeline import extract_window_features
from ml.preprocessing.windowing import create_signal_windows
from ml.preprocessing.paderborn_loader import MeasurementChannel


def make_channel(
    data: np.ndarray,
    timestamps: np.ndarray,
) -> MeasurementChannel:
    return MeasurementChannel(
        name="vibration_1",
        raster="HostService",
        data=data,
        time_axis_index=2,
        timestamps=timestamps,
    )


def test_extracts_features_from_regular_window():
    timestamps = np.arange(0.0, 2.0, 0.01)
    signal = np.sin(2 * np.pi * 10 * timestamps)

    channel = make_channel(signal, timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=1.0,
        step_seconds=1.0,
    )

    record = extract_window_features(windows[0])

    assert record.window_index == 0
    assert record.sample_count == 100
    assert record.timing_status == "valid_regular"
    assert record.features.rms > 0
    assert record.features.crest_factor > 1




def test_rejects_irregular_window():
    # Start with uniform 10 ms intervals.
    intervals = np.full(199, 0.01)

    # Introduce 20 consecutive 20 ms intervals.
    intervals[50:70] = 0.02

    # Cumulative sum guarantees strictly increasing timestamps.
    timestamps = np.concatenate(([0.0], np.cumsum(intervals)))

    signal = np.sin(2 * np.pi * 10 * timestamps)
    channel = make_channel(signal, timestamps)

    windows = create_signal_windows(
        channel,
        window_seconds=1.0,
        step_seconds=1.0,
    )

    assert windows[0].timing_report.status == "valid_irregular"

    with pytest.raises(ValueError, match="timing status"):
        extract_window_features(windows[0])


import numpy as np
import pytest

from ml.features.dataset_builder import extract_recording_features
from ml.preprocessing.paderborn_loader import (
    BearingRecording,
    MeasurementChannel,
    RecordingMetadata,
    TimeAxis,
)


def make_recording() -> BearingRecording:
    timestamps = np.arange(0.0, 4.0, 0.001)
    signal = np.sin(2 * np.pi * 50 * timestamps)

    time_axis = TimeAxis(
        index=2,
        raster="HostService",
        timestamps=timestamps,
    )

    channels = (
        MeasurementChannel(
            name="vibration_1",
            raster="HostService",
            data=signal,
            time_axis_index=2,
            timestamps=timestamps,
        ),
    )

    metadata = RecordingMetadata(
        filename="N09_M07_F10_K001_1.mat",
        bearing_id="K001",
        matlab_variable="N09_M07_F10_K001_1",
        measurement_id=22,
        revision_major=2,
        revision_minor=1,
        date_time="17.09.2015 19:51:22",
        recording_length_seconds=4.0,
        start_timestamp=0.0,
        stop_timestamp=3.999,
    )

    return BearingRecording(
        metadata=metadata,
        time_axes=(time_axis,),
        channels=channels,
    )


def test_extracts_features_from_recording():
    recording = make_recording()

    result = extract_recording_features(
        recording,
        operating_condition="N09_M07_F10",
        channel_names=("vibration_1",),
        window_seconds=1.0,
        step_seconds=1.0,
    )

    assert len(result.feature_records) == 3
    assert len(result.rejected_windows) == 0

    first = result.feature_records[0]

    assert first.bearing_id == "K001"
    assert first.operating_condition == "N09_M07_F10"
    assert first.channel_name == "vibration_1"
    assert first.recording_filename == "N09_M07_F10_K001_1.mat"
    assert first.window.features.rms > 0


def test_rejects_missing_channel():
    recording = make_recording()

    with pytest.raises(ValueError, match="not found"):
        extract_recording_features(
            recording,
            operating_condition="N09_M07_F10",
            channel_names=("phase_current_1",),
        )


def test_rejects_irregular_windows_and_preserves_audit():
    timestamps = np.arange(0.0, 4.0, 0.001)

    intervals = np.diff(timestamps)
    intervals[100:150] = 0.002
    timestamps = np.concatenate(([0.0], np.cumsum(intervals)))

    signal = np.sin(2 * np.pi * 50 * timestamps)

    time_axis = TimeAxis(
        index=2,
        raster="HostService",
        timestamps=timestamps,
    )

    channel = MeasurementChannel(
        name="vibration_1",
        raster="HostService",
        data=signal,
        time_axis_index=2,
        timestamps=timestamps,
    )

    recording = make_recording()

    recording = BearingRecording(
        metadata=recording.metadata,
        time_axes=(time_axis,),
        channels=(channel,),
    )

    result = extract_recording_features(
        recording,
        operating_condition="N09_M07_F10",
        channel_names=("vibration_1",),
        window_seconds=1.0,
        step_seconds=1.0,
    )

    assert len(result.rejected_windows) >= 1

    rejected = result.rejected_windows[0]

    assert rejected.bearing_id == "K001"
    assert rejected.channel_name == "vibration_1"
    assert rejected.timing_status == "valid_irregular"
    assert rejected.reason

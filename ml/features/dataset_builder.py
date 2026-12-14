
from __future__ import annotations

from dataclasses import dataclass

from ml.features.feature_pipeline import (
    WindowFeatureRecord,
    extract_window_features,
)
from ml.preprocessing.paderborn_loader import BearingRecording
from ml.preprocessing.windowing import create_signal_windows


@dataclass(frozen=True)
class DatasetFeatureRecord:
    """Feature record with bearing and recording provenance."""

    bearing_id: str
    operating_condition: str
    recording_filename: str
    channel_name: str
    window: WindowFeatureRecord


@dataclass(frozen=True)
class RejectedWindowRecord:
    """Metadata explaining why a signal window was excluded."""

    bearing_id: str
    operating_condition: str
    recording_filename: str
    channel_name: str
    window_index: int
    timing_status: str
    reason: str


@dataclass(frozen=True)
class RecordingFeatureResult:
    """Feature extraction results for one recording."""

    feature_records: tuple[DatasetFeatureRecord, ...]
    rejected_windows: tuple[RejectedWindowRecord, ...]


def extract_recording_features(
    recording: BearingRecording,
    *,
    operating_condition: str,
    channel_names: tuple[str, ...],
    window_seconds: float = 1.0,
    step_seconds: float = 0.5,
) -> RecordingFeatureResult:
    """Extract features from timing-usable windows in one recording."""

    channels = {
        channel.name: channel
        for channel in recording.channels
    }

    feature_records: list[DatasetFeatureRecord] = []
    rejected_windows: list[RejectedWindowRecord] = []

    for channel_name in channel_names:
        if channel_name not in channels:
            raise ValueError(
                f"Channel '{channel_name}' not found in recording "
                f"'{recording.metadata.filename}'."
            )

        channel = channels[channel_name]

        windows = create_signal_windows(
            channel,
            window_seconds=window_seconds,
            step_seconds=step_seconds,
        )

        for window in windows:
            if not window.is_timing_usable:
                rejected_windows.append(
                    RejectedWindowRecord(
                        bearing_id=recording.metadata.bearing_id,
                        operating_condition=operating_condition,
                        recording_filename=recording.metadata.filename,
                        channel_name=channel_name,
                        window_index=window.window_index,
                        timing_status=window.timing_report.status,
                        reason=(
                            "Window timing is not suitable for "
                            "standard time-domain feature extraction."
                        ),
                    )
                )
                continue

            window_features = extract_window_features(window)

            feature_records.append(
                DatasetFeatureRecord(
                    bearing_id=recording.metadata.bearing_id,
                    operating_condition=operating_condition,
                    recording_filename=recording.metadata.filename,
                    channel_name=channel_name,
                    window=window_features,
                )
            )

    return RecordingFeatureResult(
        feature_records=tuple(feature_records),
        rejected_windows=tuple(rejected_windows),
    )

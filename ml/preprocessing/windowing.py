
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ml.preprocessing.paderborn_loader import MeasurementChannel, TimeAxis
from ml.preprocessing.timing_validation import (
    TimingQualityReport,
    validate_time_axis,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SignalWindow:
    """A time-based segment of an original measurement channel."""

    window_index: int
    start_timestamp: float
    end_timestamp: float
    start_sample_index: int
    stop_sample_index: int
    data: FloatArray
    timestamps: FloatArray
    timing_report: TimingQualityReport

    @property
    def sample_count(self) -> int:
        return int(self.data.size)

    @property
    def actual_duration_seconds(self) -> float:
      """Elapsed time between the first and last recorded samples."""
      if self.sample_count < 2:
        return 0.0

      return float(self.timestamps[-1] - self.timestamps[0])


    @property
    def observed_sampling_rate_hz(self) -> float | None:
      """Sampling rate estimated from the median timestamp interval."""
      if self.sample_count < 2:
        return None

      median_interval = float(np.median(np.diff(self.timestamps)))

      if median_interval <= 0:
        return None

      return 1.0 / median_interval
    
    @property
    def is_timing_usable(self) -> bool:
        """Whether the window has regular, valid timestamps."""
        return self.timing_report.status == "valid_regular"


def create_signal_windows(
    channel: MeasurementChannel,
    *,
    window_seconds: float,
    step_seconds: float,
    timing_deviation_threshold: float = 0.05,
    min_samples: int = 2,
) -> list[SignalWindow]:
    """
    Divide a measurement channel into fixed-duration time windows.

    Original signal samples and timestamps are preserved.
    Irregular windows are retained and marked through their timing reports.
    No interpolation or resampling is performed.
    """
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be a positive finite number.")

    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("step_seconds must be a positive finite number.")

    if min_samples < 2:
        raise ValueError("min_samples must be at least 2.")

    data = np.asarray(channel.data, dtype=np.float64)
    timestamps = np.asarray(channel.timestamps, dtype=np.float64)

    if data.ndim != 1 or timestamps.ndim != 1:
        raise ValueError("Signal data and timestamps must be one-dimensional.")

    if data.size == 0:
        raise ValueError("Cannot create windows from an empty signal.")

    if data.size != timestamps.size:
        raise ValueError("Signal and timestamp lengths do not match.")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Timestamps contain non-finite values.")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")

    recording_start = float(timestamps[0])
    recording_end = float(timestamps[-1])

    median_sample_interval = float(np.median(np.diff(timestamps)))
    end_tolerance = median_sample_interval / 2.0

    windows: list[SignalWindow] = []
    window_start = recording_start
    window_index = 0

    while (
          window_start + window_seconds
          <= recording_end + end_tolerance
    ):
        window_end = window_start + window_seconds

        start_index = int(
            np.searchsorted(timestamps, window_start, side="left")
        )
        stop_index = int(
            np.searchsorted(timestamps, window_end, side="left")
        )

        if stop_index - start_index < min_samples:
            raise ValueError(
                f"Window {window_index} contains fewer than "
                f"{min_samples} samples."
            )

        window_data = data[start_index:stop_index].copy()
        window_timestamps = timestamps[start_index:stop_index].copy()

        time_axis = TimeAxis(
            index=channel.time_axis_index,
            raster=channel.raster,
            timestamps=window_timestamps,
        )

        timing_report = validate_time_axis(
            time_axis,
            relative_deviation_threshold=timing_deviation_threshold,
        )

        windows.append(
            SignalWindow(
                window_index=window_index,
                start_timestamp=float(window_timestamps[0]),
                end_timestamp=float(window_end),
                start_sample_index=start_index,
                stop_sample_index=stop_index,
                data=window_data,
                timestamps=window_timestamps,
                timing_report=timing_report,
            )
        )

        window_index += 1
        window_start += step_seconds

    return windows

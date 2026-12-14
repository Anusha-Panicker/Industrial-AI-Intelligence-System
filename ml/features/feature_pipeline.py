
from __future__ import annotations

from dataclasses import dataclass

from ml.features.time_domain import (
    TimeDomainFeatures,
    extract_time_domain_features,
)
from ml.preprocessing.windowing import SignalWindow


@dataclass(frozen=True)
class WindowFeatureRecord:
    """Features and provenance metadata for one signal window."""

    window_index: int
    start_timestamp: float
    end_timestamp: float
    start_sample_index: int
    stop_sample_index: int
    sample_count: int
    timing_status: str
    actual_duration_seconds: float
    observed_sampling_rate_hz: float | None
    features: TimeDomainFeatures


def extract_window_features(
    window: SignalWindow,
) -> WindowFeatureRecord:
    """Extract time-domain features from a timing-usable signal window.

    Irregularly sampled windows are rejected rather than silently treated
    as uniformly sampled signals.
    """

    if not window.is_timing_usable:
        raise ValueError(
            "Cannot extract standard window features: "
            f"timing status is '{window.timing_report.status}'."
        )

    features = extract_time_domain_features(window.data)

    return WindowFeatureRecord(
        window_index=window.window_index,
        start_timestamp=window.start_timestamp,
        end_timestamp=window.end_timestamp,
        start_sample_index=window.start_sample_index,
        stop_sample_index=window.stop_sample_index,
        sample_count=window.sample_count,
        timing_status=window.timing_report.status,
        actual_duration_seconds=window.actual_duration_seconds,
        observed_sampling_rate_hz=window.observed_sampling_rate_hz,
        features=features,
    )

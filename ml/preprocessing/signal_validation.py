
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ml.preprocessing.paderborn_loader import (
    MeasurementChannel,
    TimeAxis,
)
from ml.preprocessing.timing_validation import (
    TimingQualityReport,
    validate_time_axis,
)

SignalStatus = Literal["valid", "warning", "invalid", "empty"]


@dataclass(frozen=True)
class SignalQualityReport:
    """Quality indicators for one measurement channel."""

    channel_name: str
    status: SignalStatus

    sample_count: int
    finite_sample_count: int
    non_finite_sample_count: int

    minimum: float | None
    maximum: float | None
    mean: float | None
    standard_deviation: float | None
    rms: float | None

    unique_value_count: int
    constant_signal: bool
    consecutive_duplicate_count: int

    timestamp_count: int
    timestamp_length_matches: bool

    warnings: tuple[str, ...]
    integrity_errors: tuple[str, ...]
    timing_report: TimingQualityReport | None


def validate_signal(
    channel: MeasurementChannel,
    *,
    clipping_tolerance: float = 0.001,
    timing_deviation_threshold: float = 0.05,
) -> SignalQualityReport:
    """Inspect signal and timestamp quality without modifying data."""

    if not 0 <= clipping_tolerance <= 1:
        raise ValueError(
            "clipping_tolerance must be between 0 and 1."
        )

    if timing_deviation_threshold < 0:
        raise ValueError(
            "timing_deviation_threshold must be non-negative."
        )

    signal = np.asarray(
        channel.data,
        dtype=np.float64,
    ).reshape(-1)

    timestamps = np.asarray(
        channel.timestamps,
        dtype=np.float64,
    ).reshape(-1)

    sample_count = int(signal.size)
    timestamp_count = int(timestamps.size)

    warnings: list[str] = []
    integrity_errors: list[str] = []

    timestamp_length_matches = timestamp_count == sample_count

    if not timestamp_length_matches:
        integrity_errors.append(
            "Signal and timestamp lengths do not match."
        )

    if sample_count == 0:
        return SignalQualityReport(
            channel_name=channel.name,
            status="empty",
            sample_count=0,
            finite_sample_count=0,
            non_finite_sample_count=0,
            minimum=None,
            maximum=None,
            mean=None,
            standard_deviation=None,
            rms=None,
            unique_value_count=0,
            constant_signal=False,
            consecutive_duplicate_count=0,
            timestamp_count=timestamp_count,
            timestamp_length_matches=timestamp_length_matches,
            warnings=("Signal contains no samples.",),
            integrity_errors=tuple(integrity_errors),
            timing_report=None,
        )

    finite_mask = np.isfinite(signal)
    finite_values = signal[finite_mask]

    finite_count = int(finite_values.size)
    non_finite_count = sample_count - finite_count

    if non_finite_count:
        integrity_errors.append(
            f"{non_finite_count} non-finite signal samples detected."
        )

    timing_report = None

    if timestamp_length_matches:
        time_axis = TimeAxis(
            index=channel.time_axis_index,
            raster=channel.raster,
            timestamps=timestamps,
        )

        timing_report = validate_time_axis(
            time_axis,
            relative_deviation_threshold=timing_deviation_threshold,
        )

    if finite_count == 0:
        integrity_errors.append(
            "No finite signal samples are available."
        )

        return SignalQualityReport(
            channel_name=channel.name,
            status="invalid",
            sample_count=sample_count,
            finite_sample_count=0,
            non_finite_sample_count=non_finite_count,
            minimum=None,
            maximum=None,
            mean=None,
            standard_deviation=None,
            rms=None,
            unique_value_count=0,
            constant_signal=False,
            consecutive_duplicate_count=0,
            timestamp_count=timestamp_count,
            timestamp_length_matches=timestamp_length_matches,
            warnings=tuple(warnings),
            integrity_errors=tuple(integrity_errors),
            timing_report=timing_report,
        )

    minimum = float(np.min(finite_values))
    maximum = float(np.max(finite_values))
    mean = float(np.mean(finite_values))
    standard_deviation = float(np.std(finite_values))
    rms = float(np.sqrt(np.mean(np.square(finite_values))))

    unique_count = int(np.unique(finite_values).size)
    constant_signal = unique_count == 1

    if constant_signal:
        warnings.append(
            "Signal is constant across finite samples."
        )

    adjacent_finite = finite_mask[:-1] & finite_mask[1:]

    duplicate_pairs = (
        (signal[:-1] == signal[1:]) & adjacent_finite
    )

    duplicate_count = int(np.count_nonzero(duplicate_pairs))

    if duplicate_count:
        warnings.append(
            f"{duplicate_count} consecutive duplicate sample pairs."
        )

    if unique_count > 1 and clipping_tolerance > 0:
        lower_count = int(
            np.count_nonzero(finite_values == minimum)
        )
        upper_count = int(
            np.count_nonzero(finite_values == maximum)
        )

        lower_fraction = lower_count / finite_count
        upper_fraction = upper_count / finite_count

        if (
            lower_fraction >= clipping_tolerance
            and lower_count >= 3
        ) or (
            upper_fraction >= clipping_tolerance
            and upper_count >= 3
        ):
            warnings.append(
                "Potential clipping indicator: repeated extrema detected."
            )

    if timing_report is not None:
        if timing_report.status == "valid_irregular":
            warnings.append(
                "Timestamp intervals show sampling irregularity."
            )
        elif timing_report.status not in {
            "valid_regular",
            "valid_irregular",
        }:
            integrity_errors.append(
                "Timestamp validation failed: "
                f"{timing_report.status}."
            )

    status: SignalStatus = (
        "invalid"
        if integrity_errors
        else "warning"
        if warnings
        else "valid"
    )

    return SignalQualityReport(
        channel_name=channel.name,
        status=status,
        sample_count=sample_count,
        finite_sample_count=finite_count,
        non_finite_sample_count=non_finite_count,
        minimum=minimum,
        maximum=maximum,
        mean=mean,
        standard_deviation=standard_deviation,
        rms=rms,
        unique_value_count=unique_count,
        constant_signal=constant_signal,
        consecutive_duplicate_count=duplicate_count,
        timestamp_count=timestamp_count,
        timestamp_length_matches=timestamp_length_matches,
        warnings=tuple(warnings),
        integrity_errors=tuple(integrity_errors),
        timing_report=timing_report,

    )

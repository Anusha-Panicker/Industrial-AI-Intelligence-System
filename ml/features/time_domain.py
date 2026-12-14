
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kurtosis, skew

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TimeDomainFeatures:
    mean: float
    standard_deviation: float
    variance: float
    rms: float
    maximum: float
    minimum: float
    peak_to_peak: float
    crest_factor: float
    skewness: float
    kurtosis: float
    shape_factor: float
    impulse_factor: float


def extract_time_domain_features(
    signal: NDArray[np.floating],
) -> TimeDomainFeatures:
    """Extract statistical time-domain features from a one-dimensional signal."""

    data = np.asarray(signal, dtype=np.float64)

    if data.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if data.size < 2:
        raise ValueError("Signal must contain at least two samples.")

    if not np.all(np.isfinite(data)):
        raise ValueError("Signal contains non-finite values.")

    mean = float(np.mean(data))
    standard_deviation = float(np.std(data))
    variance = float(np.var(data))
    rms = float(np.sqrt(np.mean(np.square(data))))

    maximum = float(np.max(data))
    minimum = float(np.min(data))
    peak = float(np.max(np.abs(data)))
    peak_to_peak = maximum - minimum

    mean_absolute = float(np.mean(np.abs(data)))

    if rms == 0.0:
        raise ValueError("RMS is zero; ratio-based features are undefined.")

    if mean_absolute == 0.0:
        raise ValueError(
            "Mean absolute amplitude is zero; ratio-based features are undefined."
        )

    crest_factor = peak / rms
    shape_factor = rms / mean_absolute
    impulse_factor = peak / mean_absolute

    if standard_deviation == 0.0:
        skewness = 0.0
        kurtosis_value = 0.0
    else:
        skewness = float(skew(data, bias=False))
        kurtosis_value = float(kurtosis(data, fisher=True, bias=False))

    return TimeDomainFeatures(
        mean=mean,
        standard_deviation=standard_deviation,
        variance=variance,
        rms=rms,
        maximum=maximum,
        minimum=minimum,
        peak_to_peak=peak_to_peak,
        crest_factor=float(crest_factor),
        skewness=skewness,
        kurtosis=kurtosis_value,
        shape_factor=float(shape_factor),
        impulse_factor=float(impulse_factor),
    )

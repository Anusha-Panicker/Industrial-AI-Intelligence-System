
import numpy as np
import pytest

from ml.features.time_domain import extract_time_domain_features


def test_extracts_basic_time_domain_features():
    signal = np.array([1.0, 2.0, 3.0, 4.0])

    features = extract_time_domain_features(signal)

    assert features.mean == pytest.approx(2.5)
    assert features.standard_deviation == pytest.approx(np.std(signal))
    assert features.variance == pytest.approx(np.var(signal))
    assert features.rms == pytest.approx(np.sqrt(np.mean(signal**2)))
    assert features.maximum == 4.0
    assert features.minimum == 1.0
    assert features.peak_to_peak == 3.0


def test_extracts_ratio_features():
    signal = np.array([1.0, -1.0, 2.0, -2.0])

    features = extract_time_domain_features(signal)

    peak = np.max(np.abs(signal))
    rms = np.sqrt(np.mean(signal**2))
    mean_absolute = np.mean(np.abs(signal))

    assert features.crest_factor == pytest.approx(peak / rms)
    assert features.shape_factor == pytest.approx(rms / mean_absolute)
    assert features.impulse_factor == pytest.approx(peak / mean_absolute)


def test_rejects_empty_signal():
    with pytest.raises(ValueError, match="at least two samples"):
        extract_time_domain_features(np.array([]))


def test_rejects_single_sample():
    with pytest.raises(ValueError, match="at least two samples"):
        extract_time_domain_features(np.array([5.0]))


def test_rejects_non_finite_values():
    with pytest.raises(ValueError, match="non-finite"):
        extract_time_domain_features(np.array([1.0, np.nan, 3.0]))


def test_rejects_multidimensional_signal():
    with pytest.raises(ValueError, match="one-dimensional"):
        extract_time_domain_features(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_handles_zero_mean_signal():
    signal = np.array([-2.0, -1.0, 1.0, 2.0])

    features = extract_time_domain_features(signal)

    assert features.mean == pytest.approx(0.0)
    assert np.isfinite(features.skewness)
    assert np.isfinite(features.kurtosis)


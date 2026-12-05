"""Scientific regression tests for Pearson correlation, Fisher z, and ROI extraction."""

import warnings

import mne
import numpy as np
import pytest

from fnirs_rs_helpers import compute_pearson_fisher_z, extract_roi_raw


def test_identical_anticorrelated_orthogonal_and_fisher_z():
    """Verify exact correlations for identical, negated, and orthogonal signals + Fisher z.

    Ground truth:
    - sin(w*t) and sin(w*t) -> r = +1.0, z(clipped) = arctanh(0.999999), diagonal = 0.0
    - sin(w*t) and -sin(w*t) -> r = -1.0, z(clipped) = -arctanh(0.999999)
    - sin(w*t) and cos(w*t) on integer cycles -> exact orthogonal r = 0.0, z = 0.0
    """
    t = np.linspace(0, 2 * np.pi * 10, 1000, endpoint=False)
    s = np.sin(t)
    c = np.cos(t)
    data = np.vstack([s, -s, c])

    r_mat, z_mat = compute_pearson_fisher_z(data, clip_r=0.999999, diagonal_value=0.0)
    assert np.allclose(r_mat, r_mat.T, atol=1e-15)
    assert np.allclose(z_mat, z_mat.T, atol=1e-15)
    np.testing.assert_allclose(np.diag(z_mat), 0.0, atol=1e-15)
    np.testing.assert_allclose(r_mat[0, 1], -1.0, atol=1e-14)
    np.testing.assert_allclose(r_mat[0, 2], 0.0, atol=1e-14)
    np.testing.assert_allclose(z_mat[0, 2], 0.0, atol=1e-14)
    np.testing.assert_allclose(z_mat[0, 1], np.arctanh(-0.999999), atol=1e-12)


def test_known_population_correlation_and_fisher_z():
    """Verify finite-sample recovery of a known population correlation rho=0.60 with fixed seed.

    Ground truth: For bivariate normal (X, Y) with Corr(X, Y) = rho = 0.60 and n = 2400,
    Fisher z has SE = 1 / sqrt(n - 3) ~ 0.0204. Within 4*SE (~0.082), sample z matches arctanh(0.60).
    """
    rng = np.random.default_rng(2026)
    rho = 0.60
    cov = np.array([[1.0, rho], [rho, 1.0]])
    samples = rng.multivariate_normal([0.0, 0.0], cov, size=2400).T
    r_mat, z_mat = compute_pearson_fisher_z(samples)
    se_z = 1.0 / np.sqrt(2400 - 3)
    assert abs(z_mat[0, 1] - np.arctanh(rho)) < 4.0 * se_z
    assert abs(r_mat[0, 1] - rho) < 0.06


def test_constant_and_nan_channels_propagate_nan():
    """Constant or NaN/Inf inputs produce NaN connectivity including undefined self-correlation."""
    t = np.linspace(0, 10, 500)
    data_const = np.vstack([np.sin(t), np.cos(t), np.full_like(t, 1e-5)])
    r_c, z_c = compute_pearson_fisher_z(data_const)
    assert np.isfinite(z_c[0, 1])
    assert r_c[0, 0] == 1.0 and z_c[0, 0] == 0.0
    assert np.all(np.isnan(r_c[2, :])) and np.all(np.isnan(r_c[:, 2]))
    assert np.isnan(r_c[2, 2]) and np.isnan(z_c[2, 2])

    data_nan = np.vstack([np.sin(t), np.cos(t)])
    data_nan[1, 10] = np.nan
    r_n, z_n = compute_pearson_fisher_z(data_nan)
    assert np.all(np.isnan(r_n)) and np.all(np.isnan(z_n))


def test_single_channel_and_tiny_amplitude_fc():
    """Single-channel inputs return (1, 1) matrices and preserve NaN self-correlation for constant/NaN."""
    t = np.linspace(0, 2 * np.pi * 5, 500)
    # Valid single channel (including very small physical amplitude without arbitrary threshold failure)
    for scale in (1.0, 1e-18):
        r1, z1 = compute_pearson_fisher_z((scale * np.sin(t))[np.newaxis, :], diagonal_value=0.0)
        assert r1.shape == (1, 1) and z1.shape == (1, 1)
        assert r1[0, 0] == 1.0 and z1[0, 0] == 0.0

    # Constant single channel -> undefined self-correlation (NaN)
    r_const, z_const = compute_pearson_fisher_z(np.full((1, 500), 3.14))
    assert r_const.shape == (1, 1) and z_const.shape == (1, 1)
    assert np.isnan(r_const[0, 0]) and np.isnan(z_const[0, 0])

    # NaN single channel -> undefined self-correlation (NaN)
    arr_nan = np.ones((1, 500))
    arr_nan[0, 0] = np.nan
    r_nan, z_nan = compute_pearson_fisher_z(arr_nan)
    assert r_nan.shape == (1, 1) and z_nan.shape == (1, 1)
    assert np.isnan(r_nan[0, 0]) and np.isnan(z_nan[0, 0])


def test_extract_roi_raw_multi_single_missing_and_immutability():
    """Verify extract_roi_raw handles multi-channel, 1-channel, empty/missing ROIs without mutating input."""
    t = np.arange(100) / 10.0
    data = np.vstack([
        np.sin(2 * np.pi * 0.05 * t),
        2.0 * np.cos(2 * np.pi * 0.05 * t),
        3.0 * np.sin(2 * np.pi * 0.05 * t),
        -1.0 * np.sin(2 * np.pi * 0.05 * t),
    ])
    ch_names = ["S1_D1 hbo", "S2_D2 hbo", "S3_D3 hbo", "S4_D4 hbo"]
    info = mne.create_info(ch_names, sfreq=10.0, ch_types="hbo")
    raw_in = mne.io.RawArray(data.copy(), info, verbose=False)
    orig_snapshot = raw_in.get_data().copy()

    # Normal + mixed multi-channel and single-channel ROIs preserve exact key order without warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        roi_mixed = extract_roi_raw(raw_in, {"ROI_A": [0, 2], "ROI_Solo": [1], "ROI_B": [2, 3]})
        roi_single_only = extract_roi_raw(raw_in, {"Solo": [1]})
    assert not caught
    assert roi_mixed.ch_names == ["ROI_A", "ROI_Solo", "ROI_B"]
    np.testing.assert_allclose(roi_mixed.get_data()[0], data[[0, 2]].mean(axis=0), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(roi_mixed.get_data()[1], data[1], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(roi_mixed.get_data()[2], data[[2, 3]].mean(axis=0), rtol=1e-14, atol=1e-15)

    assert roi_single_only.ch_names == ["Solo"]
    np.testing.assert_allclose(roi_single_only.get_data()[0], data[1], rtol=1e-14, atol=1e-15)

    # Empty ROI dictionary or 0-channel ROI group raises explicit ValueError
    with pytest.raises(ValueError, match="at least one"):
        extract_roi_raw(raw_in, {})
    with pytest.raises(ValueError, match="0 channels"):
        extract_roi_raw(raw_in, {"ROI_A": [0, 1], "ROI_Empty": []})

    # Out-of-range channel index fails explicitly
    with pytest.raises((IndexError, ValueError)):
        extract_roi_raw(raw_in, {"ROI_Bad": [99]})

    # Input Raw object remains completely unchanged
    assert raw_in.ch_names == ch_names
    np.testing.assert_array_equal(raw_in.get_data(), orig_snapshot)

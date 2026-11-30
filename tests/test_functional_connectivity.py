"""Scientific regression tests for Pearson correlation and Fisher-z functional connectivity."""

import numpy as np

from fnirs_rs_helpers import compute_pearson_fisher_z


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

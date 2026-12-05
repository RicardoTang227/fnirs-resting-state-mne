"""Regression tests for Welch mean-difference CI and Hedges' g statistical helpers."""

import numpy as np
import pytest
from scipy import stats

from fnirs_rs_helpers import hedges_g_ci, welch_mean_diff_ci


def test_welch_mean_diff_ci_insufficient_or_empty_groups_raise():
    """Empty groups or groups with n < 2 finite samples must raise ValueError cleanly."""
    with pytest.raises(ValueError, match="non-empty finite"):
        welch_mean_diff_ci(np.array([]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="non-empty finite"):
        welch_mean_diff_ci(np.array([1.0, 2.0]), np.array([np.nan, np.inf]))
    with pytest.raises(ValueError, match="at least 2 finite"):
        welch_mean_diff_ci(np.array([1.0]), np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="at least 2 finite"):
        welch_mean_diff_ci(np.array([1.0, 2.0]), np.array([3.0, np.nan]))


def test_welch_mean_diff_ci_valid_output_matches_scipy():
    """Verify valid two-group Welch test and confidence interval values match SciPy ttest_ind."""
    x = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    res = welch_mean_diff_ci(x, y, alpha=0.05)

    t_exp, p_exp = stats.ttest_ind(x, y, equal_var=False)
    diff_exp = 6.0 - 2.5
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    nx, ny = len(x), len(y)
    se = np.sqrt(vx / nx + vy / ny)
    df_exp = ((vx / nx + vy / ny) ** 2) / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    t_crit = stats.t.ppf(0.975, df=df_exp)

    np.testing.assert_allclose(res["mean_diff"], diff_exp, rtol=1e-14)
    np.testing.assert_allclose(res["t"], t_exp, rtol=1e-14)
    np.testing.assert_allclose(res["p"], p_exp, rtol=1e-14)
    np.testing.assert_allclose(res["df"], df_exp, rtol=1e-14)
    np.testing.assert_allclose(res["ci_low"], diff_exp - t_crit * se, rtol=1e-14)
    np.testing.assert_allclose(res["ci_high"], diff_exp + t_crit * se, rtol=1e-14)


def test_hedges_g_ci_small_sample_and_valid_groups():
    """Hedges' g handles n < 3 safely without warnings and computes expected standardized difference."""
    for a, b in (([], [1.0, 2.0, 3.0]), ([1.0], [2.0, 3.0]), ([1.0, 2.0], [3.0, 4.0])):
        g, lo, hi = hedges_g_ci(np.array(a), np.array(b))
        assert np.isnan(g) and np.isnan(lo) and np.isnan(hi)

    x = np.array([2.0, 4.0, 6.0, 8.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    g, lo, hi = hedges_g_ci(x, y)
    assert np.isfinite(g) and lo < g < hi

"""Regression tests for Welch mean-difference CI and Hedges' g statistical helpers."""

import warnings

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


def test_welch_mean_diff_ci_zero_variance_edge_cases():
    """Both zero variance yields NaN inferential fields; one zero variance preserves valid one-sample Welch CI."""
    # 1. Both groups constant with different means -> mean_diff preserved, inferential fields NaN
    res_diff = welch_mean_diff_ci(np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0]))
    assert res_diff["mean_diff"] == -1.0
    assert all(np.isnan(res_diff[k]) for k in ("ci_low", "ci_high", "t", "p", "df"))

    # 2. Both groups constant with identical means -> mean_diff == 0.0, inferential fields NaN
    res_same = welch_mean_diff_ci(np.array([2.5, 2.5, 2.5]), np.array([2.5, 2.5, 2.5]))
    assert res_same["mean_diff"] == 0.0
    assert all(np.isnan(res_same[k]) for k in ("ci_low", "ci_high", "t", "p", "df"))

    # 3. First group constant, second group variable -> matches exact 1-sample reduction without warnings
    y_var = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings(record=True) as caught_1:
        warnings.simplefilter("always")
        res_1const = welch_mean_diff_ci(np.array([1.0, 1.0, 1.0]), y_var)
    assert not caught_1
    t_exp_1 = -1.0 / (np.std(y_var, ddof=1) / np.sqrt(len(y_var)))
    p_exp_1 = 2.0 * float(stats.t.sf(abs(t_exp_1), df=2.0))
    t_crit_2 = float(stats.t.ppf(0.975, df=2.0))
    se_1 = np.std(y_var, ddof=1) / np.sqrt(len(y_var))
    np.testing.assert_allclose(res_1const["mean_diff"], -1.0, rtol=1e-14)
    np.testing.assert_allclose(res_1const["df"], 2.0, rtol=1e-14)
    np.testing.assert_allclose(res_1const["t"], t_exp_1, rtol=1e-14)
    np.testing.assert_allclose(res_1const["p"], p_exp_1, rtol=1e-14)
    np.testing.assert_allclose(res_1const["ci_low"], -1.0 - t_crit_2 * se_1, rtol=1e-14)
    np.testing.assert_allclose(res_1const["ci_high"], -1.0 + t_crit_2 * se_1, rtol=1e-14)

    # 4. First group variable, second group constant -> exact symmetric behavior without warnings
    x_var = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings(record=True) as caught_2:
        warnings.simplefilter("always")
        res_2const = welch_mean_diff_ci(x_var, np.array([2.0, 2.0, 2.0]))
    assert not caught_2
    assert res_2const["mean_diff"] == 0.0
    assert res_2const["df"] == 2.0
    assert res_2const["t"] == 0.0
    assert res_2const["p"] == 1.0
    np.testing.assert_allclose(res_2const["ci_low"], -t_crit_2 * se_1, rtol=1e-14)
    np.testing.assert_allclose(res_2const["ci_high"], +t_crit_2 * se_1, rtol=1e-14)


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

"""Scientific regression tests for ALFF and fALFF analytical ground truths."""

import numpy as np
import pytest
from scipy import signal

from fnirs_rs_helpers import compute_alff_falff, compute_amplitude_spectrum


def test_single_and_multi_sinusoid_exact_amplitude_recovery():
    """Verify single-sided FFT recovers exact sinusoidal amplitudes on grid bins (even & odd N).

    Ground truth:
    For x(t) = C_dc + A1*sin(2*pi*f1*t) + A2*cos(2*pi*f2*t) with f1, f2 on exact FFT bins
    k/T (T = N/fs), linear detrending removes C_dc (when zero slope) and single-sided scaling
    (2/N for interior bins) recovers exact amplitudes A1 and A2 at f1 and f2.
    """
    fs = 20.0
    for N in (2400, 2399):  # even and odd lengths
        t = np.arange(N) / fs
        # Choose exact FFT bin frequencies: k1=6 -> ~0.05 Hz, k2=48 -> ~0.40 Hz
        f1 = 6.0 * fs / N
        f2 = 48.0 * fs / N
        A1, A2 = 1.5, 0.8
        x = 5.0 + A1 * np.sin(2 * np.pi * f1 * t) + A2 * np.cos(2 * np.pi * f2 * t)

        freqs, amp = compute_amplitude_spectrum(x, sfreq=fs, convention="rfft_single_sided", detrend="constant")
        k1 = np.argmin(np.abs(freqs - f1))
        k2 = np.argmin(np.abs(freqs - f2))
        assert np.isclose(amp[0], 0.0, atol=1e-13)
        assert np.isclose(amp[k1], A1, atol=1e-13)
        assert np.isclose(amp[k2], A2, atol=1e-13)

        # Verify fALFF exact analytical ratio: A1 / (A1 + A2) when only f1 is in [0.01, 0.08]
        alff, falff = compute_alff_falff(
            x, sfreq=fs, fmin=0.01, fmax=0.08, total_fmin=0.01, total_fmax=10.0,
            convention="rfft_single_sided", detrend="constant"
        )
        low_bins = ((freqs >= 0.01) & (freqs <= 0.08)).sum()
        np.testing.assert_allclose(alff, A1 / low_bins, rtol=0, atol=1e-13)
        np.testing.assert_allclose(falff, A1 / (A1 + A2), rtol=0, atol=1e-13)


def test_nyquist_component_even_length():
    """For even N, Nyquist frequency fs/2 is NOT doubled in single-sided amplitude spectrum.

    Ground truth: x(t) = A_nyq * (-1)^n = A_nyq * cos(pi * n) has real DFT X[N/2] = N * A_nyq,
    so X[N/2] / N == A_nyq without a factor of 2.
    """
    fs = 20.0
    N = 200
    A_nyq = 2.25
    x = A_nyq * ((-1.0) ** np.arange(N))
    freqs, amp = compute_amplitude_spectrum(x, sfreq=fs, convention="rfft_single_sided", detrend=None)
    assert freqs[-1] == 10.0
    np.testing.assert_allclose(amp[-1], A_nyq, atol=1e-13)


def test_off_grid_frequency_spectral_leakage_vs_psd():
    """Off-grid frequency leaks into adjacent bins, while Parseval total energy is preserved."""
    fs = 20.0
    N = 1000
    t = np.arange(N) / fs
    f_off = 0.055  # 0.055 * 50 s = 2.75 cycles (not an integer bin)
    A = 1.2
    x = A * np.sin(2 * np.pi * f_off * t)
    freqs, amp = compute_amplitude_spectrum(x, sfreq=fs, convention="rfft_single_sided", detrend=None)
    # Peak bin underestimates A due to leakage, while total Parseval mean-square is preserved
    assert amp.max() < A
    # Sum of 0.5 * amp[interior]^2 equals time-domain mean(x^2)
    ms_freq = 0.5 * np.sum(amp[1:-1] ** 2) + amp[0] ** 2 + amp[-1] ** 2
    np.testing.assert_allclose(ms_freq, np.mean(x ** 2), rtol=1e-12)


def test_constant_zero_and_invalid_signals():
    """Zero/constant signals give ALFF=0 and fALFF=NaN (zero denominator); NaN gives NaNs."""
    alff_z, falff_z = compute_alff_falff(np.full(500, 3.14), sfreq=20.0)
    assert alff_z == 0.0
    assert np.isnan(falff_z)

    x_nan = np.ones(500)
    x_nan[10] = np.nan
    alff_n, falff_n = compute_alff_falff(x_nan, sfreq=20.0)
    assert np.isnan(alff_n) and np.isnan(falff_n)

    with pytest.raises(ValueError):
        compute_alff_falff(np.ones(500), sfreq=20.0, fmin=0.01, fmax=0.2, total_fmax=0.1)


def test_falff_nonzero_amplitude_scale_invariance():
    """ALFF scales linearly while fALFF is strictly invariant across tiny and huge nonzero scales."""
    fs = 20.0
    n = 2400
    t = np.arange(n) / fs
    base = 1.5 * np.sin(2 * np.pi * 0.05 * t) + 0.7 * np.cos(2 * np.pi * 0.35 * t)
    alff_1, falff_1 = compute_alff_falff(base, sfreq=fs, total_fmin=0.01, total_fmax=10.0)

    for scale in (1e-18, 1e-7, -3.5, 1e8):
        alff_s, falff_s = compute_alff_falff(scale * base, sfreq=fs, total_fmin=0.01, total_fmax=10.0)
        np.testing.assert_allclose(alff_s, abs(scale) * alff_1, rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(falff_s, falff_1, rtol=1e-12, atol=0.0)


def test_constant_signal_with_dc_included_and_no_detrend():
    """Constant nonzero signals retain DC amplitude when detrend=None and 0 Hz is included."""
    const_val = 4.25
    sig = np.full(400, const_val)

    # DC included in both numerator and denominator -> ALFF > 0 and fALFF == 1.0
    alff_dc, falff_dc = compute_alff_falff(
        sig, sfreq=20.0, fmin=0.0, fmax=0.08, total_fmin=0.0, total_fmax=10.0, detrend=None
    )
    freqs, _ = compute_amplitude_spectrum(sig, sfreq=20.0, detrend=None)
    n_low = ((freqs >= 0.0) & (freqs <= 0.08)).sum()
    np.testing.assert_allclose(alff_dc, const_val / n_low, rtol=1e-12)
    np.testing.assert_allclose(falff_dc, 1.0, rtol=1e-12)

    # DC included only in denominator -> ALFF == 0.0 and fALFF == 0.0
    alff_nodc, falff_nodc = compute_alff_falff(
        sig, sfreq=20.0, fmin=0.01, fmax=0.08, total_fmin=0.0, total_fmax=10.0, detrend=None
    )
    assert alff_nodc == 0.0
    assert falff_nodc == 0.0

    # Exact zero signal still yields undefined fALFF (0 / 0 -> NaN) even with DC included
    alff_0, falff_0 = compute_alff_falff(
        np.zeros(400), sfreq=20.0, fmin=0.0, fmax=0.08, total_fmin=0.0, total_fmax=10.0, detrend=None
    )
    assert alff_0 == 0.0
    assert np.isnan(falff_0)


def test_empty_and_invalid_frequency_bands_raise():
    """Invalid bounds, nonpositive sfreq, and empty FFT bin selections must raise ValueError."""
    sig = np.sin(2 * np.pi * 0.05 * np.arange(400) / 20.0)

    # Too short for df to place any bin inside [0.01, 0.08] Hz (N=20 @ 20 Hz -> df=1.0 Hz)
    with pytest.raises(ValueError, match="Empty frequency band"):
        compute_alff_falff(sig[:20], sfreq=20.0, fmin=0.01, fmax=0.08, total_fmin=0.01, total_fmax=10.0)

    # Reversed or invalid bounds
    for kw in (
        dict(fmin=0.08, fmax=0.01),
        dict(fmin=-0.01, fmax=0.08, total_fmin=-0.01),
        dict(fmin=0.01, fmax=11.0, total_fmax=11.0),
        dict(sfreq=0.0),
        dict(sfreq=-20.0),
    ):
        call_kw = {"sfreq": 20.0, **kw}
        with pytest.raises(ValueError):
            compute_alff_falff(sig, **call_kw)


def test_controlled_sampling_rate_and_duration():
    """Same continuous-time signal sampled at 20 Hz vs 8.99 Hz preserves fALFF when total_fmax is matched."""
    dur = 300.0
    A_low, A_mid = 1.6, 0.8
    # Continuous frequencies strictly below both Nyquists (4.495 Hz and 10 Hz)
    f_low, f_mid = 0.05, 0.30

    def sample_sig(fs):
        n = int(round(dur * fs))
        t = np.arange(n) / fs
        return A_low * np.cos(2 * np.pi * f_low * t) + A_mid * np.cos(2 * np.pi * f_mid * t)

    _, falff_20_bounded = compute_alff_falff(
        sample_sig(20.0), sfreq=20.0, total_fmin=0.01, total_fmax=4.0, detrend="constant"
    )
    _, falff_9_bounded = compute_alff_falff(
        sample_sig(8.99), sfreq=8.99, total_fmin=0.01, total_fmax=4.0, detrend="constant"
    )
    # With bounded total_fmax=4.0 Hz, both sampling rates yield ~ A_low/(A_low+A_mid) = 2/3
    np.testing.assert_allclose(falff_20_bounded, 2.0 / 3.0, atol=0.02)
    np.testing.assert_allclose(falff_9_bounded, 2.0 / 3.0, atol=0.02)
    assert abs(falff_20_bounded - falff_9_bounded) < 0.01

    # Check anti-aliased resampling consistency on broadband noise + low-freq signal
    rng = np.random.default_rng(5)
    t20 = np.arange(int(dur * 20.0)) / 20.0
    sig20 = 1.5 * np.sin(2 * np.pi * 0.04 * t20) + 0.5 * np.sin(2 * np.pi * 1.2 * t20) + 0.05 * rng.standard_normal(len(t20))
    sig9 = signal.resample_poly(sig20, up=899, down=2000)
    _, f_20 = compute_alff_falff(sig20, sfreq=20.0, total_fmin=0.01, total_fmax=4.0)
    _, f_9 = compute_alff_falff(sig9, sfreq=8.99, total_fmin=0.01, total_fmax=4.0)
    assert abs(f_20 - f_9) < 0.03

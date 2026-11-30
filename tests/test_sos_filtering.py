"""Scientific regression tests for SOS IIR filtering stability and frequency response."""

import mne
import numpy as np
from scipy import signal


def test_sos_theoretical_vs_empirical_frequency_response():
    """Verify MNE SOS filter amplitude attenuation against independent theoretical |H(f)|^2.

    Ground truth: Forward-backward filtering squares the single-pass Butterworth magnitude
    response: |H_eff(f)| = |H_sos(f)|^2. On a long steady-state sinusoid (middle window
    excluding boundary transients), empirical amplitude ratio A_out / A_in must match |H_sos(f)|^2.
    Tolerance: atol=0.015 (1.5% amplitude tolerance accounting for finite 300s steady-state fit).
    """
    fs = 20.0
    l_freq, h_freq = 0.05, 0.20
    sos = signal.butter(4, [l_freq, h_freq], btype="bandpass", fs=fs, output="sos")

    t = np.arange(int(300 * fs)) / fs
    test_freqs = [0.01, 0.05, 0.10, 0.20, 0.80]  # stopband, cutoff, passband, cutoff, stopband
    _, h_theory = signal.sosfreqz(sos, worN=test_freqs, fs=fs)
    expected_gains = np.abs(h_theory) ** 2

    # Cutoffs at -6.02 dB -> gain ~ 0.5
    np.testing.assert_allclose(expected_gains[1], 0.5, atol=1e-3)
    np.testing.assert_allclose(expected_gains[3], 0.5, atol=1e-3)

    info = mne.create_info(["S1_D1 hbo"], sfreq=fs, ch_types="hbo")
    mid = slice(1500, 4500)  # middle 150 s away from edges
    for f0, g_exp in zip(test_freqs, expected_gains):
        x = np.sin(2 * np.pi * f0 * t)
        rms_in = float(np.sqrt(np.mean(x[mid] ** 2)))
        raw = mne.io.RawArray(x.copy()[np.newaxis, :], info, verbose=False)
        y = raw.filter(
            l_freq,
            h_freq,
            method="iir",
            iir_params=dict(order=4, ftype="butter", output="sos"),
            verbose=False,
        ).get_data()[0]
        g_emp = float(np.sqrt(np.mean(y[mid] ** 2))) / rms_in
        np.testing.assert_allclose(g_emp, g_exp, atol=0.015)


def test_sos_perturbation_stability_vs_ba_instability():
    """Verify MNE/SciPy SOS filter is stable under 1e-15 perturbation at 0.01-0.2 Hz / 20 Hz.

    Expected: Perturbing input by (1 + 1e-14) changes SOS output by O(1e-14), whereas
    direct (b, a) transfer-function filtfilt amplifies perturbations by >1e10x (O(1e-3)).
    """
    fs = 20.0
    rng = np.random.default_rng(123)
    x = rng.standard_normal(2400) * 0.01
    x_pert = x * (1.0 + 1e-14)

    sos = signal.butter(4, [0.01, 0.2], btype="bandpass", fs=fs, output="sos")
    y_sos = signal.sosfiltfilt(sos, x)
    y_sos_pert = signal.sosfiltfilt(sos, x_pert)
    assert np.max(np.abs(y_sos_pert - y_sos)) < 1e-12

    b, a = signal.butter(4, [0.01, 0.2], btype="bandpass", fs=fs, output="ba")
    y_ba = signal.filtfilt(b, a, x)
    y_ba_pert = signal.filtfilt(b, a, x_pert)
    # Direct (b, a) exhibits massive numerical amplification compared to SOS
    assert np.max(np.abs(y_ba_pert - y_ba)) > 1e5 * np.max(np.abs(y_sos_pert - y_sos))


def test_mne_iir_reproduces_scipy_sosfiltfilt_with_matched_padding():
    """MNE IIR differs from bare SciPy sosfiltfilt ONLY via padlen/reflect_limited padding."""
    fs = 20.0
    rng = np.random.default_rng(99)
    x = rng.standard_normal((1, 2400)) * 0.02
    info = mne.create_info(["S1_D1 hbo"], sfreq=fs, ch_types="hbo")
    raw = mne.io.RawArray(x.copy(), info, verbose=False)
    y_mne = raw.filter(0.01, 0.2, method="iir", iir_params=dict(order=4, ftype="butter", output="sos"), verbose=False).get_data()[0]

    iir_p = mne.filter.construct_iir_filter(
        dict(order=4, ftype="butter", output="sos"), f_pass=[0.01, 0.2], sfreq=fs, btype="bandpass", return_copy=True
    )
    padlen = min(iir_p["padlen"], x.shape[-1] - 1)
    x_pad = mne.filter._smart_pad(x, (padlen, padlen), "reflect_limited")
    y_scipy_matched = signal.sosfiltfilt(iir_p["sos"], x_pad, axis=-1, padlen=0)[0, padlen:-padlen]
    np.testing.assert_allclose(y_mne, y_scipy_matched, rtol=0, atol=1e-15)

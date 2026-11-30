"""Scientific regression tests for optical density and Modified Beer-Lambert Law."""

import mne
import numpy as np
import pytest
from mne.preprocessing.nirs import beer_lambert_law, optical_density


def _make_cw_raw(data, wavelengths=(690.0, 830.0), sfreq=20.0):
    ch_names = [f"S1_D1 {int(w)}" for w in wavelengths]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="fnirs_cw_amplitude")
    for ch, w in zip(info["chs"], wavelengths):
        ch["loc"][9] = float(w)
    return mne.io.RawArray(np.asarray(data, dtype=float), info, verbose=False)


def test_optical_density_analytical_ratios():
    """Verify exact analytical OD = -ln(I / I_mean) and base-10 conversion factor ln(10).

    Ground truth: For I = [1.0, 2.0, 3.0], I_mean = 2.0, so expected natural-log OD is
    [-ln(0.5), -ln(1.0), -ln(1.5)] = [ln(2), 0.0, -ln(1.5)], and OD_ln / OD_log10 == ln(10).
    Tolerance: 1e-14 (float64 arithmetic).
    """
    vals = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    raw = _make_cw_raw(vals)
    od_raw = optical_density(raw, verbose=False)
    od_data = od_raw.get_data()

    expected_ln = -np.log(vals / vals.mean(axis=1, keepdims=True))
    np.testing.assert_allclose(od_data, expected_ln, rtol=0, atol=1e-14)

    expected_log10 = -np.log10(vals / vals.mean(axis=1, keepdims=True))
    np.testing.assert_allclose(od_data, expected_log10 * np.log(10.0), rtol=0, atol=1e-14)


def test_optical_density_constant_and_nonpositive():
    """Constant positive intensity yields exact zero OD; nonpositive intensity warns and remains finite."""
    const_raw = _make_cw_raw([[2.5, 2.5, 2.5, 2.5], [1.2, 1.2, 1.2, 1.2]])
    np.testing.assert_allclose(optical_density(const_raw, verbose=False).get_data(), 0.0, atol=1e-15)

    nonpos_raw = _make_cw_raw([[1.0, -0.5, 2.0, 1.5], [1.0, 0.0, 2.0, 1.5]])
    with pytest.warns(RuntimeWarning, match="Negative intensities"):
        od_nonpos = optical_density(nonpos_raw, verbose=False).get_data()
    assert np.all(np.isfinite(od_nonpos))


def test_mbll_forward_inverse_recovery():
    """Independently forward-generate OD from known HbO/HbR and verify MBLL recovery.

    Independent ground truth:
    Using OMLC Prahl base-10 molar extinction coefficients (cm^-1 M^-1):
      690 nm: eps_HbO = 276.00, eps_HbR = 2051.96
      830 nm: eps_HbO = 974.00, eps_HbR = 693.04
    Forward physical law:
      OD_ln(lambda, t) = ln(10) * L_cm * DPF * (eps_HbO * dHbO(t) + eps_HbR * dHbR(t))
    where L_cm = 3.0 cm (0.03 m), DPF = 6.0, and concentrations are in M (1 uM = 1e-6 M).
    Note: MNE's _load_absorption uses 0.2303 instead of ln(10)/10 = 0.230258509, introducing
    an exact analytical factor of ln(10)/2.303 = 0.99981984 (~0.018% relative bias).
    Tolerance: rtol=3e-4 accounts strictly for that known 0.018% constant difference.
    """
    t = np.linspace(0, 60, 1200, endpoint=False)
    true_hbo_uM = 2.0 * np.sin(2 * np.pi * 0.05 * t)
    true_hbr_uM = -0.7 * np.sin(2 * np.pi * 0.05 * t)
    true_conc_M = np.vstack([true_hbo_uM, true_hbr_uM]) * 1e-6

    eps_base10 = np.array([[276.00, 2051.96], [974.00, 693.04]])  # cm^-1 M^-1
    L_cm = 3.0
    dpf = 6.0
    od_ln_forward = np.log(10.0) * L_cm * dpf * (eps_base10 @ true_conc_M)

    info = mne.create_info(["S1_D1 690", "S1_D1 830"], sfreq=20.0, ch_types="fnirs_od")
    for ch, w in zip(info["chs"], (690.0, 830.0)):
        ch["loc"][9] = w
    raw_od = mne.io.RawArray(od_ln_forward, info, verbose=False)

    raw_hb = beer_lambert_law(raw_od, ppf=dpf, sd_distances=0.03)
    assert raw_hb.ch_names == ["S1_D1 hbo", "S1_D1 hbr"]
    rec_uM = raw_hb.get_data() * 1e6

    # Check recovery within 0.025% (dominated by MNE's 0.2303 vs ln(10)/10 rounding)
    np.testing.assert_allclose(rec_uM[0], true_hbo_uM, rtol=3e-4, atol=1e-6)
    np.testing.assert_allclose(rec_uM[1], true_hbr_uM, rtol=3e-4, atol=1e-6)

    # Verify exact analytical match to 0.2303 convention to 1e-12 uM
    scale = np.log(10.0) / 2.303
    np.testing.assert_allclose(rec_uM[0], true_hbo_uM * scale, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(rec_uM[1], true_hbr_uM * scale, rtol=1e-11, atol=1e-12)

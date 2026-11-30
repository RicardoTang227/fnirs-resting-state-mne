"""Scientific regression tests for wavelength-pair QC and pairing validation."""

import mne
import numpy as np
import pytest

from fnirs_rs_helpers import (
    evaluate_wavelength_pair_qc,
    parse_fnirs_sd_pairs,
    reorder_and_validate_pairs,
)


def _make_raw(ch_names, data, sfreq=20.0):
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="fnirs_cw_amplitude")
    for ch in info["chs"]:
        try:
            wl = float(ch["ch_name"].split(" ")[1]) if " " in ch["ch_name"] else 690.0
        except ValueError:
            wl = 690.0
        ch["loc"][9] = wl
    return mne.io.RawArray(np.asarray(data, dtype=float), info, verbose=False)


def test_pair_qc_single_wavelength_failure_propagates():
    """If only 690 nm fails CV>15%, both 690 and 830 channels of S1_D1 must be rejected.

    Expected: S1_D1 rejected (n_pairs_good=1), S2_D2 retained; bad_ch_names contains both wavelengths of S1_D1.
    Tolerance: exact set equality.
    """
    rng = np.random.default_rng(42)
    n = 1000
    # S1_D1 690 has CV ~ 25% (>15%), S1_D1 830 has CV ~ 2% (<=15%)
    s1_690 = 1.0 + 0.25 * rng.standard_normal(n)
    s1_830 = 1.0 + 0.02 * rng.standard_normal(n)
    s2_690 = 1.0 + 0.02 * rng.standard_normal(n)
    s2_830 = 1.0 + 0.02 * rng.standard_normal(n)
    raw = _make_raw(
        ["S1_D1 690", "S1_D1 830", "S2_D2 690", "S2_D2 830"],
        [s1_690, s1_830, s2_690, s2_830],
    )
    res = evaluate_wavelength_pair_qc(raw, cv_threshold_pct=15.0)
    assert res["n_pairs_total"] == 2
    assert res["n_pairs_good"] == 1
    assert res["good_pair_ids"] == ["S2_D2"]
    assert set(res["bad_ch_names"]) == {"S1_D1 690", "S1_D1 830"}


def test_pair_qc_all_pass_and_both_fail():
    """Verify 0/2 bad when all pass and 2/2 bad when both fail (high CV + flatline)."""
    rng = np.random.default_rng(7)
    n = 500
    raw_pass = _make_raw(
        ["S1_D1 690", "S1_D1 830", "S2_D2 690", "S2_D2 830"],
        [1.0 + 0.01 * rng.standard_normal(n) for _ in range(4)],
    )
    assert evaluate_wavelength_pair_qc(raw_pass)["n_pairs_good"] == 2

    raw_fail = _make_raw(
        ["S1_D1 690", "S1_D1 830", "S2_D2 690", "S2_D2 830"],
        [
            1.0 + 0.30 * rng.standard_normal(n),
            1.0 + 0.30 * rng.standard_normal(n),
            np.full(n, 0.5),  # flatline CV=0% must STILL fail!
            1.0 + 0.01 * rng.standard_normal(n),
        ],
    )
    res_fail = evaluate_wavelength_pair_qc(raw_fail)
    assert res_fail["n_pairs_good"] == 0
    assert "690:flatline" in res_fail["pair_results"]["S2_D2"]["reasons"]


def test_shuffled_noncontiguous_channels_and_reordering():
    """Shuffled non-contiguous channel ordering must group by S-D ID and reorder cleanly for MBLL."""
    rng = np.random.default_rng(11)
    n = 400
    # Grouped by wavelength rather than interleaved: [S1_D1 690, S2_D2 690, S2_D2 830, S1_D1 830]
    s1_690 = 1.0 + 0.30 * rng.standard_normal(n)  # bad
    s2_690 = 1.0 + 0.02 * rng.standard_normal(n)
    s2_830 = 1.0 + 0.02 * rng.standard_normal(n)
    s1_830 = 1.0 + 0.02 * rng.standard_normal(n)
    raw = _make_raw(
        ["S1_D1 690", "S2_D2 690", "S2_D2 830", "S1_D1 830"],
        [s1_690, s2_690, s2_830, s1_830],
    )
    res = evaluate_wavelength_pair_qc(raw)
    assert res["good_pair_ids"] == ["S2_D2"]
    assert set(res["bad_ch_names"]) == {"S1_D1 690", "S1_D1 830"}

    raw_ord = reorder_and_validate_pairs(raw)
    assert raw_ord.ch_names == ["S1_D1 690", "S1_D1 830", "S2_D2 690", "S2_D2 830"]


@pytest.mark.parametrize(
    "bad_names",
    [
        ["S1_D1 690", "S2_D2 690", "S2_D2 830"],          # missing 830 for S1_D1
        ["S1_D1 690", "S1_D1 690", "S1_D1 830"],          # duplicate wavelength
        ["CH1(690.0)", "CH1(830.0)"],                      # malformed identifier
        ["S1_D1 690", "S1_D1 760"],                        # unexpected wavelength
    ],
)
def test_invalid_or_incomplete_pairs_rejected(bad_names):
    """Missing, duplicate, unexpected, or malformed channel names must raise explicit errors."""
    pairs, errors = parse_fnirs_sd_pairs(bad_names, expected_wavelengths=(690.0, 830.0))
    assert len(errors) > 0
    raw = _make_raw(bad_names, np.ones((len(bad_names), 20)))
    with pytest.raises(ValueError):
        evaluate_wavelength_pair_qc(raw)
    with pytest.raises(ValueError):
        reorder_and_validate_pairs(raw)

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


def test_pair_qc_min_intensity_boundaries_and_labels():
    """Distinguish nonpositive (<=0) from positive below-threshold (<min_intensity), with exact equality accepted."""
    n = 200
    t = np.linspace(0, 2 * np.pi, n)
    good_wave = 1.0 + 0.01 * np.sin(t)

    # Negative, exact zero, positive below min_intensity=0.05, exact threshold 0.05, above threshold
    x_neg = good_wave.copy()
    x_neg[5] = -0.1
    x_zero = good_wave.copy()
    x_zero[5] = 0.0
    x_low_pos = np.full(n, 0.049)
    x_low_pos[5] = 0.048  # strictly positive in (0, 0.05), low CV (<1%)
    x_low_pos[10] = 0.0495
    x_exact = np.full(n, 0.055)
    x_exact[5] = 0.05     # exact IEEE-754 float64 0.05 at threshold, low CV (<1%)
    x_exact[10] = 0.056
    assert float(np.min(x_exact)) == 0.05
    x_above = 0.20 + 0.005 * np.sin(t)

    raw = _make_raw(
        [
            "S1_D1 690", "S1_D1 830",  # negative -> nonpositive
            "S2_D2 690", "S2_D2 830",  # zero -> nonpositive
            "S3_D3 690", "S3_D3 830",  # positive < min_intensity -> below_min_intensity (NOT nonpositive)
            "S4_D4 690", "S4_D4 830",  # min == 0.05 exactly -> accepted
            "S5_D5 690", "S5_D5 830",  # strictly above -> accepted
        ],
        [
            x_neg, good_wave,
            x_zero, good_wave,
            x_low_pos, good_wave,
            x_exact, good_wave,
            x_above, good_wave,
        ],
    )
    res = evaluate_wavelength_pair_qc(raw, min_intensity=0.05, cv_threshold_pct=15.0)
    assert res["good_pair_ids"] == ["S4_D4", "S5_D5"]

    r1 = res["pair_results"]["S1_D1"]["reasons"]
    assert "690:nonpositive" in r1 and not any("below_min_intensity" in s for s in r1)

    r2 = res["pair_results"]["S2_D2"]["reasons"]
    assert "690:nonpositive" in r2 and not any("below_min_intensity" in s for s in r2)

    r3 = res["pair_results"]["S3_D3"]["reasons"]
    assert "690:below_min_intensity" in r3 and not any("nonpositive" in s for s in r3)

    # Disabling intensity check via min_intensity=-np.inf ignores intensity floor
    res_noint = evaluate_wavelength_pair_qc(raw, min_intensity=-np.inf, cv_threshold_pct=np.inf, min_std=-np.inf)
    assert res_noint["n_pairs_good"] == 5


def test_pair_qc_sci_threshold_and_multiple_reasons():
    """Verify sci_threshold boundary (exact equality accepted), NaN SCI rejection, and multiple failure tags."""
    n = 300
    t = np.linspace(0, 4 * np.pi, n)
    clean = 1.0 + 0.01 * np.sin(t)
    # S1_D1: SCI == 0.70 (exact equality accepted)
    # S2_D2: SCI == 0.699 (rejected)
    # S3_D3: SCI == np.nan (rejected)
    # S4_D4: positive below min_intensity=0.05 + high CV + low SCI on 690; flatline on 830
    rng = np.random.default_rng(19)
    bad_690 = np.clip(0.03 + 0.02 * rng.standard_normal(n), 0.005, 0.15)  # strictly > 0, min < 0.05, CV > 15%
    flat_830 = np.full(n, 1.0)

    raw = _make_raw(
        [
            "S1_D1 690", "S1_D1 830",
            "S2_D2 690", "S2_D2 830",
            "S3_D3 690", "S3_D3 830",
            "S4_D4 690", "S4_D4 830",
        ],
        [clean, clean, clean, clean, clean, clean, bad_690, flat_830],
    )
    sci_scores = np.array([0.70, 0.70, 0.699, 0.699, np.nan, np.nan, 0.40, 0.40])
    res = evaluate_wavelength_pair_qc(
        raw,
        min_intensity=0.05,
        cv_threshold_pct=15.0,
        sci_scores=sci_scores,
        sci_threshold=0.70,
    )
    assert res["good_pair_ids"] == ["S1_D1"]
    assert "690:sci<0.7" in res["pair_results"]["S2_D2"]["reasons"]
    assert "690:sci<0.7" in res["pair_results"]["S3_D3"]["reasons"]

    r4 = set(res["pair_results"]["S4_D4"]["reasons"])
    assert {"690:below_min_intensity", "690:cv>15.0", "690:sci<0.7", "830:flatline", "830:sci<0.7"}.issubset(r4)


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
    ("bad_names", "expected_msg"),
    [
        (["S1_D1 690", "S2_D2 690", "S2_D2 830"], "Incomplete wavelength pair"),
        (["S1_D1 690", "S1_D1 690", "S1_D1 830"], "Duplicate wavelength"),
        (["CH1(690.0)", "CH1(830.0)"], "Malformed fNIRS channel name"),
        (["S1_D1 690", "S1_D1 760"], "Unexpected wavelength"),
    ],
)
def test_parse_fnirs_sd_pairs_rejects_invalid_and_duplicate_names(bad_names, expected_msg):
    """Test parser directly on missing, duplicate, malformed, and unexpected names without MNE renaming."""
    _, errors = parse_fnirs_sd_pairs(bad_names, expected_wavelengths=(690.0, 830.0))
    assert any(expected_msg in err for err in errors)


@pytest.mark.parametrize(
    "unique_bad_names",
    [
        ["S1_D1 690", "S2_D2 690", "S2_D2 830"],  # incomplete pair
        ["CH1(690.0)", "CH1(830.0)"],              # malformed identifier
        ["S1_D1 690", "S1_D1 760"],                # unexpected wavelength
    ],
)
def test_raw_helpers_reject_unique_invalid_channel_names(unique_bad_names):
    """Raw-level QC and reordering helpers raise ValueError on invalid unique channel names."""
    raw = _make_raw(unique_bad_names, np.ones((len(unique_bad_names), 20)))
    with pytest.raises(ValueError):
        evaluate_wavelength_pair_qc(raw)
    with pytest.raises(ValueError):
        reorder_and_validate_pairs(raw)


def test_duplicate_names_in_mne_create_info_warn_explicitly():
    """Verify MNE's duplicate-channel RuntimeWarning explicitly rather than emitting an uncaptured warning."""
    dup_names = ["S1_D1 690", "S1_D1 690", "S1_D1 830"]
    with pytest.warns(RuntimeWarning, match="Channel names are not unique"):
        raw_dup = _make_raw(dup_names, np.ones((3, 20)))
    with pytest.raises(ValueError):
        evaluate_wavelength_pair_qc(raw_dup)

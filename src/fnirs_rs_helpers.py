"""Focused, reusable resting-state fNIRS helpers shared across notebooks and tests."""

from __future__ import annotations

import re
from typing import Sequence

import mne
import numpy as np
from scipy import stats

_SD_WL_PATTERN = re.compile(r"^(S\d+_D\d+)\s+(\d+(?:\.\d+)?)$")


def parse_fnirs_sd_pairs(
    ch_names: Sequence[str],
    expected_wavelengths: Sequence[float] = (690.0, 830.0),
) -> tuple[dict[str, dict[float, int]], list[str]]:
    """Group channel indices by source-detector pair without assuming contiguous order.

    Parameters
    ----------
    ch_names : sequence of str
        MNE fNIRS channel names formatted as ``"S<src>_D<det> <wl>"``.
    expected_wavelengths : sequence of float
        Wavelengths (nm) expected for every valid source-detector pair.

    Returns
    -------
    pairs : dict
        Mapping ``pair_id -> {wavelength_float: channel_index}`` for complete, valid pairs.
    errors : list of str
        Validation error messages for malformed, duplicate, or incomplete pairs.
    """
    expected = tuple(sorted(float(w) for w in expected_wavelengths))
    raw_map: dict[str, dict[float, int]] = {}
    errors: list[str] = []

    for idx, name in enumerate(ch_names):
        m = _SD_WL_PATTERN.match(str(name).strip())
        if not m:
            errors.append(f"Malformed fNIRS channel name at index {idx}: {name!r}")
            continue
        pair_id, wl_str = m.group(1), m.group(2)
        wl = float(wl_str)
        if wl not in expected:
            errors.append(f"Unexpected wavelength {wl} nm for pair {pair_id} (expected {expected})")
            continue
        pair_dict = raw_map.setdefault(pair_id, {})
        if wl in pair_dict:
            errors.append(f"Duplicate wavelength {wl} nm for pair {pair_id}")
            continue
        pair_dict[wl] = idx

    complete_pairs: dict[str, dict[float, int]] = {}
    for pair_id, wl_map in raw_map.items():
        missing = [w for w in expected if w not in wl_map]
        if missing:
            errors.append(f"Incomplete wavelength pair {pair_id}: missing {missing}")
        else:
            complete_pairs[pair_id] = {w: wl_map[w] for w in expected}

    return complete_pairs, errors


def evaluate_wavelength_pair_qc(
    raw: mne.io.BaseRaw,
    expected_wavelengths: Sequence[float] = (690.0, 830.0),
    cv_threshold_pct: float = 15.0,
    min_std: float = 1e-12,
    min_intensity: float = 0.0,
    sci_scores: np.ndarray | None = None,
    sci_threshold: float | None = None,
) -> dict:
    """Evaluate channel-pair quality control across non-contiguous or shuffled channels.

    A source-detector pair fails if ANY constituent wavelength exhibits:
    - nonfinite values (``<wl>:nonfinite``),
    - when ``min_intensity >= 0.0``:
      - non-positive intensities ``x <= 0.0`` (``<wl>:nonpositive``; exact ``0.0`` is always
        rejected when intensity checks are active),
      - strictly positive intensities below a positive threshold
        ``0.0 < x < min_intensity`` (``<wl>:below_min_intensity``; equality
        ``x == min_intensity`` for ``min_intensity > 0.0`` is accepted),
    - standard deviation <= ``min_std`` (``<wl>:flatline``),
    - non-positive mean intensity ``mean <= 0`` (``<wl>:nonpositive_mean``),
    - coefficient of variation (``ddof=1``) > ``cv_threshold_pct`` (``<wl>:cv><thresh>``), or
    - ``sci_scores < sci_threshold`` or nonfinite SCI (``<wl>:sci<<thresh>``; equality
      ``sci == sci_threshold`` is accepted).

    Passing ``min_intensity < 0.0`` disables the raw intensity floor check.
    """
    pairs, errors = parse_fnirs_sd_pairs(raw.ch_names, expected_wavelengths=expected_wavelengths)
    if errors:
        raise ValueError("Invalid fNIRS wavelength pairing:\n  " + "\n  ".join(errors))

    data = raw.get_data()
    pair_results = {}
    bad_ch_names: list[str] = []
    good_pair_ids: list[str] = []

    for pair_id, wl_map in pairs.items():
        pair_bad = False
        reasons = []
        wl_cvs = {}
        for wl, idx in wl_map.items():
            x = data[idx]
            if not np.all(np.isfinite(x)):
                pair_bad = True
                reasons.append(f"{wl:g}:nonfinite")
                wl_cvs[wl] = np.nan
            else:
                mean_val = float(np.mean(x))
                std_val = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
                if min_intensity >= 0.0:
                    if np.any(x <= 0.0):
                        pair_bad = True
                        reasons.append(f"{wl:g}:nonpositive")
                    if min_intensity > 0.0 and np.any((x > 0.0) & (x < min_intensity)):
                        pair_bad = True
                        reasons.append(f"{wl:g}:below_min_intensity")
                if std_val <= min_std:
                    pair_bad = True
                    reasons.append(f"{wl:g}:flatline")
                    wl_cvs[wl] = 0.0
                elif mean_val <= 0:
                    pair_bad = True
                    reasons.append(f"{wl:g}:nonpositive_mean")
                    wl_cvs[wl] = np.inf
                else:
                    cv = (std_val / mean_val) * 100.0
                    wl_cvs[wl] = cv
                    if cv > cv_threshold_pct:
                        pair_bad = True
                        reasons.append(f"{wl:g}:cv>{cv_threshold_pct}")

            if sci_scores is not None and sci_threshold is not None:
                if not np.isfinite(sci_scores[idx]) or sci_scores[idx] < sci_threshold:
                    pair_bad = True
                    reasons.append(f"{wl:g}:sci<{sci_threshold}")

        pair_results[pair_id] = {"good": not pair_bad, "reasons": reasons, "cvs": wl_cvs}
        if pair_bad:
            for idx in wl_map.values():
                bad_ch_names.append(raw.ch_names[idx])
        else:
            good_pair_ids.append(pair_id)

    return {
        "n_pairs_total": len(pairs),
        "n_pairs_good": len(good_pair_ids),
        "good_pair_ids": good_pair_ids,
        "bad_ch_names": bad_ch_names,
        "pair_results": pair_results,
    }


def reorder_and_validate_pairs(
    raw: mne.io.BaseRaw,
    expected_wavelengths: Sequence[float] = (690.0, 830.0),
) -> mne.io.BaseRaw:
    """Validate complete wavelength pairing and return a copy ordered contiguously per pair."""
    pairs, errors = parse_fnirs_sd_pairs(raw.ch_names, expected_wavelengths=expected_wavelengths)
    if errors:
        raise ValueError("Cannot run MBLL on invalid/incomplete pairs:\n  " + "\n  ".join(errors))
    ordered_names = [raw.ch_names[pairs[p][w]] for p in pairs for w in sorted(pairs[p])]
    if ordered_names == raw.ch_names:
        return raw.copy()
    return raw.copy().pick(ordered_names)


def map_qc_to_sd_pair_locations(
    raw_orig: mne.io.BaseRaw,
    qc_stage1: dict,
    qc_stage2: dict,
    expected_wavelengths: Sequence[float] = (690.0, 830.0),
    coord_atol: float = 1e-9,
) -> dict:
    """Map two-stage QC statuses onto unique source-detector pair spatial locations.

    Associates Stage-1 (pre-OD) and Stage-2 (SCI on Stage-1 survivors) QC outcomes by
    canonical ``"S<src>_D<det>"`` pair identifier rather than post-drop row indices, verifies
    that all wavelengths belonging to a pair share identical finite head/probe coordinates,
    and returns exactly one spatial entry per pair without modifying coordinates.
    """
    pairs, errors = parse_fnirs_sd_pairs(raw_orig.ch_names, expected_wavelengths=expected_wavelengths)
    if errors:
        raise ValueError("Invalid fNIRS wavelength pairing:\n  " + "\n  ".join(errors))

    s1_results = qc_stage1.get("pair_results")
    s2_results = qc_stage2.get("pair_results")
    if s1_results is None or s2_results is None:
        raise ValueError("qc_stage1 and qc_stage2 must contain 'pair_results'.")
    if set(s1_results.keys()) != set(pairs.keys()):
        raise ValueError("qc_stage1 pair_results keys do not match raw_orig S-D pairs.")

    s1_good_ids = {pid for pid, res in s1_results.items() if res["good"]}
    if set(s2_results.keys()) != s1_good_ids:
        raise ValueError("qc_stage2 pair_results keys do not match Stage-1 retained S-D pairs.")

    expected_sorted = tuple(sorted(float(w) for w in expected_wavelengths))
    ref_wl = expected_sorted[0]
    chs = raw_orig.info["chs"]

    records = []
    stage1_retained: list[str] = []
    stage1_rejected: list[str] = []
    stage2_rejected: list[str] = []
    final_retained: list[str] = []

    for pair_id, wl_map in pairs.items():
        ref_idx = wl_map[ref_wl]
        ref_ch = chs[ref_idx]
        ref_loc = np.asarray(ref_ch["loc"], dtype=float)
        ref_frame = int(ref_ch["coord_frame"])
        if not np.all(np.isfinite(ref_loc[:9])):
            raise ValueError(f"Nonfinite spatial coordinates for pair {pair_id} ({raw_orig.ch_names[ref_idx]}).")

        for wl in expected_sorted[1:]:
            ch = chs[wl_map[wl]]
            loc = np.asarray(ch["loc"], dtype=float)
            if int(ch["coord_frame"]) != ref_frame:
                raise ValueError(f"Mismatched coord_frame across wavelengths for pair {pair_id}.")
            if not np.all(np.isfinite(loc[:9])) or float(np.max(np.abs(loc[:9] - ref_loc[:9]))) > coord_atol:
                raise ValueError(f"Mismatched spatial coordinates across wavelengths for pair {pair_id}.")

        s1_good = bool(s1_results[pair_id]["good"])
        s2_good = bool(s2_results[pair_id]["good"]) if s1_good else False
        if not s1_good:
            final_status = "stage1_rejected"
            stage1_rejected.append(raw_orig.ch_names[ref_idx])
        elif not s2_good:
            final_status = "stage2_rejected"
            stage1_retained.append(raw_orig.ch_names[ref_idx])
            stage2_rejected.append(raw_orig.ch_names[ref_idx])
        else:
            final_status = "final_retained"
            stage1_retained.append(raw_orig.ch_names[ref_idx])
            final_retained.append(raw_orig.ch_names[ref_idx])

        records.append({
            "pair_id": pair_id,
            "rep_ch_name": raw_orig.ch_names[ref_idx],
            "midpoint_m": ref_loc[:3].copy(),
            "source_pos_m": ref_loc[3:6].copy(),
            "detector_pos_m": ref_loc[6:9].copy(),
            "stage1_passed": s1_good,
            "stage2_passed": s2_good,
            "final_status": final_status,
        })

    midpoints_m = np.vstack([r["midpoint_m"] for r in records]) if records else np.empty((0, 3), dtype=float)
    rep_ch_names = [r["rep_ch_name"] for r in records]
    return {
        "n_original": len(records),
        "n_stage1_retained": len(stage1_retained),
        "n_stage1_rejected": len(stage1_rejected),
        "n_stage2_retained": len(final_retained),
        "n_stage2_rejected": len(stage2_rejected),
        "n_final_retained": len(final_retained),
        "rep_ch_names": rep_ch_names,
        "group_rep_ch_names": {
            "original": rep_ch_names,
            "stage1_retained": stage1_retained,
            "stage1_rejected": stage1_rejected,
            "stage2_rejected": stage2_rejected,
            "final_retained": final_retained,
        },
        "midpoints_m": midpoints_m,
        "records": records,
    }


def extract_roi_raw(
    raw_hb: mne.io.BaseRaw,
    roi_groups: dict[str, Sequence[int]],
) -> mne.io.BaseRaw:
    """Create an ROI Raw object without calling ``combine_channels`` on 1-channel ROIs.

    Raises ``ValueError`` if ``roi_groups`` is empty or any group has 0 channel indices.
    Does not mutate the input ``raw_hb`` object.
    """
    if not roi_groups:
        raise ValueError("roi_groups must contain at least one ROI group.")
    single_raws = []
    multi_groups = {}
    for name, indices in roi_groups.items():
        idx_list = list(indices)
        if len(idx_list) == 0:
            raise ValueError(f"ROI group {name!r} has 0 channels.")
        if len(idx_list) == 1:
            r1 = raw_hb.copy().pick(idx_list)
            r1.rename_channels({r1.ch_names[0]: name})
            single_raws.append(r1)
        else:
            multi_groups[name] = idx_list

    parts = []
    if multi_groups:
        parts.append(mne.channels.combine_channels(raw_hb, groups=multi_groups, method="mean", verbose=False))
    parts.extend(single_raws)

    out = parts[0].copy()
    if len(parts) > 1:
        out.add_channels(parts[1:], force_update_info=True)
    return out.pick(list(roi_groups.keys()))


def compute_amplitude_spectrum(
    x: np.ndarray,
    sfreq: float,
    convention: str = "rfft_single_sided",
    detrend: str | None = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided FFT amplitude spectrum for 1D or 2D (n_ch, n_times) arrays.

    Conventions
    -----------
    - ``"rfft_unscaled"``: ``|rfft(x)| / N`` (legacy pipeline convention).
    - ``"rfft_single_sided"``: physical single-sided amplitude spectrum where DC (bin 0)
      and even-length Nyquist (bin -1) are scaled by ``1/N`` and all interior positive
      frequencies are scaled by ``2/N``, so a unit sinusoid ``A * sin(2*pi*f*t)`` on an
      FFT grid bin recovers exact amplitude ``A``.

    Numerical stability and degeneracy after detrending
    ---------------------------------------------------
    When ``detrend`` is enabled (``"linear"`` or ``"constant"``), the input is first centered
    by subtracting its sample mean (removing large DC offsets before regression), and
    ``detrend="linear"`` uses orthogonal projection onto the centered time vector
    ``u = np.arange(N) - (N - 1) / 2`` (condition number 1.0). The detrended residual
    RMS is compared against a dual float64 precision scale combining two distinct error
    sources: (1) floating-point arithmetic rounding during regression and residual
    subtraction (``eps * rms(x - mean(x))``), and (2) IEEE-754 float64 representation
    quantization loss from storing small oscillations on top of a large DC offset
    (``rms(spacing(|x|))``, via ``hypot(eps * rms(xc), rms(ULP(x)))``). The factor ``16``
    in ``rms(r) <= 16 * hypot(eps * rms(xc), rms(ULP(x)))`` is an empirical conservative
    numerical safety factor (not a formally proven universal bound) selected from
    sensitivity testing across ``4, 8, 16, 32``. Signals falling at or below this bound
    yield an exact zero spectrum rather than dividing residual rounding noise. Because
    float64 quantization limits representability under extreme DC offsets, arbitrarily
    small oscillations near or below ULP precision cannot be recovered cleanly.
    """
    if convention not in ("rfft_unscaled", "rfft_single_sided"):
        raise ValueError(f"Unknown spectrum convention: {convention!r}")
    if detrend not in (None, "linear", "constant"):
        raise ValueError(f"Unknown detrend mode: {detrend!r}")

    arr = np.asarray(x, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")

    n_times = arr.shape[-1]
    if n_times < 2:
        raise ValueError("Need at least 2 samples to compute spectrum.")
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"Sampling frequency must be positive and finite, got {sfreq}.")

    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    is_const = np.ptp(arr, axis=-1) == 0.0
    amp = np.zeros((arr.shape[0], len(freqs)), dtype=float)

    if np.any(~is_const):
        orig_sub = arr[~is_const]
        if detrend is not None:
            # Separate DC offset first, then project orthogonally on centered time index u.
            mean_sub = np.mean(orig_sub, axis=-1, keepdims=True)
            xc = orig_sub - mean_sub
            if detrend == "constant":
                work_sub = xc
            else:
                u = np.arange(n_times, dtype=float) - 0.5 * (n_times - 1)
                u_norm = float(np.linalg.norm(u))
                if u_norm > 0.0:
                    u_unit = u / u_norm
                    proj = xc @ u_unit
                    work_sub = xc - proj[:, np.newaxis] * u_unit[np.newaxis, :]
                else:
                    work_sub = xc

            # Separate regression rounding (eps * rms_xc) and float64 ULP representation limit (ulp_rms);
            # 16 is a conservative empirical safety factor rather than a formal universal proof bound.
            eps = float(np.finfo(float).eps)
            inv_sqrt_n = 1.0 / float(np.sqrt(n_times))
            rms_xc = np.linalg.norm(xc, axis=-1) * inv_sqrt_n
            rms_r = np.linalg.norm(work_sub, axis=-1) * inv_sqrt_n
            ulp_rms = np.linalg.norm(np.spacing(np.abs(orig_sub)), axis=-1) * inv_sqrt_n
            bound = 16.0 * np.hypot(eps * rms_xc, ulp_rms)
            active = rms_r > bound
        else:
            work_sub = orig_sub
            active = np.ones(orig_sub.shape[0], dtype=bool)

        if np.any(active):
            mag = np.abs(np.fft.rfft(work_sub[active], axis=-1))
            if convention == "rfft_unscaled":
                amp_act = mag / n_times
            else:
                amp_act = mag / n_times
                if n_times % 2 == 0:
                    amp_act[..., 1:-1] *= 2.0
                else:
                    amp_act[..., 1:] *= 2.0
            amp_sub = np.zeros((orig_sub.shape[0], len(freqs)), dtype=float)
            amp_sub[active] = amp_act
            amp[~is_const] = amp_sub

    if np.any(is_const) and detrend is None:
        amp[is_const, 0] = np.abs(arr[is_const, 0])

    if squeeze:
        return freqs, amp[0]
    return freqs, amp


def compute_alff_falff(
    x: np.ndarray,
    sfreq: float,
    fmin: float = 0.01,
    fmax: float = 0.08,
    total_fmin: float = 0.01,
    total_fmax: float | None = None,
    convention: str = "rfft_single_sided",
    detrend: str | None = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ALFF and broadband fALFF from the same broadband spectrum.

    Scale-invariant for nonzero amplitude scaling (up to IEEE-754 float64 precision when
    a tiny oscillation is added to a very large DC offset). Returns ``ALFF = 0.0`` and
    ``fALFF = np.nan`` whenever a signal is constant (with detrending enabled), all-zero,
    or numerically degenerate after detrending (``rms(r) <= 16 * hypot(eps * rms(x - mean),
    rms(spacing(|x|)))``), or whenever the denominator sum over ``[total_fmin, total_fmax]``
    vanishes (undefined ``0 / 0`` ratio). Raises ``ValueError`` for invalid/empty bands.
    """
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"Sampling frequency must be positive and finite, got {sfreq}.")
    nyq = sfreq / 2.0
    if total_fmax is None:
        total_fmax = nyq
    if not all(np.isfinite(v) for v in (fmin, fmax, total_fmin, total_fmax)):
        raise ValueError("Frequency bounds must be finite.")
    if not (0.0 <= total_fmin <= fmin < fmax <= total_fmax <= nyq * (1.0 + 1e-12)):
        raise ValueError(
            f"Invalid frequency bounds: [{fmin}, {fmax}] must lie inside "
            f"[{total_fmin}, {total_fmax}] <= Nyquist ({nyq})."
        )

    arr = np.asarray(x, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")
    if arr.shape[-1] < 2:
        raise ValueError("Need at least 2 samples to compute spectrum.")

    freqs = np.fft.rfftfreq(arr.shape[-1], d=1.0 / sfreq)
    low_mask = (freqs >= fmin) & (freqs <= fmax)
    tot_mask = (freqs >= total_fmin) & (freqs <= total_fmax)
    if not np.any(low_mask) or not np.any(tot_mask):
        raise ValueError(
            f"Empty frequency band on FFT grid (df={freqs[1]-freqs[0]:.6g} Hz): "
            f"low_bins={int(low_mask.sum())}, total_bins={int(tot_mask.sum())}."
        )

    n_ch = arr.shape[0]
    alff_out = np.full(n_ch, np.nan, dtype=float)
    falff_out = np.full(n_ch, np.nan, dtype=float)

    for i in range(n_ch):
        row = arr[i]
        if not np.all(np.isfinite(row)):
            continue
        _, amp = compute_amplitude_spectrum(row, sfreq=sfreq, convention=convention, detrend=detrend)
        alff_out[i] = float(np.mean(amp[low_mask]))
        denom = float(np.sum(amp[tot_mask]))
        if denom > 0.0 and np.isfinite(denom):
            falff_out[i] = float(np.sum(amp[low_mask]) / denom)

    if squeeze:
        return alff_out[0], falff_out[0]
    return alff_out, falff_out


def compute_pearson_fisher_z(
    data: np.ndarray,
    clip_r: float = 0.999999,
    diagonal_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric Pearson r and Fisher-z matrices with explicit constant/NaN guards."""
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_channels, n_times), got shape {arr.shape}.")
    if arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"Expected at least 1 channel and 2 timepoints, got shape {arr.shape}.")
    n = arr.shape[0]
    if not np.all(np.isfinite(arr)):
        return np.full((n, n), np.nan), np.full((n, n), np.nan)

    # Identify constant channels without undocumented absolute amplitude thresholds.
    is_const = np.ptp(arr, axis=1) == 0.0
    r_mat = np.full((n, n), np.nan, dtype=float)
    z_mat = np.full((n, n), np.nan, dtype=float)

    valid_idx = np.where(~is_const)[0]
    if len(valid_idx) > 0:
        # Normalize each non-constant row by its max-abs to avoid numerical underflow on tiny amplitudes.
        sub = arr[valid_idx]
        scales = np.max(np.abs(sub), axis=1, keepdims=True)
        sub_norm = np.where(scales > 0.0, sub / scales, sub)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_sub = np.atleast_2d(np.corrcoef(sub_norm))
        r_sub = 0.5 * (r_sub + r_sub.T)
        # Re-check in case variance underflow still yielded NaN correlations.
        bad_sub = ~np.all(np.isfinite(r_sub), axis=1)
        if np.any(bad_sub):
            r_sub[bad_sub, :] = np.nan
            r_sub[:, bad_sub] = np.nan
        good_diag = np.where(~bad_sub)[0]
        r_sub[good_diag, good_diag] = 1.0
        z_sub = np.arctanh(np.clip(r_sub, -clip_r, clip_r))
        z_sub[good_diag, good_diag] = diagonal_value
        r_mat[np.ix_(valid_idx, valid_idx)] = r_sub
        z_mat[np.ix_(valid_idx, valid_idx)] = z_sub

    return r_mat, z_mat


def welch_mean_diff_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """Two-sample Welch t-test with Welch-Satterthwaite CI for mean(x) - mean(y).

    Raises ``ValueError`` if either group has fewer than 2 finite observations or if
    ``alpha`` is not strictly in ``(0, 1)``. When both groups have zero sample variance,
    ``mean_diff`` is preserved while inferential fields (``ci_low``, ``ci_high``, ``t``,
    ``p``, ``df``) are returned as ``np.nan`` because standard error and degrees of
    freedom are undefined. When only one group has zero variance, Welch's formula reduces
    cleanly to the one-sample t-test against the constant group's mean (``df = n_var - 1``).
    """
    if not np.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        raise ValueError(
            f"welch_mean_diff_ci requires non-empty finite groups (got nx={nx}, ny={ny})."
        )
    if nx < 2 or ny < 2:
        raise ValueError(
            f"welch_mean_diff_ci requires at least 2 finite observations per group "
            f"to compute sample variance (got nx={nx}, ny={ny})."
        )
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = mx - my
    se = float(np.sqrt(vx / nx + vy / ny))
    if se == 0.0:
        return {"mean_diff": diff, "ci_low": np.nan, "ci_high": np.nan, "t": np.nan, "p": np.nan, "df": np.nan}
    num = (vx / nx + vy / ny) ** 2
    den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    df = float(num / den)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    if vx == 0.0 or vy == 0.0:
        # Exact Welch reduction when one group is constant avoids SciPy moment precision warnings
        t_stat = diff / se
        p_val = 2.0 * float(stats.t.sf(abs(t_stat), df=df))
    else:
        t_stat, p_val = stats.ttest_ind(x, y, equal_var=False)
    return {
        "mean_diff": diff,
        "ci_low": diff - t_crit * se,
        "ci_high": diff + t_crit * se,
        "t": float(t_stat),
        "p": float(p_val),
        "df": df,
    }


def hedges_g_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Hedges' g standardized mean difference (x - y) with approximate 95% CI."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx < 3 or ny < 3:
        return np.nan, np.nan, np.nan
    s_pool = float(np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2)))
    if s_pool == 0.0:
        return np.nan, np.nan, np.nan
    d = (float(np.mean(x)) - float(np.mean(y))) / s_pool
    J = 1.0 - 3.0 / (4.0 * (nx + ny) - 9.0)
    g = float(d * J)
    se = float(np.sqrt((nx + ny) / (nx * ny) + (g ** 2) / (2.0 * (nx + ny))) * J)
    return g, g - 1.96 * se, g + 1.96 * se

"""Focused, reusable resting-state fNIRS helpers shared across notebooks and tests."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import mne
import numpy as np
from scipy import signal, stats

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
    - nonfinite values,
    - intensity <= ``min_intensity`` (when ``min_intensity`` >= 0),
    - standard deviation <= ``min_std`` (flatline / saturated constant channel),
    - coefficient of variation (``ddof=1``) > ``cv_threshold_pct``, or
    - ``sci_scores < sci_threshold`` (when provided).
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
                continue
            mean_val = float(np.mean(x))
            std_val = float(np.std(x, ddof=1)) if x.size > 1 else 0.0
            if np.any(x <= min_intensity):
                pair_bad = True
                reasons.append(f"{wl:g}:nonpositive")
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


def extract_roi_raw(
    raw_hb: mne.io.BaseRaw,
    roi_groups: dict[str, Sequence[int]],
) -> mne.io.BaseRaw:
    """Create an ROI Raw object without calling combine_channels on 1-channel ROIs."""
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
    """
    arr = np.asarray(x, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")

    n_times = arr.shape[-1]
    if n_times < 2:
        raise ValueError("Need at least 2 samples to compute spectrum.")

    if detrend is not None:
        arr = signal.detrend(arr, axis=-1, type=detrend)

    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    mag = np.abs(np.fft.rfft(arr, axis=-1))

    if convention == "rfft_unscaled":
        amp = mag / n_times
    elif convention == "rfft_single_sided":
        amp = mag / n_times
        if n_times % 2 == 0:
            amp[..., 1:-1] *= 2.0
        else:
            amp[..., 1:] *= 2.0
    else:
        raise ValueError(f"Unknown spectrum convention: {convention!r}")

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

    Handles constant/zero-amplitude signals (fALFF returns ``np.nan`` when
    denominator == 0) and validates frequency bounds.
    """
    nyq = sfreq / 2.0
    if total_fmax is None:
        total_fmax = nyq
    if not (0.0 <= total_fmin <= fmin < fmax <= total_fmax <= nyq + 1e-12):
        raise ValueError(
            f"Invalid frequency bounds: [{fmin}, {fmax}] must lie inside "
            f"[{total_fmin}, {total_fmax}] <= Nyquist ({nyq})."
        )

    arr = np.asarray(x, dtype=float)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[np.newaxis, :]

    n_ch = arr.shape[0]
    alff_out = np.full(n_ch, np.nan, dtype=float)
    falff_out = np.full(n_ch, np.nan, dtype=float)

    for i in range(n_ch):
        row = arr[i]
        if not np.all(np.isfinite(row)):
            continue
        if np.std(row) <= 1e-12:
            alff_out[i] = 0.0
            continue
        freqs, amp = compute_amplitude_spectrum(row, sfreq=sfreq, convention=convention, detrend=detrend)
        low_mask = (freqs >= fmin) & (freqs <= fmax)
        tot_mask = (freqs >= total_fmin) & (freqs <= total_fmax)
        if not np.any(low_mask) or not np.any(tot_mask):
            continue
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
    if not np.all(np.isfinite(arr)):
        n = arr.shape[0]
        return np.full((n, n), np.nan), np.full((n, n), np.nan)

    stds = np.std(arr, axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_mat = np.corrcoef(arr)
    # Enforce exact symmetry and zero-variance NaN propagation
    r_mat = 0.5 * (r_mat + r_mat.T)
    zero_ch = stds <= 1e-15
    if np.any(zero_ch):
        r_mat[zero_ch, :] = np.nan
        r_mat[:, zero_ch] = np.nan

    np.fill_diagonal(r_mat, 1.0)
    r_clipped = np.clip(r_mat, -clip_r, clip_r)
    z_mat = np.arctanh(r_clipped)
    np.fill_diagonal(z_mat, diagonal_value)
    return r_mat, z_mat


def welch_mean_diff_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """Two-sample Welch t-test with Welch-Satterthwaite CI for mean(x) - mean(y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    diff = mx - my
    se = float(np.sqrt(vx / nx + vy / ny))
    if se == 0.0:
        return {"mean_diff": diff, "ci_low": diff, "ci_high": diff, "t": np.nan, "p": np.nan, "df": np.nan}
    num = (vx / nx + vy / ny) ** 2
    den = (vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1)
    df = float(num / den)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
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

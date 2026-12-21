# Reproducible Resting-State fNIRS Workflow with MNE-Python (Public Example)

[![DOI (all versions)](https://zenodo.org/badge/DOI/10.5281/zenodo.25469476.svg)](https://doi.org/10.5281/zenodo.25469476)

A self-contained, reproducible resting-state fNIRS analysis workflow and scientific test suite primarily built on **MNE-Python** (`>=1.13`), with **NumPy** and **SciPy** providing supplementary functional connectivity and spectral (ALFF/fALFF) calculations, demonstrated on publicly available CC0 data from OpenNeuro [`ds007738`](https://openneuro.org/datasets/ds007738) (`v1.0.0`, `doi:10.18112/openneuro.ds007738.v1.0.0`).

> **Scope & Upstream Positioning:** This repository demonstrates a reproducible application, integration, testing, and documentation of existing methods for resting-state fNIRS—covering preprocessing QC, optical density, TDDR, filtering, Modified Beer–Lambert Law conversion, Pearson functional connectivity, and ALFF/fALFF. It does **not** introduce new MNE algorithms or new signal-processing methods, and is not an official MNE module or endorsed upstream tutorial. Optical density, TDDR, SCI, MBLL, SOS IIR filtering, channel combination, and Welch PSD visualization all use existing **MNE-Python** functionality (`mne.preprocessing.nirs`, `mne.channels.combine_channels`, `raw.filter`, `raw.compute_psd`); **MNE-NIRS** (`mne-nirs`) is not directly imported or called by the analysis pipeline and is evaluated separately as a potential upstream documentation destination alongside MNE-Python's fNIRS gallery.

## Citation

For reproducibility, cite the software version you used. For [v1.0.0](https://github.com/RicardoTang227/fnirs-resting-state-mne/releases/tag/v1.0.0), use the following citation.

> Tang, R. (2026). *Reproducible Resting-State fNIRS Workflow with MNE-Python* (v1.0.0) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25469477](https://doi.org/10.5281/zenodo.25469477)

The [project DOI](https://doi.org/10.5281/zenodo.25469476) covers all versions and resolves to the latest release. GitHub provides APA and BibTeX citations through [CITATION.cff](CITATION.cff).

If you use the example recording, also cite Duwadi et al., [*Whole-Head Cocktail Party fNIRS* (OpenNeuro ds007738, v1.0.0)](https://doi.org/10.18112/openneuro.ds007738.v1.0.0).

## Repository Contents

```text
fnirs-resting-state-mne/
├── README.md
├── CITATION.cff
├── LICENSE
├── environment.yml
├── environment-osx-arm64.lock.txt
├── .gitignore
├── notebooks/
│   └── 06_public_resting_state_example.ipynb
├── src/
│   └── fnirs_rs_helpers.py
├── tests/
│   ├── conftest.py
│   ├── test_environment.py
│   ├── test_wavelength_pair_qc.py
│   ├── test_optical_density_mbll.py
│   ├── test_sos_filtering.py
│   ├── test_functional_connectivity.py
│   ├── test_group_stats.py
│   └── test_alff_falff.py
└── figures/
    ├── public_example_qc_sensors.png
    ├── public_example_coverage.png
    ├── public_example_fc_topomap.png
    ├── public_example_psd.png
    └── public_example_alff_falff.png
```

## Setup & Reproduction

Create the isolated conda environment (`mne>=1.13` provides `beer_lambert_law(..., sd_distances=...)` and requires `numpy>=2.1`), register the Jupyter kernel, and run the scientific test suite:

```bash
conda env create -f environment.yml
conda activate fnirs-mne
python -m ipykernel install --user --name fnirs-mne --display-name "Python (fnirs-mne)"
pytest tests -v
```

- `environment.yml` declares the minimal direct runtime, notebook, and test dependencies (`python=3.11`, `numpy>=2.1,<3`, `scipy>=1.14`, `pandas>=2.1`, `matplotlib>=3.9`, `seaborn>=0.13`, `h5py>=3.10`, `jupyterlab>=4.1`, `nbconvert>=7.16`, `ipykernel>=6.29`, `pytest>=8.0`, and `mne>=1.13`).
- An optional `mne-nirs` installation (`pip install mne-nirs>=0.7`) is documented as a comment inside [`environment.yml`](environment.yml) for future upstream compatibility testing only and is not required to run the public notebook or test suite.
- [`environment-osx-arm64.lock.txt`](environment-osx-arm64.lock.txt) records the full `macOS arm64 / Python 3.11.18` developer environment (`fnirs-mne`) audited during development (including optional upstream ecosystem packages such as `mne-nirs`, `mne-connectivity`, `mne-bids`, `nilearn`, and `statsmodels`); it is platform-specific and not universally portable across operating systems or CPU architectures.

Executing [`notebooks/06_public_resting_state_example.ipynb`](notebooks/06_public_resting_state_example.ipynb) downloads `sub-01/nirs/sub-01_task-resting_run-01_nirs.snirf` (`68.63 MiB`, CC0) on demand into `~/mne_data/openneuro-ds007738/` and verifies its SHA-256 digest before analysis.

## Mathematical & Methodological Conventions

1. **Two-Stage Wavelength-Pair Quality Control (`evaluate_wavelength_pair_qc()`):**
   - **Stage 1 (pre-OD raw CW intensity):** Rejects complete source–detector pairs (`133/567` rejected; `434` forwarded) before `optical_density()` if either wavelength contains nonfinite values (`nonfinite`), non-positive intensities (`x <= 0.0`, tagged `nonpositive`, affecting `94` pairs), positive intensities below a positive floor (`0 < x < min_intensity`, tagged `below_min_intensity` when `min_intensity > 0`; equality `x == min_intensity` is accepted for positive thresholds, while exact `0.0` is always rejected when intensity checks are active), flatlines (`std <= 1e-12`, tagged `flatline`), or high CV (`> 15%`). Excluding `<= 0` dropouts beforehand avoids MNE `optical_density()` modifying intensities via `abs(x)` and channel-minimum floor clamping prior to SCI (details below).
   - **Stage 2 (`optical_density()` + `scalp_coupling_index()`):** Converts only Stage-1 valid positive pairs to OD (`0` non-positive warnings) and removes `49/434` pairs with `SCI < 0.70` (equality `SCI == 0.70` is accepted), retaining **`385/567`** complete pairs (`182` total rejected).
2. **Optical Density, TDDR, and Filtering Branches:** Uses existing MNE-Python `optical_density` and `tddr` (`temporal_derivative_distribution_repair`), then separates:
   - **Band-pass (`0.01–0.20 Hz`)**: zero-phase 4th-order Butterworth SOS (`method='iir'`, `output='sos'`) for Pearson functional connectivity.
   - **Spectral Approach A (`0.01 Hz` high-pass, primary retained branch)**: zero-phase 4th-order Butterworth SOS retaining broadband power up to Nyquist ($\approx 4.49\text{ Hz}$).
   - **Spectral Approach B (no `0.01 Hz` high-pass, comparison branch)**: TDDR + MBLL with linear detrending only.
3. **Modified Beer–Lambert Law:** MNE-Python `beer_lambert_law(ppf=6.0)` uses the SNIRF file's 3D source–detector distances (`15.55–42.29 mm`) to compute $\Delta[\text{HbO}]$ and $\Delta[\text{HbR}]$ (`uM`).
4. **Functional Connectivity:** Uses NumPy (`np.corrcoef`, `np.arctanh`) and MNE-Python (`mne.channels.combine_channels`) for channel-wise and geometric sensor-quadrant Pearson correlation (`r`) and Fisher *z* across both HbO and HbR after applying the provisional `y -> -y` alignment into Neuromag head space (`get_ras_to_neuromag_trans`). On the Fisher *z* heatmaps, self-correlation diagonal entries are masked rather than plotted as `0.00`, using a symmetric diverging scale covering all finite off-diagonal values without clipping (`[-2.1, 2.1]`).
5. **Filter-Conditioned ALFF & fALFF (`0.01–0.08 Hz`):** Implements Zang et al. (2007) and Zou et al. (2008) in NumPy (`compute_alff_falff`) using centered orthogonal linear detrending (`u = arange(N) - (N - 1) / 2`) and the physical single-sided FFT amplitude (`2*|rfft|/N` for interior frequencies), alongside a separate MNE `raw.compute_psd(method='welch', window='hann', n_fft=512, n_per_seg=512, n_overlap=256, remove_dc=True)` **Welch PSD demonstration plot** (`figures/public_example_psd.png`; exploratory overview only, not numerical cross-validation of the linear-detrended FFT ALFF/fALFF calculation). After mean-centering and orthogonal linear trend removal, signals whose residual RMS falls within IEEE-754 float64 precision (empirical safety factor `16`: `rms(r) <= 16 * hypot(eps * rms(x - mean(x)), rms(spacing(|x|)))`, calibrated across `{4, 8, 16, 32}` to reject floating-point noise ramps without dropping valid low-amplitude oscillations on large DC offsets) return `ALFF = 0.0` and `fALFF = NaN` rather than dividing negligible numerical noise. Under retained **Approach A**, two-pass `-6.02 dB` cutoff attenuation yields effective amplitude gains `0.516` (`0.01008 Hz`), `0.914` (`0.01344 Hz`), and `0.985` (`0.01680 Hz`), making outputs **filter-conditioned ALFF/fALFF estimates** (a `15 s` crop is used as a pragmatic shared-window choice aligning FC and spectral estimation on `297.48 s`, though residual edge effects may remain because `15 s` is shorter than the `100 s` `0.01 Hz` period and MNE's estimated `padlen = 52.5 s`). Approach B avoids high-pass attenuation but exhibits approximately `9x` greater residual sub-`0.01 Hz` spectral amplitude in this recording (`0.437` vs `0.049 uM`), consistent with stronger slow fluctuations or residual drift, without establishing their physiological vs. instrumental origin or comprehensive crop sensitivity. fALFF is reported against both `[0.01, f_Nyq] Hz` and bounded `[0.01, 2.00] Hz` denominators. Topomap figures use `extrapolate="local"` (`vlim=(0, None)` for nonnegative ALFF/fALFF) and pair HbO/HbR arrays with their respective `Info` structures (`raw_hbo_hp.info` and `raw_hbr_hp.info`).

### Measurement Coverage and QC

![fNIRS Measurement Coverage Before and After Quality Control](figures/public_example_coverage.png)

- **Pair progression:** Original layout (`567` source–detector pairs, each represented once across `760`/`850 nm`) -> Stage 1 raw-intensity QC (`434` retained, `133` rejected) -> Stage 2 SCI filtering (`385` final retained, `49` additional rejected at `SCI < 0.70`).
- **Coverage drivers & interpretation:** Spatial coverage is governed by both the original optode arrangement (zero pairs along the outer ear margins and far-posterior rim) and subsequent QC thinning (most prominently in posterior channels). Empty white regions reflect unmeasured scalp locations rather than zero hemodynamic activity.

## Scientific Limitations & Provisional Assumptions

- **No short-separation or physiological aux channels:** `sub-01` in `ds007738` has zero `< 10 mm` channels and no cardiac/respiratory `/nirs/aux*` regressors, so connectivity and ALFF/fALFF reflect cortical hemodynamics mixed with systemic physiological oscillations.
- **Provisional dataset-specific coordinate alignment:** `ds007738` `v1.0.0` provides `FIFFV_COORD_UNKNOWN` probe coordinates (`AppName='homer3-DataTree'`, `LengthUnit='mm'`) without a BIDS `coordsystem.json` or `optodes.tsv`. Reflecting the raw `y` axis (`diag(1, -1, 1, 1)`) prior to `get_ras_to_neuromag_trans` is derived from internal 10–20 landmarks (`det < 0` raw triad) and should be treated as a provisional dataset-specific heuristic rather than a general SNIRF rule.
- **Pre-OD raw dropout rejection (`<= 0`) and MNE `optical_density()` behavior:** `ds007738` `sub-01` contains `0` strictly negative samples and `790` exact zero (`0.0`) dropout samples (`0.0237%`) across `150` channels (`94` pairs). In `mne 1.13.2`, whenever any sample in `picks` is `<= 0` (either negative `< 0` or exact `0.0`), `optical_density()` emits `RuntimeWarning: Negative intensities encountered. Setting to abs(x)` (the same warning for zeros and negative values), takes `np.abs` across all picked channels, computes `min_ = min(min_, raw._data[pi].min() or min_)` (the smallest channel minimum across **only those picked channels whose post-`abs` minimum is strictly positive**, rather than a global minimum over all positive samples; channels containing `0.0` are skipped by `or min_`, and if every channel contains `0.0` then `min_` stays `inf`), and applies `np.maximum(raw._data[pi], min_, out=...)` across all picked channels (raising both zeros and any positive values `< min_` up to `min_`, altering dropout segments rather than recovering lost intensity). Rejecting all `94` zero-containing pairs (among `133` Stage-1 exclusions) before `optical_density()` prevents this clamping from modifying signals prior to `scalp_coupling_index()`.
- **High-pass conditioning and 15 s edge crop:** Retaining the `0.01 Hz` SOS high-pass suppresses sub-`0.01 Hz` amplitude (approximately `9x` lower residual sub-`0.01 Hz` sum in this recording than Approach B) at the cost of lowest-bin attenuation (`0.516` at `0.01008 Hz`). The `15 s` crop is a pragmatic shared-window choice (`297.48 s`), and residual low-frequency edge effects may remain (`padlen = 52.5 s` is an estimated padding length based on filter ringing rather than a measured transient settling duration).
- **Sensor quadrants vs. cortical anatomy:** Quadrant averages reflect channel midpoint `(x, y)` geometry in aligned Neuromag head space rather than MRI-coregistered brain parcels.
- **Single-subject scope:** The notebook demonstrates the end-to-end single-subject pipeline; group inference requires running across participants in a multi-subject cohort.

## Licensing

- **Original code (`src/`, `tests/`, `notebooks/`):** [BSD-3-Clause](LICENSE) (`Copyright (c) 2026 Ricardo Tang`). No third-party library source code is redistributed in this repository; external scientific libraries (`mne`, `numpy`, `scipy`, `pandas`, `matplotlib`, `seaborn`, `h5py`) are installed separately from upstream distributions under their respective licenses.
- **Demonstration data:** OpenNeuro `ds007738` v1.0.0 (`CC0-1.0`, Public Domain), downloaded on demand rather than bundled in Git.

## Scientific References

- Cope, M., & Delpy, D. T. (1988). System for long-term measurement of cerebral blood and tissue oxygenation on newborn infants by near infra-red transillumination. *Medical & Biological Engineering & Computing*, 26(3), 289–294.
- Duwadi, S., Rogers, D., Boyd, A. D., et al. *Whole-Head Cocktail Party fNIRS*. OpenNeuro `ds007738` v1.0.0 (`doi:10.18112/openneuro.ds007738.v1.0.0`).
- Fishburn, F. A., Ludlum, R. S., Vaidya, C. J., & Medvedev, A. V. (2019). Temporal derivative distribution repair (TDDR): A motion correction method for fNIRS. *NeuroImage*, 184, 171–179.
- Gramfort, A., Luessi, M., Larson, E., et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.
- Luke, R., Larson, E., Shader, M. J., et al. (2021). Analysis methods for measuring passive auditory fNIRS responses generated by a block-design paradigm. *Neurophotonics*, 8(2), 025008.
- Pollonini, L., Olds, C., Abaya, H., et al. (2014). Auditory cortex activation to natural speech and simulated cochlear implant speech measured with functional near-infrared spectroscopy. *Hearing Research*, 309, 84–93.
- Prahl, S. *Optical Absorption of Hemoglobin*, Oregon Medical Laser Center (OMLC).
- Zang, Y.-F., He, Y., Zhu, C.-Z., et al. (2007). Altered baseline brain activity in children with ADHD revealed by resting-state functional MRI. *Brain & Development*, 29(2), 83–91.
- Zou, Q.-H., Zhu, C.-Z., Yang, Y., et al. (2008). An improved approach to detection of amplitude of low-frequency fluctuation (ALFF) for resting-state fMRI: fractional ALFF. *Journal of Neuroscience Methods*, 172(1), 137–141.
- [MNE-Python Documentation](https://mne.tools/stable/index.html) | [MNE-NIRS Documentation](https://mne.tools/mne-nirs/stable/index.html)

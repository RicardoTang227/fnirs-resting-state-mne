# Resting-State fNIRS with MNE-Python and MNE-NIRS (Public Example)

A self-contained, reproducible resting-state fNIRS analysis workflow built on **MNE-Python** (`>=1.13`), **MNE-NIRS**, **NumPy**, and **SciPy**, demonstrated on publicly available CC0 data from OpenNeuro [`ds007738`](https://openneuro.org/datasets/ds007738) (`v1.0.0`, `doi:10.18112/openneuro.ds007738.v1.0.0`).

> **Scope Note:** This repository is an independent, community-developed tutorial and scientific test suite demonstrating resting-state fNIRS workflows with existing MNE/MNE-NIRS APIs. It is not an official MNE module or endorsed upstream tutorial.

## Repository Contents

```text
fnirs-resting-state-mne-public/
├── README.md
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
│   └── test_alff_falff.py
└── figures/
    ├── public_example_qc_sensors.png
    ├── public_example_fc_topomap.png
    └── public_example_alff_falff.png
```

## Setup & Reproduction

Create the isolated conda environment (`mne>=1.13` provides `beer_lambert_law(..., sd_distances=...)`), register the Jupyter kernel, and run the scientific test suite:

```bash
conda env create -f environment.yml
conda activate fnirs-mne
python -m ipykernel install --user --name fnirs-mne --display-name "Python (fnirs-mne)"
pytest tests -v
```

A platform-specific package freeze for `macOS arm64 / Python 3.11.18` is provided in [`environment-osx-arm64.lock.txt`](environment-osx-arm64.lock.txt) for exact environment auditing on matching hardware; it is not universally portable across operating systems or CPU architectures.

Executing [`notebooks/06_public_resting_state_example.ipynb`](notebooks/06_public_resting_state_example.ipynb) downloads `sub-01/nirs/sub-01_task-resting_run-01_nirs.snirf` (`68.63 MiB`, CC0) on demand into `~/mne_data/openneuro-ds007738/` and verifies its SHA-256 digest before analysis.

## Mathematical & Methodological Conventions

1. **Wavelength-Pair Quality Control:** Evaluates complete source–detector pairs across both wavelengths (`evaluate_wavelength_pair_qc`, `reorder_and_validate_pairs`) so failing one wavelength rejects the entire channel pair consistently (`Scalp Coupling Index >= 0.70`, flatline check, CV check).
2. **Optical Density, TDDR, and Dual-Branch SOS Filtering:** Applies `optical_density` and `tddr`, then separates:
   - **Band-pass (`0.01–0.20 Hz`)**: zero-phase 4th-order Butterworth SOS (`method='iir'`, `output='sos'`) for Pearson functional connectivity and narrowband checks.
   - **Broadband high-pass (`0.01 Hz`)**: zero-phase 4th-order Butterworth SOS preserving power up to Nyquist ($\approx 4.49\text{ Hz}$) for valid fALFF denominators.
3. **Modified Beer–Lambert Law:** `beer_lambert_law(ppf=6.0)` uses the SNIRF file's 3D source–detector distances (`15.55–42.29 mm`) to compute $\Delta[\text{HbO}]$ and $\Delta[\text{HbR}]$ (`uM`).
4. **Functional Connectivity:** Computes channel-wise and geometric sensor-quadrant Pearson correlation (`r`) and Fisher *z* (`arctanh(r)`) for both HbO and HbR after verifying coordinate alignment from `FIFFV_COORD_UNKNOWN` into Neuromag head space (`get_ras_to_neuromag_trans`).
5. **ALFF & fALFF (`0.01–0.08 Hz`):** Follows Zang et al. (2007) and Zou et al. (2008) using the linearly detrended physical single-sided FFT amplitude (`2*|rfft|/N` for interior frequencies) alongside `raw.compute_psd` Welch verification, computing fALFF against both `[0.01, f_Nyq] Hz` and bounded `[0.01, 2.00] Hz` broadband denominators from the high-pass branch.

## Scientific Limitations

- **No short-separation or physiological aux channels:** `sub-01` in `ds007738` has zero `< 10 mm` channels and no cardiac/respiratory `/nirs/aux*` regressors, so connectivity and ALFF/fALFF reflect cortical hemodynamics mixed with systemic physiological oscillations.
- **Sensor quadrants vs. cortical anatomy:** Quadrant averages reflect channel midpoint `(x, y)` geometry in aligned Neuromag head space rather than MRI-coregistered brain parcels.
- **Single-subject scope:** The notebook demonstrates the end-to-end single-subject pipeline; group inference requires running across participants in the full cohort.

## References & Upstream Ecosystem

- [MNE-Python](https://mne.tools/stable/index.html)
- [MNE-NIRS](https://mne.tools/mne-nirs/stable/index.html)
- OpenNeuro Dataset `ds007738` (`v1.0.0`): [openneuro.org/datasets/ds007738](https://openneuro.org/datasets/ds007738)

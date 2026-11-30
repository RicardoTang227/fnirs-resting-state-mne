"""Environment validation checks for the resting-state fNIRS MNE project."""

from importlib import import_module
from importlib.metadata import version


REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("statsmodels", "statsmodels"),
    ("sklearn", "scikit-learn"),
    ("mne", "mne"),
    ("mne_nirs", "mne-nirs"),
    ("mne_connectivity", "mne-connectivity"),
    ("mne_bids", "mne-bids"),
    ("nilearn", "nilearn"),
    ("h5io", "h5io"),
    ("pywt", "PyWavelets"),
    ("nbconvert", "nbconvert"),
]


def test_required_imports_and_versions():
    """Verify core scientific, MNE ecosystem, and notebook packages import cleanly."""
    loaded = {}
    for module_name, dist_name in REQUIRED_PACKAGES:
        mod = import_module(module_name)
        assert mod is not None
        loaded[module_name] = version(dist_name)

    import mne
    import mne_nirs

    assert hasattr(mne.preprocessing.nirs, "optical_density")
    assert hasattr(mne.preprocessing.nirs, "beer_lambert_law")
    assert hasattr(mne.preprocessing.nirs, "scalp_coupling_index")
    assert hasattr(mne.preprocessing.nirs, "temporal_derivative_distribution_repair")
    assert hasattr(mne_nirs, "signal_enhancement")
    assert loaded["numpy"].startswith("2.")


def test_sys_info_runs():
    """Verify mne.sys_info() executes without raising an error."""
    import io
    import mne

    buf = io.StringIO()
    mne.sys_info(fid=buf)
    info_text = buf.getvalue()
    assert "Platform" in info_text
    assert "mne" in info_text

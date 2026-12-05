"""Environment validation checks for the resting-state fNIRS MNE project."""

from importlib import import_module
from importlib.metadata import version
from packaging.version import Version


REQUIRED_PACKAGES = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("h5py", "h5py"),
    ("mne", "mne"),
    ("nbconvert", "nbconvert"),
    ("ipykernel", "ipykernel"),
    ("pytest", "pytest"),
]


def test_required_imports_and_versions():
    """Verify minimal direct scientific, HDF5, MNE-Python, and notebook packages import cleanly."""
    loaded = {}
    for module_name, dist_name in REQUIRED_PACKAGES:
        mod = import_module(module_name)
        assert mod is not None
        loaded[module_name] = version(dist_name)

    import h5py
    import mne

    assert hasattr(h5py, "File")
    assert hasattr(mne.io, "read_raw_snirf")
    assert hasattr(mne.preprocessing.nirs, "optical_density")
    assert hasattr(mne.preprocessing.nirs, "beer_lambert_law")
    assert hasattr(mne.preprocessing.nirs, "scalp_coupling_index")
    assert hasattr(mne.preprocessing.nirs, "temporal_derivative_distribution_repair")
    assert hasattr(mne.preprocessing.nirs, "source_detector_distances")

    # MNE 1.13 requires NumPy >= 2.1, < 3.0
    assert Version("2.1") <= Version(loaded["numpy"]) < Version("3.0")
    assert Version(loaded["mne"]) >= Version("1.13")


def test_sys_info_runs():
    """Verify mne.sys_info() executes without raising an error."""
    import io
    import mne

    buf = io.StringIO()
    mne.sys_info(fid=buf)
    info_text = buf.getvalue()
    assert "Platform" in info_text
    assert "mne" in info_text

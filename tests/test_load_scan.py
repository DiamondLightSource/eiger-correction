"""load_scan reads the scan and its companion files (detector metadata)."""

import json

import h5py
import numpy as np
import pytest

import eiger_correction.eiger_workflow as workflow


def write_scan(directory, threshold_ev: float | None = 38350.0):
    """The minimal files load_scan reads: scan, I0, metadata and two frames"""
    stem = directory / "i15-1-1"
    with h5py.File(f"{stem}.nxs", "w") as f:
        f["entry/fastcs_eiger/tth"] = np.array([10.0, 20.0])
        f["entry/plan_metadata/geometry_calibration"] = json.dumps(
            {"detector_config": {"orientation": 3}, "wavelength": 1.6167e-11}
        )
    with h5py.File(f"{stem}-i0.h5", "w") as f:
        f["entry/data/data"] = np.array([1.0, 1.0])
    with h5py.File(f"{stem}-fastcs_eiger_meta.h5", "w") as f:
        f["mask"] = np.zeros((512, 1028), dtype=np.uint32)
        f["_dectris/incident_energy"] = np.array([76700.0])
        f["_dectris/sensor_thickness"] = np.array([0.00075])
        f["_dectris/sensor_material"] = np.array([b"CdTe"])
        if threshold_ev is not None:
            f[workflow.THRESHOLD_PATH] = np.array([threshold_ev])
    with h5py.File(f"{stem}-fastcs_eiger_000001.h5", "w") as f:
        f["data"] = np.zeros((2, 512, 1028), dtype=np.uint16)
    return f"{stem}.nxs"


def test_the_energy_threshold_is_read_in_kev(tmp_path):
    scan = workflow.load_scan(write_scan(tmp_path))
    assert scan.threshold_kev == pytest.approx(38.35)
    assert scan.thickness_m == pytest.approx(0.00075)
    assert scan.energy_kev == pytest.approx(76.7)


def test_a_missing_threshold_is_none(tmp_path):
    assert workflow.load_scan(write_scan(tmp_path, None)).threshold_kev is None


def test_subsets_keep_the_threshold(tmp_path):
    scan = workflow.load_scan(write_scan(tmp_path))
    assert workflow.subset_scan(scan, [1]).threshold_kev == pytest.approx(38.35)

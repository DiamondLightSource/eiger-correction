"""Sub-wedge consistency check (anisotropy.py, check_anisotropy)."""

import numpy as np
import pytest

from eiger_correction import anisotropy
from eiger_correction.extract_eiger_corrections import check_anisotropy

Q = np.linspace(1.0, 20.0, 400)


def _halves(ratio=1.0, sigma=1e-3, q_from=0.0):
    low = 10 + np.sin(Q)
    high = low * np.where(Q >= q_from, ratio, 1.0)
    return Q, low, high, np.full(Q.size, sigma), np.full(Q.size, sigma)


def test_isotropic_halves_pass():
    result = anisotropy.compare(*_halves(), max_asymmetry=0.02)
    assert result["warning"] is None and not result["flagged_bands"]
    assert result["bands"][0]["q_min"] == 0.0
    assert result["band_width_angstrom_inverse"] == anisotropy.BAND_WIDTH
    assert all(b["relative_difference"] == pytest.approx(0) for b in result["bands"])


def test_texture_is_flagged_in_its_bands():
    result = anisotropy.compare(*_halves(1.05, q_from=10.0), max_asymmetry=0.02)
    assert result["warning"] is not None and "4.9%" in result["warning"]
    assert {b["q_min"] for b in result["flagged_bands"]} == set(
        np.arange(10.0, 20.0, 2.0)
    )
    assert result["max_relative_difference"] == pytest.approx(-0.04878, abs=1e-4)


def test_a_noisy_difference_is_not_flagged():
    """A weak scan: the halves differ by 5% but that is within its noise"""
    result = anisotropy.compare(*_halves(1.05, sigma=5.0), max_asymmetry=0.02)
    assert result["warning"] is None
    assert result["bands"][0]["relative_difference_sigma"] > 0.05 / 5


def test_halves_without_common_bins():
    q, low, high, s, _ = _halves()
    result = anisotropy.compare(q, low, high * np.nan, s, s, 0.02)
    assert "share no Q bins" in result["warning"]


def _group(intensity, wedge):
    return {
        "axis": Q,
        "intensity": intensity,
        "sigma": np.full(Q.size, 1e-3),
        "wedge": wedge,
    }


def test_check_anisotropy():
    _, low, high, _, _ = _halves(1.05, q_from=10.0)
    halves = {
        "low": _group(low, (67.5, 90.0)),
        "high": _group(high, (90.0, 112.5)),
    }
    result = check_anisotropy(halves, (67.5, 112.5), 0.02)
    assert result["status"] == "warning"
    assert result["wedges_chi_deg"] == {"low": (67.5, 90.0), "high": (90.0, 112.5)}
    assert check_anisotropy(halves, (67.5, 112.5), 0.0) == {"status": "disabled"}
    assert check_anisotropy({}, None, 0.02)["status"] == "not_applicable"
    off = check_anisotropy({}, (-22.5, 22.5), 0.02)
    assert off["status"] == "not_applicable" and "mirror" in off["reason"]
    with pytest.raises(ValueError, match="not integrated"):
        check_anisotropy({}, (67.5, 112.5), 0.02)

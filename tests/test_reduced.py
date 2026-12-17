"""The reduced pattern contract that PDF backends read (reduced.py)."""

import pytest

from eiger_correction import reduced
from eiger_correction.extract_eiger_corrections import (
    DEFAULT_POLARIZATION,
    resolve_polarization,
)


@pytest.mark.parametrize(
    "chi, expected",
    [
        (None, (90.0, "both")),
        ((67.5, 112.5), (22.5, "up")),
        ((-112.5, -67.5), (22.5, "down")),
        ((80.0, 100.0), (10.0, "up")),
    ],
)
def test_wedge(chi, expected):
    assert reduced.wedge(chi) == expected


def test_a_wedge_off_the_vertical_plane_is_refused():
    with pytest.raises(reduced.ReducedPatternError, match="vertical plane"):
        reduced.wedge((-22.5, 22.5))


def test_polarization_argument():
    assert resolve_polarization(0.9, 40.0) == (0.9, "argument", None)


def test_polarization_default_at_its_energy():
    assert resolve_polarization(None, 76.69) == (DEFAULT_POLARIZATION, "default", None)


def test_polarization_default_at_another_energy_warns():
    factor, source, warning = resolve_polarization(None, 40.0)
    assert (factor, source) == (DEFAULT_POLARIZATION, "default")
    assert warning is not None and "40.00 keV" in warning

"""Everything physical uses the photons' energy, from the geometry's
wavelength, not the detector's own energy setting."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import xraylib

import eiger_correction.eiger_workflow as workflow

WAVELENGTH_M = 0.16166931599061188e-10  # 76.69 keV


def scan(detector_energy_kev):
    return workflow.Scan(
        Path("scan.nxs"),
        Path("raw.h5"),
        "data",
        np.zeros(2),
        np.ones(2),
        np.zeros((2, 3), bool),
        detector_energy_kev,
        0.00075,
        "CdTe",
        1,
        WAVELENGTH_M,
        (2, 3),
    )


class BeamEnergyTests(unittest.TestCase):
    def test_beam_energy_comes_from_the_wavelength(self):
        self.assertAlmostEqual(workflow.beam_energy_kev(scan(80.0)), 76.69, places=6)

    def test_sensor_absorption_uses_the_beam_energy(self):
        geometry = type("Geometry", (), {"wavelength": WAVELENGTH_M})()
        with patch.object(workflow, "_geometry_from_config", return_value=geometry):
            model = workflow.PhysicalModel(
                {"detector_config": {"orientation": 1}}, scan(80.0), density=5.85
            )
        self.assertAlmostEqual(model.energy, 76.69, places=6)
        self.assertAlmostEqual(
            model.mu, xraylib.CS_Total_CP("CdTe", 76.69) * 5.85, places=6
        )


if __name__ == "__main__":
    unittest.main()

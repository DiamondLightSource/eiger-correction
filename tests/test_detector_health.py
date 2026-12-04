import tempfile
import unittest
from pathlib import Path

import numpy as np

from eiger_correction import detector_health as health


def write(directory: Path, text: str) -> Path:
    path = directory / "health.toml"
    path.write_text(text, encoding="utf-8")
    return path


BAND = """
schema = 1
[[band]]
name = "test"
energy_kev = [70.0, 80.0]
max_pixel_gain_sigma = 0.03
max_large_gain_pixels = 100
"""


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_packaged_table_loads_with_a_76_kev_band(self):
        bands, source = health.load_bands()
        self.assertEqual(source, "packaged:detector_health.toml")
        thresholds = health.resolve_thresholds(76.69)
        self.assertEqual(thresholds["band"], "76 keV")
        self.assertIsNotNone(thresholds["max_pixel_gain_sigma"])
        self.assertIsNotNone(thresholds["max_large_gain_pixels"])
        self.assertTrue(bands)

    def test_packaged_levels_separate_healthy_and_trapped_76_kev_scans(self):
        thresholds = health.resolve_thresholds(76.69)
        healthy = {"pixel_gain_sigma": 0.021, "large_gain_pixels": 111}
        trapped = {"pixel_gain_sigma": 0.048, "large_gain_pixels": 2241}
        self.assertEqual(health.assess(healthy, thresholds), [])
        self.assertEqual(len(health.assess(trapped, thresholds)), 2)

    def test_energy_outside_every_band_has_no_levels(self):
        thresholds = health.resolve_thresholds(40.05)
        self.assertIsNone(thresholds["band"])
        self.assertIsNone(thresholds["max_pixel_gain_sigma"])
        self.assertIsNone(thresholds["max_large_gain_pixels"])
        metrics = {"pixel_gain_sigma": 1.0, "large_gain_pixels": 10**6}
        self.assertEqual(health.assess(metrics, thresholds), [])
        self.assertEqual(
            health.status(metrics, thresholds), "no warning levels configured"
        )

    def test_band_upper_edge_is_exclusive(self):
        path = write(self.root, BAND)
        self.assertEqual(health.resolve_thresholds(70.0, config=path)["band"], "test")
        self.assertIsNone(health.resolve_thresholds(80.0, config=path)["band"])

    def test_command_line_overrides_one_level_and_keeps_the_other(self):
        path = write(self.root, BAND)
        thresholds = health.resolve_thresholds(75.0, 0.05, None, path)
        self.assertEqual(thresholds["max_pixel_gain_sigma"], 0.05)
        self.assertEqual(thresholds["max_pixel_gain_sigma_source"], "command line")
        self.assertEqual(thresholds["max_large_gain_pixels"], 100)
        self.assertEqual(thresholds["max_large_gain_pixels_source"], str(path))

    def test_command_line_levels_apply_without_a_matching_band(self):
        thresholds = health.resolve_thresholds(40.0, None, 500)
        self.assertIsNone(thresholds["band"])
        self.assertEqual(thresholds["max_large_gain_pixels"], 500)

    def test_omitted_band_level_disables_that_check(self):
        path = write(
            self.root,
            'schema = 1\n[[band]]\nname = "a"\nenergy_kev = [1.0, 2.0]\n'
            "max_large_gain_pixels = 5\n",
        )
        thresholds = health.resolve_thresholds(1.5, config=path)
        self.assertIsNone(thresholds["max_pixel_gain_sigma"])
        metrics = {"pixel_gain_sigma": 9.0, "large_gain_pixels": 5}
        self.assertEqual(health.status(metrics, thresholds), "ok")

    def test_invalid_tables_are_rejected(self):
        band = '[[band]]\nname = "a"\nenergy_kev = [1.0, 2.0]\n'
        cases = {
            "not toml": "schema = ",
            "wrong schema": "schema = 2\n",
            "unknown top key": "schema = 1\nextra = 1\n",
            "unknown band key": f"schema = 1\n{band}typo = 1\n",
            "missing name": "schema = 1\n[[band]]\nenergy_kev = [1.0, 2.0]\n",
            "decreasing": 'schema = 1\n[[band]]\nname = "a"\nenergy_kev = [2, 1]\n',
            "one energy": 'schema = 1\n[[band]]\nname = "a"\nenergy_kev = [2]\n',
            "negative sigma": f"schema = 1\n{band}max_pixel_gain_sigma = -0.1\n",
            "bool sigma": f"schema = 1\n{band}max_pixel_gain_sigma = true\n",
            "float count": f"schema = 1\n{band}max_large_gain_pixels = 1.5\n",
            "overlap": f"schema = 1\n{band}"
            '[[band]]\nname = "b"\nenergy_kev = [1.5, 3.0]\n',
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                health.load_bands(write(self.root, text))


class MetricTests(unittest.TestCase):
    def fit(self, log_gain, observations=10, bad=None):
        log_gain = np.asarray(log_gain, dtype=float)
        return {
            "pixel_divisor": np.exp(log_gain),
            "observations": np.full(log_gain.shape, observations),
            "bad_pixel_mask": np.zeros(log_gain.shape, bool) if bad is None else bad,
        }

    def test_measure_counts_usable_non_bad_pixels(self):
        log_gain = np.array([0.0, 0.2, -0.3, 0.1, 0.4])
        bad = np.array([False, False, False, False, True])
        metrics = health.measure(self.fit(log_gain, bad=bad), minimum_observations=8)
        self.assertEqual(metrics["usable_pixels"], 4)
        self.assertEqual(metrics["large_gain_pixels"], 2)
        self.assertAlmostEqual(metrics["pixel_gain_sigma"], np.std(log_gain[:4]))

    def test_measure_excludes_sparsely_observed_pixels(self):
        metrics = health.measure(self.fit([0.5, 0.5], observations=3), 8)
        self.assertEqual(metrics["usable_pixels"], 0)
        self.assertEqual(metrics["large_gain_pixels"], 0)
        self.assertTrue(np.isnan(metrics["pixel_gain_sigma"]))

    def test_assess_reports_each_exceeded_level(self):
        thresholds = {
            "energy_kev": 76.0,
            "band": "76 keV",
            "max_pixel_gain_sigma": 0.03,
            "max_large_gain_pixels": 100,
        }
        ok = {"pixel_gain_sigma": 0.03, "large_gain_pixels": 100}
        self.assertEqual(health.assess(ok, thresholds), [])
        self.assertEqual(health.status(ok, thresholds), "ok")
        sigma = health.assess({**ok, "pixel_gain_sigma": 0.031}, thresholds)
        self.assertEqual(len(sigma), 1)
        self.assertIn("spread", sigma[0])
        self.assertIn("HV bias reset", sigma[0])
        count = health.assess({**ok, "large_gain_pixels": 101}, thresholds)
        self.assertEqual(len(count), 1)
        self.assertIn("101 pixels", count[0])
        nan = {**ok, "pixel_gain_sigma": float("nan")}
        self.assertEqual(health.status(nan, thresholds), "warning")


if __name__ == "__main__":
    unittest.main()

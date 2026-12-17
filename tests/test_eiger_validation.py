"""Lightweight validation regressions using synthetic data, not beamline files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np

import eiger_correction.eiger_workflow as workflow


def stub(**attributes: Any) -> Any:
    """Stand-in for Scan or PhysicalModel."""
    return SimpleNamespace(**attributes)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.npt = 32
        self.shape = (8, self.npt)
        self.scan = stub(
            detector_path="unused.h5",
            detector_dataset="data",
            shape=self.shape,
            angles=np.array([10.0, 20.0]),
            i0=np.array([1.0, 2.0]),
        )
        self.base_mask = np.zeros(self.shape, dtype=bool)
        self.fit = {
            "combined_divisor": np.full(self.shape, 1.01),
            "bad_pixel_mask": np.zeros(self.shape, dtype=bool),
            "profile_log": np.zeros(self.npt),
            "supported_q_bins": np.ones(self.npt, dtype=bool),
        }
        bins = np.tile(np.arange(self.npt), self.shape[0])
        frame = {
            "pixels": np.arange(bins.size),
            "bins": bins,
            "counts": np.full(bins.size, 1000.0),
            "log_norm": np.full(bins.size, np.log(1000.5) - np.log(1.01) - 0.02),
        }
        self.cache = {index: frame.copy() for index in range(2)}

    def validate(self, **kwargs):
        return workflow.validate_response(
            self.scan,
            stub(),  # model is unused: integrate_frame is patched
            self.cache,
            self.fit,
            [0, 1],
            self.base_mask,
            (200.0, 400.0),
            self.npt,
            **kwargs,
        )

    def integration(self, *args, frame_gain, **kwargs):
        return stub(
            intensity=np.full(self.npt, np.exp(0.02) / frame_gain),
            count=np.full(self.npt, 100),
        )

    def test_disabled_skips_inference_and_lower_q_support(self):
        # Only 13 lower-Q pixels, and no inference inputs at all.
        self.cache = {index: {"bins": np.arange(self.npt)} for index in range(2)}
        intensity = np.ones(self.npt)
        intensity[:15] = 9.0  # Must not contaminate the higher-Q score.
        result = stub(intensity=intensity, count=np.full(self.npt, 100))
        with (
            patch.object(workflow.h5py, "File") as source,
            patch.object(workflow, "integrate_frame", return_value=result) as integrate,
            patch.object(
                workflow.np, "exp", side_effect=AssertionError("gain inference")
            ) as exp,
        ):
            source.return_value.__enter__.return_value = {
                "data": np.ones((2, *self.shape))
            }
            validation = self.validate(validate_frame_gains=False, saturation=1234.0)
            exp.assert_not_called()
        self.assertEqual(
            list(validation["results"]), ["physical_only", "detector_only"]
        )
        self.assertEqual(
            [row["label"] for row in validation["summary"]],
            ["physical_only", "detector_only"],
        )
        self.assertEqual(integrate.call_count, 4)
        for call in integrate.call_args_list:
            self.assertEqual(call.kwargs, {"frame_gain": 1.0, "saturation": 1234.0})
        for index, row in enumerate(validation["frame_rows"]):
            self.assertEqual(row["index"], index)
            self.assertEqual(row["angle_deg"], self.scan.angles[index])
            self.assertEqual(row["inferred_gain"], 1.0)
            self.assertEqual(row["cutoff_q_nm"], 278.125)
        for summary in validation["summary"]:
            self.assertEqual(summary["higher_q_rms_percent"], 0.0)

    def test_default_and_explicit_enabled_preserve_gain_validation(self):
        for kwargs in ({}, {"validate_frame_gains": True}):
            with (
                self.subTest(kwargs=kwargs),
                patch.object(workflow.h5py, "File") as source,
                patch.object(
                    workflow, "integrate_frame", side_effect=self.integration
                ) as integrate,
            ):
                source.return_value.__enter__.return_value = {
                    "data": np.ones((2, *self.shape))
                }
                validation = self.validate(**kwargs)
                self.assertEqual(
                    list(validation["results"]),
                    ["physical_only", "detector_only", "lower_q_frame_gain"],
                )
                self.assertEqual(integrate.call_count, 6)
                np.testing.assert_allclose(
                    [call.kwargs["frame_gain"] for call in integrate.call_args_list],
                    [1.0, 1.0, np.exp(0.02)] * 2,
                )
                np.testing.assert_array_equal(
                    integrate.call_args_list[0].args[5], np.ones(self.shape)
                )
                self.assertIs(
                    integrate.call_args_list[1].args[5], self.fit["combined_divisor"]
                )
                for row in validation["frame_rows"]:
                    self.assertAlmostEqual(row["inferred_gain"], np.exp(0.02))
                np.testing.assert_allclose(
                    [row["higher_q_rms_percent"] for row in validation["summary"]],
                    [2.0, 2.0, 0.0],
                    atol=1e-12,
                )

    def test_default_still_requires_lower_q_support(self):
        for frame in self.cache.values():
            for key, value in frame.items():
                frame[key] = value[: self.npt]
        with (
            patch.object(workflow.h5py, "File"),
            patch.object(workflow, "integrate_frame") as integrate,
        ):
            with self.assertRaisesRegex(ValueError, "Too few lower-q pixels"):
                self.validate()
            integrate.assert_not_called()

    def test_disabled_still_requires_higher_q_support(self):
        self.fit["supported_q_bins"][:] = False
        with (
            patch.object(workflow.h5py, "File") as source,
            patch.object(workflow, "integrate_frame", side_effect=self.integration),
        ):
            source.return_value.__enter__.return_value = {
                "data": np.ones((2, *self.shape))
            }
            with self.assertRaisesRegex(ValueError, "No supported higher-q bins"):
                self.validate(validate_frame_gains=False)


class FitResponseTests(unittest.TestCase):
    def test_disabled_fit_returns_unity_gains_for_eight_sensors(self):
        sensor_ids = np.broadcast_to(np.arange(8)[:, None], (8, 16)).copy()
        bins = np.tile(np.arange(16), 8)
        pixels = np.arange(sensor_ids.size)
        profile = np.linspace(0.0, 0.1, 16)
        sensor_log = np.linspace(-0.02, 0.02, 8)
        cache = {
            index: {
                "pixels": pixels,
                "bins": bins,
                "counts": np.exp(
                    7.0 + profile[bins] + sensor_log[sensor_ids.ravel()] + frame_log
                )
                - 0.5,
                "log_norm": np.zeros(pixels.size),
            }
            for index, frame_log in enumerate(np.linspace(-0.01, 0.01, 8))
        }
        with patch("builtins.print"):
            fit = workflow.fit_response(
                cache,
                np.arange(8),
                sensor_ids,
                frame_count=10,
                npt=16,
                iterations=3,
                fit_frame_gains=False,
            )
        np.testing.assert_array_equal(fit["frame_gains"], np.ones(10))
        np.testing.assert_array_equal(fit["observations"], np.full(sensor_ids.shape, 8))
        self.assertFalse(fit["fit_frame_gains"])
        self.assertEqual(len(fit["history"]), 3)
        self.assertTrue(np.all(np.isfinite(fit["combined_divisor"])))
        self.assertTrue(np.all(fit["combined_divisor"] > 0))

    def strong_pixel_cache(self, sensor_ids, pixel_log):
        # Shift bins per frame so pixel gains are separable from the profile.
        base_bins = np.tile(np.arange(16), 8)
        pixels = np.arange(sensor_ids.size)
        return {
            index: {
                "pixels": pixels,
                "bins": (base_bins + index) % 16,
                "counts": np.exp(7.0 + pixel_log) - 0.5,
                "log_norm": np.zeros(pixels.size),
            }
            for index in range(10)
        }

    def test_pixel_gain_clip_bounds_fit_and_flags_truncated_pixels(self):
        sensor_ids = np.broadcast_to(np.arange(8)[:, None], (8, 16)).copy()
        pixel_log = np.zeros(sensor_ids.size)
        pixel_log[5] = 0.3  # a real 35% high-response pixel
        cache = self.strong_pixel_cache(sensor_ids, pixel_log)
        fits = {}
        for clip in (0.15, 0.5):
            with patch("builtins.print"):
                fits[clip] = workflow.fit_response(
                    cache,
                    np.arange(10),
                    sensor_ids,
                    frame_count=10,
                    npt=16,
                    iterations=10,
                    pixel_gain_clip=clip,
                )
        wide = fits[0.5]
        self.assertFalse(wide["bad_pixel_mask"].any())
        combined = np.log(wide["combined_divisor"]).ravel()
        self.assertAlmostEqual(combined[5] - np.median(combined[:16]), 0.3, delta=0.02)
        self.assertTrue(fits[0.15]["bad_pixel_mask"].ravel()[5])

    def test_pixel_gain_clip_must_be_positive_and_finite(self):
        sensor_ids = np.broadcast_to(np.arange(8)[:, None], (8, 16)).copy()
        cache = self.strong_pixel_cache(sensor_ids, np.zeros(sensor_ids.size))
        for clip in (0.0, -0.1, np.inf, np.nan):
            with self.subTest(clip=clip), self.assertRaises(ValueError):
                workflow.fit_response(
                    cache, np.arange(10), sensor_ids, 10, npt=16, pixel_gain_clip=clip
                )


def consistent_cache(sensor_ids, frame_logs, profile=None):
    """Frames that all follow one profile, scaled by ``frame_logs``."""
    npt = sensor_ids.shape[1]
    bins = np.tile(np.arange(npt), sensor_ids.shape[0])
    pixels = np.arange(sensor_ids.size)
    profile = np.linspace(0.0, 0.1, npt) if profile is None else profile
    return {
        index: {
            "pixels": pixels,
            "bins": bins,
            "counts": np.exp(7.0 + profile[bins] + frame_log) - 0.5,
            "log_norm": np.zeros(pixels.size),
        }
        for index, frame_log in enumerate(frame_logs)
    }


class DetectorFitGuardTests(unittest.TestCase):
    def setUp(self):
        self.sensor_ids = np.broadcast_to(np.arange(8)[:, None], (8, 16)).copy()

    def fit(self, cache, **options):
        with patch("builtins.print"):
            return workflow.fit_response(
                cache,
                np.arange(len(cache)),
                self.sensor_ids,
                frame_count=len(cache),
                npt=16,
                iterations=4,
                **options,
            )

    def test_consistent_positions_pass(self):
        fit = self.fit(consistent_cache(self.sensor_ids, np.zeros(8)))
        self.assertFalse(fit["bad_pixel_mask"].any())

    def test_disagreeing_positions_fail_with_clear_error(self):
        # A quarter of the positions are 40% low: far beyond the +/-5% frame
        # gain, so every pixel is rejected in those frames.
        logs = np.log([1.0] * 9 + [0.6] * 3)
        cache = consistent_cache(self.sensor_ids, logs)
        with self.assertRaisesRegex(
            workflow.DetectorFitError, "do not share one diffraction pattern"
        ) as caught:
            self.fit(cache)
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn("--max-bad-pixel-fraction", str(caught.exception))
        fit = self.fit(cache, max_bad_pixel_fraction=1.0)
        self.assertGreater(fit["bad_pixel_mask"].mean(), 0.05)

    def test_invalid_fraction_rejected(self):
        cache = consistent_cache(self.sensor_ids, np.zeros(8))
        for value in (0, -0.1, 1.1, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.fit(cache, max_bad_pixel_fraction=value)


class RepeatFrameStabilityTests(unittest.TestCase):
    def scan(self, root, frames, i0, native_mask=None):
        shape = frames.shape[1:]
        with h5py.File(root / "raw.h5", "w") as file:
            file["data"] = frames
        return workflow.Scan(
            root / "scan.nxs",
            root / "raw.h5",
            "data",
            np.zeros(len(frames)),
            np.asarray(i0, dtype=float),
            np.zeros(shape, bool) if native_mask is None else native_mask,
            76.0,
            0.00075,
            "CdTe",
            1,
            1e-10,
            shape,
        )

    def test_spread_of_normalised_totals_per_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            level = np.array([100, 100, 200, 220, 50, 300, 330], dtype=float)
            frames = level[:, None, None] * np.ones((7, 2, 3))
            # Doubled I0 cancels doubled counts; saturated, negative and
            # natively masked pixels are excluded.
            i0 = [1, 1, 2, 2, 1, 1, 1]
            frames[5, 0, 0] = 1e9
            frames[6, 0, 1] = -1
            mask = np.zeros((2, 3), bool)
            mask[1, 2] = True
            frames[:, 1, 2] = np.arange(7) * 1000
            scan = self.scan(root, frames, i0, mask)
            groups = [np.array([0, 1]), np.array([2, 3]), [4], [5, 6]]
            result = workflow.repeat_frame_stability(scan, groups, saturation=1e7)
        np.testing.assert_allclose(result["spreads"], [0.0, 50 / 525, 0.0, 120 / 1260])
        self.assertAlmostEqual(result["max_spread"], 50 / 525)

    def test_follows_subset_source_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            level = np.array([1, 2, 100, 103], dtype=float)
            scan = self.scan(root, level[:, None, None] * np.ones((4, 2, 2)), [1] * 4)
            subset = workflow.subset_scan(scan, [2, 3])
            result = workflow.repeat_frame_stability(subset, [np.array([0, 1])])
        np.testing.assert_allclose(result["spreads"], [3 / 101.5])

    def test_invalid_saturation_rejected(self):
        scan = stub(i0=np.ones(1))
        for value in (0, -1, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                workflow.repeat_frame_stability(scan, [[0]], saturation=value)


if __name__ == "__main__":
    unittest.main()


def weak_scan_cache(level, seed=0, npt=32, positions=16, per_sensor=48):
    """A synthetic sweep at ``level`` counts per pixel per position: true
    pixel and sensor gains, and a per-pixel normalisation (solid angle,
    polarisation, efficiency) spread of +/-0.3 in log"""
    rng = np.random.default_rng(seed)
    sensor_ids = np.repeat(np.arange(8), per_sensor).reshape(8, per_sensor)
    n = sensor_ids.size
    true = rng.normal(0, 0.05, n)
    log_norm = rng.uniform(-0.3, 0.3, n)
    profile = np.log(level) + 0.3 * np.sin(np.linspace(0, 6, npt))
    base_bins = np.arange(n) * npt // n
    cache = {}
    for k in range(positions):
        bins = (base_bins + 3 * k) % npt
        cache[k] = {
            "pixels": np.arange(n, dtype=np.int32),
            "bins": bins.astype(np.uint16),
            "counts": rng.poisson(np.exp(profile[bins] + true + log_norm)).astype(
                np.float32
            ),
            "log_norm": log_norm.astype(np.float32),
        }
    return cache, sensor_ids, true, log_norm


class WeakScanFitTests(unittest.TestCase):
    """Weak scans (empty capillary, empty instrument) are self-corrected too
    (decision 11): the fit must complete and pull gains towards 1, without
    inventing a pattern from the per-pixel normalisation."""

    def fit(self, level):
        cache, sensor_ids, true, log_norm = weak_scan_cache(level)
        with patch("builtins.print"):
            fit = workflow.fit_response(
                cache, np.arange(len(cache)), sensor_ids, len(cache), npt=32
            )
        fitted = np.log(fit["pixel_divisor"]).ravel()
        fitted -= fitted.mean()
        return fit, fitted, true - true.mean(), log_norm

    @staticmethod
    def regress(fitted, true, log_norm):
        """(recovery, invented): fitted = a + recovery*true + invented*log_norm.
        Regressing on both keeps a chance correlation between the random true
        gains and the normalisation out of the invented-structure term."""
        design = np.column_stack((np.ones(true.size), true, log_norm))
        (_, recovery, invented), *_ = np.linalg.lstsq(design, fitted, rcond=None)
        return recovery, invented

    def test_strong_scan_recovers_pixel_gains(self):
        fit, fitted, true, log_norm = self.fit(1000.0)
        self.assertFalse(fit["bad_pixel_mask"].any())
        recovery, invented = self.regress(fitted, true, log_norm)
        self.assertGreater(recovery, 0.95)
        self.assertLess(abs(invented), 0.01)

    def test_weak_scan_completes_and_shrinks_towards_unity(self):
        for level in (1.0, 0.1, 0.01):
            with self.subTest(level=level):
                fit, fitted, true, log_norm = self.fit(level)
                self.assertFalse(fit["bad_pixel_mask"].any())
                recovery, invented = self.regress(fitted, true, log_norm)
                self.assertLess(recovery, 0.3)
                # no pattern from the normalisation: averaging log(N + 0.5)
                # invented one with a coefficient of about -0.07 here
                self.assertLess(abs(invented), 0.01)

    def test_almost_empty_scan_leaves_gains_near_unity(self):
        _, fitted, _, _ = self.fit(0.01)
        self.assertLess(np.std(fitted), 0.01)


class CountZTests(unittest.TestCase):
    def test_empty_and_single_counts_are_not_outliers_at_low_rates(self):
        for predicted in (1e-4, 1e-2, 0.1):
            with self.subTest(predicted=predicted):
                z = workflow.count_z(np.array([0.0, 1.0, 2.0]), predicted, 0.003)
                self.assertTrue(np.all(np.abs(z) < 5))

    def test_near_unit_variance_from_a_few_counts(self):
        rng = np.random.default_rng(0)
        for mean in (5.0, 100.0, 1e4):
            with self.subTest(mean=mean):
                counts = rng.poisson(mean, 200_000)
                z = workflow.count_z(counts, np.full(counts.size, mean), 0.0)
                self.assertAlmostEqual(float(np.std(z)), 1.0, delta=0.05)

    def test_matches_the_log_residual_at_high_counts(self):
        predicted, floor = 1e4, 0.003
        counts = predicted * 1.01
        log_z = np.log(counts / predicted) / np.sqrt(1 / predicted + floor**2)
        z = workflow.count_z(counts, predicted, floor)
        self.assertAlmostEqual(float(z), float(log_z), delta=0.02 * float(log_z))

"""No-beam detection on small synthetic detector files (no beamline data)."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import numpy as np

import eiger_correction.eiger_workflow as workflow

SHAPE = (4, 6)


class CheckBeamTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="eiger_beam_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def scan(self, frames, mask=None):
        frames = np.asarray(frames, dtype=np.uint32)
        path = self.root / f"raw_{len(list(self.root.iterdir()))}.h5"
        with h5py.File(path, "w") as source:
            source["data"] = frames
        return workflow.Scan(
            self.root / "scan.nxs",
            path,
            "data",
            np.arange(len(frames), dtype=float),
            np.full(len(frames), 0.002),
            np.zeros(SHAPE, dtype=bool) if mask is None else mask,
            76.0,
            0.00075,
            "CdTe",
            1,
            1e-10,
            SHAPE,
        )

    def test_dark_scan_raises_no_beam(self):
        frames = np.zeros((10, *SHAPE))
        frames[3, 0, 0] = 1  # a stray noise count does not make a beam
        with self.assertRaisesRegex(workflow.NoBeamError, "No beam") as caught:
            workflow.check_beam(self.scan(frames))
        self.assertIsInstance(caught.exception, ValueError)
        self.assertIn("I0 0.002", str(caught.exception))

    def test_illuminated_scan_passes_with_summary(self):
        frames = np.full((10, *SHAPE), 50)
        frames[0] = 0  # a single dark frame (e.g. beam dropout) is tolerated
        summary = workflow.check_beam(self.scan(frames))
        self.assertEqual(summary["sampled_frames"], 10)
        self.assertEqual(summary["median_counts_per_pixel"], 50.0)
        self.assertEqual(summary["min_counts_per_pixel"], 0.0)
        self.assertAlmostEqual(summary["dark_frame_fraction"], 0.1)

    def test_mostly_dark_scan_raises(self):
        frames = np.zeros((10, *SHAPE))
        frames[7:] = 200  # beam arrived only for the last three frames
        with self.assertRaises(workflow.NoBeamError):
            workflow.check_beam(self.scan(frames))

    def test_masked_and_saturated_pixels_are_ignored(self):
        frames = np.zeros((4, *SHAPE))
        frames[:, 0, 0] = 2**32 - 1  # EIGER fill value for a dead pixel
        frames[:, 1, 1] = 5000  # hot pixel, removed by the native mask
        mask = np.zeros(SHAPE, dtype=bool)
        mask[1, 1] = True
        with self.assertRaises(workflow.NoBeamError):
            workflow.check_beam(self.scan(frames, mask), saturation=1e7)
        summary = workflow.check_beam(self.scan(frames), saturation=1e7)
        self.assertGreater(summary["median_counts_per_pixel"], 100)

    def test_samples_are_evenly_spaced_and_respect_subsets(self):
        frames = np.zeros((40, *SHAPE))
        frames[10:] = 10
        scan = self.scan(frames)
        # Picks frames 0, 9, 19, 29, 39: two dark, three lit.
        summary = workflow.check_beam(scan, sample_frames=5)
        self.assertEqual(summary["sampled_frames"], 5)
        self.assertAlmostEqual(summary["dark_frame_fraction"], 0.4)
        subset = workflow.subset_scan(scan, np.arange(10, 40))
        self.assertEqual(workflow.check_beam(subset)["median_counts_per_pixel"], 10)
        with self.assertRaises(workflow.NoBeamError):
            workflow.check_beam(workflow.subset_scan(scan, np.arange(10)))

    def test_threshold_is_configurable(self):
        scan = self.scan(np.full((3, *SHAPE), 1))
        workflow.check_beam(scan, min_counts_per_pixel=1.0)
        with self.assertRaises(workflow.NoBeamError):
            workflow.check_beam(scan, min_counts_per_pixel=1.5)

    def test_invalid_parameters(self):
        scan = self.scan(np.ones((2, *SHAPE)))
        cases: list[dict[str, Any]] = [
            {"min_counts_per_pixel": 0},
            {"min_counts_per_pixel": np.nan},
            {"sample_frames": 0},
            {"saturation": np.inf},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError) as caught:
                workflow.check_beam(scan, **kwargs)
            self.assertNotIsInstance(caught.exception, workflow.NoBeamError)
        fully_masked = replace(scan, native_mask=np.ones(SHAPE, dtype=bool))
        with self.assertRaisesRegex(ValueError, "no valid pixels"):
            workflow.check_beam(fully_masked)

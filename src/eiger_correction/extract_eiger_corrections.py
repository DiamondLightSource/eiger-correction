"""Headless, two-stage EIGER scan extraction with durable diagnostics and reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
from numpy.typing import NDArray

from eiger_correction import __version__, anisotropy, detector_health, reduced
from eiger_correction.constants import CDTE_DENSITY_G_CM3
from eiger_correction.eiger_report import write_markdown_report

if TYPE_CHECKING:
    from eiger_correction.eiger_workflow import (
        BoolArray,
        Payload,
        PhysicalModel,
        Scan,
    )

# Photon energy (keV) times wavelength (Å), CODATA 2018.
HC_KEV_ANGSTROM = 12.398419843320026
# Relative spread of recorded incident energies above which to warn. EIGER
# energies are stored to 10 eV (<0.03% here); calibrated wavelengths have
# matched them to ~1e-5.
ENERGY_RTOL = 1e-3


def json_safe(value: Any) -> Any:
    """Strict JSON: nonfinite scientific metrics are null, never NaN/Infinity."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


class RunRecord:
    """Checkpoint the report at stage boundaries, including exceptions."""

    def __init__(self, directory: Path, arguments: argparse.Namespace) -> None:
        self.path = directory / "report.json"
        self.started = time.perf_counter()
        self.data: dict[str, Any] = {
            "schema": "eiger_extraction_report_v1",
            "status": "running",
            "started_utc": datetime.now(UTC).isoformat(),
            "arguments": vars(arguments),
            "stages": {},
            "warnings": [],
            "validation_scope": (
                "Held-out checks test stage 1 only. "
                "Stage-2 overlap residuals are in-sample."
            ),
            "limitations": [
                "Detector response outside the fit Q range is extrapolated.",
                "Poisson sigma excludes scale, calibration, I0 and model uncertainty "
                "and bin covariance.",
                "Source-position gains are source-scan-only, "
                "not transferable corrections.",
                "Successful integrity checks do not certify scientific accuracy.",
            ],
        }
        self.save()

    def save(self) -> None:
        self.data["elapsed_seconds"] = time.perf_counter() - self.started
        snapshot = json_safe(self.data)
        temporary = self.path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(snapshot, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(self.path)
        write_markdown_report(self.path.with_suffix(".md"), snapshot)

    @contextmanager
    def stage(self, name: str) -> Generator[None]:
        entry: dict[str, Any] = {"status": "running"}
        self.data["stages"][name] = entry
        self.data["current_stage"] = name
        self.save()
        started = time.perf_counter()
        try:
            yield
        except BaseException:
            entry["status"] = "failed"
            raise
        else:
            entry["status"] = "passed"
        finally:
            entry["seconds"] = time.perf_counter() - started
            self.save()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("scan", type=Path, help="Source NeXus scan (read-only)")
    result.add_argument(
        "--geometry",
        type=Path,
        help=(
            "Override goniometer calibration JSON; default: "
            "/entry/plan_metadata/geometry_calibration in the scan"
        ),
    )
    result.add_argument(
        "--output-dir",
        type=Path,
        help="New directory; existing directories are never overwritten",
    )
    for name in ("detector", "monitor", "metadata"):
        result.add_argument(
            f"--{name}", type=Path, help=f"Override companion {name} file"
        )
    result.add_argument(
        "--azimuth-range",
        type=float,
        nargs=2,
        default=(67.5, 112.5),
        metavar=("LOW", "HIGH"),
    )
    result.add_argument(
        "--all-azimuths",
        action="store_true",
        help="Disable the default single chi wedge",
    )
    result.add_argument(
        "--fit-q-range",
        type=float,
        nargs=2,
        default=(10.0, 40.0),
        metavar=("LOW", "HIGH"),
        help="Detector-fit Q bounds in reciprocal angstroms (A^-1)",
    )
    result.add_argument(
        "--q-step-size",
        type=float,
        default=0.025,
        help="Target Q bin width in A^-1 for fitting and final extraction",
    )
    result.add_argument("--iterations", type=int, default=10)
    result.add_argument(
        "--two-theta-step-size",
        type=float,
        default=0.025,
        help="Target 2theta bin width in degrees",
    )
    result.add_argument(
        "--q-max",
        type=float,
        default=None,
        help=(
            "Final-output maximum Q in A^-1; default: NeXus "
            "/entry/plan_metadata/experiment_definition/data/q_max, "
            "or the unmasked pyFAI maximum if absent/empty. "
            "Does not limit detector fitting or overlap refinement"
        ),
    )
    result.add_argument("--angle-tolerance", type=float, default=0.001)
    result.add_argument(
        "--min-beam-counts",
        type=float,
        default=1e-3,
        help=(
            "Fail if the median sampled frame has fewer mean counts per pixel "
            "than this (no beam); 0 disables the check"
        ),
    )
    result.add_argument(
        "--max-repeat-spread",
        type=float,
        default=0.03,
        help=(
            "Warn when repeat frames at one angle differ by more than this "
            "fraction in I0-normalised total counts (sample or beam changed "
            "in time); 0 disables the check"
        ),
    )
    result.add_argument(
        "--max-bad-pixel-fraction",
        type=float,
        default=0.05,
        help=(
            "Fail when the detector fit flags more than this fraction of "
            "observed pixels as bad (scan positions disagree); 1 disables"
        ),
    )
    result.add_argument(
        "--saturation",
        type=float,
        default=1e7,
        help="Raw-frame rejection threshold (not applied to valid sums)",
    )
    result.add_argument(
        "--pixel-gain-clip",
        type=float,
        default=0.5,
        help=(
            "Bound on each pixel's fitted log gain; pixels needing more are "
            "flagged bad. Must exceed the real pixel spread (wider at 40 keV)"
        ),
    )
    result.add_argument(
        "--max-pixel-gain-sigma",
        type=float,
        default=None,
        help=(
            "Detector-health warning level for the fitted pixel log-gain spread; "
            "default: energy band in --health-config"
        ),
    )
    result.add_argument(
        "--max-large-gain-pixels",
        type=int,
        default=None,
        help=(
            "Detector-health warning level for pixels needing |log gain| > "
            f"{detector_health.LARGE_GAIN_LOG}; default: energy band in "
            "--health-config"
        ),
    )
    result.add_argument(
        "--health-config",
        type=Path,
        default=None,
        help="Detector-health warning-level TOML (default: packaged table)",
    )
    result.add_argument(
        "--polarization",
        type=float,
        default=None,
        help=(
            "Degree of linear polarisation f (pyFAI's polarisation factor), an "
            f"instrument property; default {DEFAULT_POLARIZATION} (I15-1 at "
            f"{DEFAULT_POLARIZATION_ENERGY_KEV} keV). Give it explicitly at "
            "other energies"
        ),
    )
    result.add_argument(
        "--max-wedge-asymmetry",
        type=float,
        default=0.02,
        help=(
            "Warn when the two halves of the azimuth wedge differ by more than "
            "this fraction (and 5 sigma) in any 2 A^-1 Q band: texture or a "
            "spotty sample; 0 disables the check and its extra integrations"
        ),
    )
    result.add_argument(
        "--density",
        type=float,
        default=CDTE_DENSITY_G_CM3,
        help=f"CdTe density in g/cm^3 (default {CDTE_DENSITY_G_CM3})",
    )
    result.add_argument("--overlap-min-pixels", type=float, default=100.0)
    result.add_argument("--overlap-min-bins", type=int, default=20)
    result.add_argument("--overlap-floor", type=float, default=0.003)
    result.add_argument(
        "--overlap-prior-sigma",
        type=float,
        default=0.05,
        help=(
            "Prior on each position's log intensity scale: holds positions of "
            "weak scans near 1 instead of failing; negligible for strong scans. "
            "0 removes it (then every position must overlap the others)"
        ),
    )
    result.add_argument(
        "--validation",
        choices=("basic", "holdout", "full"),
        default="holdout",
        help=(
            "Always integrity checks; holdout adds one independent detector fold, "
            "full adds both folds and lower-Q gain checks"
        ),
    )
    result.add_argument(
        "--raw-audit",
        action="store_true",
        help="Reread and reintegrate the highest-position raw group independently",
    )
    result.add_argument(
        "--diagnostic-range",
        type=float,
        nargs=2,
        default=(30.0, 80.0),
        metavar=("LOW", "HIGH"),
    )
    result.add_argument("--jpeg-dpi", type=int, default=140)
    return result


def load_geometry(
    scan_path: str | Path, geometry_path: str | Path | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return the selected geometry dictionary and its source/checksum.

    An explicit file always wins: file errors never silently fall back to NeXus.
    Hash the selected JSON bytes, not a reserialization of the decoded object.
    The existing PhysicalModel handles goniometer loading and compatibility checks.
    """
    if geometry_path is not None:
        path = Path(geometry_path).resolve()
        payload = path.read_bytes()
        provenance = {"geometry": str(path), "geometry_source": "file"}
    else:
        path = Path(scan_path).resolve()
        dataset_path = "/entry/plan_metadata/geometry_calibration"
        message = (
            f"No usable embedded geometry JSON at {path}::{dataset_path}; "
            "supply --geometry JSON_FILE"
        )
        with h5py.File(path, "r") as source:
            node = source.get(dataset_path)
            if not isinstance(node, h5py.Dataset):
                raise ValueError(message)
            value = np.asarray(node[()])
            if value.size != 1:
                raise ValueError(message + " (expected one JSON blob)")
            blob = value.reshape(-1)[0]
            if isinstance(blob, str):
                payload = blob.encode("utf-8")
            elif isinstance(blob, bytes):
                payload = bytes(blob)
            else:
                raise ValueError(message + " (expected a string or byte blob)")
        provenance = {
            "geometry": f"{path}::{dataset_path}",
            "geometry_source": "nexus",
            "geometry_dataset": dataset_path,
        }
    try:
        config = json.loads(payload)
    except (ValueError, UnicodeError) as error:
        raise ValueError(
            f"Invalid geometry JSON from {provenance['geometry']}; "
            "supply a valid --geometry JSON_FILE"
        ) from error
    if not isinstance(config, dict):
        raise ValueError(
            f"Geometry JSON from {provenance['geometry']} must contain an object"
        )
    provenance["geometry_sha256"] = hashlib.sha256(payload).hexdigest()
    return config, provenance


def resolve_q_max(
    scan_path: str | Path, q_max: float | None = None
) -> tuple[float | None, str]:
    """Resolve output Q (A^-1): explicit CLI value, NeXus value, then geometry.

    Absent, null, zero-length and blank-string metadata are empty. Malformed
    nonempty metadata is an error rather than a silently ignored acquisition limit.
    An explicit override never reads this optional dataset.
    """
    source = "cli"
    if q_max is None:
        dataset_path = "/entry/plan_metadata/experiment_definition/data/q_max"
        with h5py.File(scan_path, "r") as nexus:
            node = nexus.get(dataset_path)
            if node is None:
                return None, "pyfai"
            if not isinstance(node, h5py.Dataset):
                raise ValueError(f"Expected a scalar Q dataset at {dataset_path}")
            if node.shape is None:
                return None, "pyfai"
            value = np.asarray(node[()])
            if value.size == 0:
                return None, "pyfai"
            if value.size != 1:
                raise ValueError(f"Expected one Q value at {dataset_path}")
            scalar = value.reshape(-1)[0]
            if isinstance(scalar, (str, bytes)) and not scalar.strip():
                return None, "pyfai"
            try:
                q_max = float(scalar)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid Q value at {dataset_path}") from error
        source = f"nexus:{dataset_path}"
    if not np.isfinite(q_max) or q_max <= 0:
        raise ValueError(f"q_max from {source} must be finite and positive (A^-1)")
    return float(q_max), source


def check_arguments(args: argparse.Namespace) -> None:
    for name in ("fit_q_range", "diagnostic_range"):
        low, high = getattr(args, name)
        if not np.all(np.isfinite([low, high])) or not low < high:
            raise ValueError(f"{name} requires finite increasing bounds")
    if args.fit_q_range[0] <= 0:
        raise ValueError("Positive fit Q bounds required")
    for name in ("iterations", "overlap_min_bins", "jpeg_dpi"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    for name in (
        "saturation",
        "pixel_gain_clip",
        "density",
        "overlap_min_pixels",
        "overlap_floor",
        "q_step_size",
        "two_theta_step_size",
    ):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("max_pixel_gain_sigma", "max_large_gain_pixels"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be None or finite and positive")
    if not np.isfinite(args.angle_tolerance) or args.angle_tolerance < 0:
        raise ValueError("angle_tolerance must be finite and nonnegative")
    if not np.isfinite(args.min_beam_counts) or args.min_beam_counts < 0:
        raise ValueError("min_beam_counts must be finite and nonnegative")
    if not np.isfinite(args.max_wedge_asymmetry) or args.max_wedge_asymmetry < 0:
        raise ValueError("max_wedge_asymmetry must be finite and nonnegative")
    if not np.isfinite(args.overlap_prior_sigma) or args.overlap_prior_sigma < 0:
        raise ValueError("overlap_prior_sigma must be finite and nonnegative")
    if not np.isfinite(args.max_repeat_spread) or args.max_repeat_spread < 0:
        raise ValueError("max_repeat_spread must be finite and nonnegative")
    if not 0 < args.max_bad_pixel_fraction <= 1:
        raise ValueError("max_bad_pixel_fraction must be in (0, 1]")
    if args.q_max is not None and (not np.isfinite(args.q_max) or args.q_max <= 0):
        raise ValueError("q_max must be None or finite and positive (A^-1)")
    if args.polarization is not None and (
        not np.isfinite(args.polarization) or not -1 <= args.polarization <= 1
    ):
        raise ValueError("polarization must be finite and in [-1, 1]")
    if not 16 <= radial_bins(tuple(args.fit_q_range), args.q_step_size) <= 65535:
        raise ValueError("Fit Q range and q_step_size must produce 16..65535 bins")


#: The polarisation factor used when none is given, and the energy it is for
DEFAULT_POLARIZATION = 0.95
DEFAULT_POLARIZATION_ENERGY_KEV = 76.69


def resolve_polarization(
    given: float | None, energy_kev: float
) -> tuple[float, str, str | None]:
    """The polarisation factor f, where it came from, and a warning if any.

    f is an instrument property, used once and identically by the reduction,
    the simulation and every PDF backend (vaxadium plan decision 10). In order:
    the argument, then the default for I15-1 at 76.69 keV. (Reading it from
    the scan's NeXus metadata waits on an agreed field.) The default at
    another energy is reported, since f depends on energy.
    """
    if given is not None:
        return float(given), "argument", None
    warning = None
    if abs(energy_kev - DEFAULT_POLARIZATION_ENERGY_KEV) > 0.5:
        warning = (
            f"polarization factor defaulted to {DEFAULT_POLARIZATION}, the value "
            f"for {DEFAULT_POLARIZATION_ENERGY_KEV} keV, but the beam is at "
            f"{energy_kev:.2f} keV; give --polarization for this energy"
        )
    return DEFAULT_POLARIZATION, "default", warning


def radial_bins(limits: tuple[float, float], step: float) -> int:
    """Cover exact endpoints with uniform bins no wider than the target step."""
    width = limits[1] - limits[0]
    if not np.isfinite(width) or width <= 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("Radial range and step must be finite and positive")
    count = width / step
    if not np.isfinite(count) or count > np.iinfo(np.int32).max:
        raise ValueError("Radial step requests too many bins")
    # Avoid an extra bin due solely to floating-point division at an integer.
    return max(1, int(np.ceil(np.nextafter(count, -np.inf))))


def output_theta_range(
    q_max: float | None, wavelength_m: float, full_range: tuple[float, float]
) -> tuple[float, float]:
    """Convert the output-only Q limit (A^-1) to 2theta degrees."""
    if q_max is None:
        return full_range
    sine = q_max * (wavelength_m * 1e10) / (4 * np.pi)
    if not np.isfinite(sine) or not 0 < sine <= 1:
        raise ValueError("q_max must be positive and no greater than 4*pi/wavelength")
    return 0.0, float(np.rad2deg(2 * np.arcsin(sine)))


def integrate_theta(
    scan: Scan,
    model: PhysicalModel,
    fit: Mapping[str, Any],
    base_mask: BoolArray,
    theta_range: tuple[float, float],
    npt: int,
    group_sizes: Sequence[int],
) -> Payload:
    """One grouped-data pass: integrate only 2theta and collect sampling counts."""
    import eiger_correction.eiger_workflow as workflow

    mask = base_mask | fit["bad_pixel_mask"] | scan.native_mask
    results = {}
    observations = np.zeros((len(scan.angles), npt), dtype=np.int64)
    edges = np.linspace(theta_range[0], theta_range[1], npt + 1)
    with h5py.File(scan.detector_path, "r") as source:
        frames = workflow.h5_dataset(source, scan.detector_dataset)
        for index, angle in enumerate(scan.angles):
            counts = np.asarray(frames[index], dtype=float)
            results[index] = workflow.integrate_frame(
                model,
                counts,
                angle,
                scan.i0[index],
                mask,
                fit["combined_divisor"],
                npt,
                theta_range,
                unit="2th_deg",
                saturation=np.inf,
            )
            integrator = model.geometry.get_ai(float(angle))
            bad = mask | workflow.azimuth_mask(model, angle, integrator)
            bad |= ~np.isfinite(counts) | (counts < 0)
            theta = np.rad2deg(integrator.center_array(scan.shape, unit="2th_rad"))
            valid = (
                ~bad & np.isfinite(theta) & (theta >= edges[0]) & (theta <= edges[-1])
            )
            observations[index] = np.histogram(theta[valid], bins=edges)[0]
            if observations[index].sum() != np.count_nonzero(valid):
                raise ValueError("Pixel-centre sampling count conservation failed")
    group = workflow.merge_results(results)
    group["per_frame"] = np.array(
        [
            [
                getattr(item, field)
                for field in (
                    "sum_signal",
                    "sum_normalization",
                    "sum_variance",
                    "count",
                )
            ]
            for item in results.values()
        ]
    )
    q = (
        4
        * np.pi
        * np.sin(np.deg2rad(group["axis"]) / 2)
        / (model.geometry.wavelength * 1e9)
    )
    group["within_fit_range"] = (q >= fit["q_range"][0]) & (q <= fit["q_range"][1])
    return {
        "groups": {"merged_2theta": group},
        "frame_gains": np.ones(len(scan.angles)),
        "mask": mask,
        "saturation": np.inf,
        "azimuth_range_deg": model.azimuth_range,
        "sampling": {
            "observations_by_position": observations,
            "group_sizes": np.asarray(group_sizes),
            "theta_edges": edges,
        },
    }


def check_conservation(
    unity: Mapping[str, Any],
    final: Mapping[str, Any],
    scale_fit: Mapping[str, Any],
) -> dict[str, Any]:
    group = final["groups"]["merged_2theta"]
    original = unity["groups"]["merged_2theta"]["per_frame"]
    scaled = group["per_frame"]
    np.testing.assert_array_equal(scaled[:, (0, 2, 3)], original[:, (0, 2, 3)])
    np.testing.assert_allclose(
        scaled[:, 1], original[:, 1] * final["frame_gains"][:, None]
    )
    np.testing.assert_allclose(scaled.sum(axis=0), group["accumulators"])
    np.testing.assert_allclose(np.mean(np.log(final["frame_gains"])), 0, atol=1e-12)
    if scale_fit["n_positions"] != len(final["frame_gains"]):
        raise ValueError("Every position must have a fitted scale")
    if scale_fit["n_components"] != 1 and (
        scale_fit.get("settings", {}).get("prior_sigma") is None
    ):
        raise ValueError("All positions must be connected in the overlap graph")
    totals = group["accumulators"]
    supported = totals[1] > 0
    if not supported.any():
        raise ValueError("No supported final output bins")
    if not np.all(np.isfinite(totals)) or np.any(totals[1:] < 0):
        raise ValueError("Invalid final accumulators")
    np.testing.assert_allclose(
        group["intensity"][supported], totals[0, supported] / totals[1, supported]
    )
    np.testing.assert_allclose(
        group["sigma"][supported], np.sqrt(totals[2, supported]) / totals[1, supported]
    )
    if not np.all(np.isfinite(group["intensity"][supported])) or not np.all(
        np.diff(group["axis"]) > 0
    ):
        raise ValueError(
            "Final supported intensity must be finite and axis strictly increasing"
        )
    return {
        "status": "passed",
        "supported_bins": int(supported.sum()),
        "unsupported_bins": int((~supported).sum()),
    }


def integrate_output(
    scan: Scan,
    model: PhysicalModel,
    fit: Mapping[str, Any],
    base_mask: BoolArray,
    theta_range: tuple[float, float],
    theta_step: float,
    q_step: float,
    gains: NDArray[np.floating[Any]],
    saturation: float = np.inf,
    subwedges: bool = False,
) -> Payload:
    """Integrate final grids with frozen corrections; never refit on cropped data.

    With ``subwedges``, also the two halves of the azimuth wedge on the Q grid,
    scaled by the same gains, in ``subwedges`` (for the anisotropy check)."""
    import eiger_correction.eiger_workflow as workflow

    q_max_nm = (
        4
        * np.pi
        * np.sin(np.deg2rad(theta_range[1]) / 2)
        / (model.geometry.wavelength * 1e9)
    )
    unity = workflow.process_scan(
        scan,
        {
            "fit_settings": {"q_range": fit["q_range"]},
            "base_mask": base_mask,
            "bad_pixel_mask": fit["bad_pixel_mask"],
            "combined_divisor": fit["combined_divisor"],
        },
        model,
        q_range=(0.0, float(q_max_nm)),
        q_npt=radial_bins((0.0, float(q_max_nm / 10)), q_step),
        theta_npt=radial_bins(theta_range, theta_step),
        theta_range=theta_range,
        saturation=saturation,
        subwedges=subwedges,
    )
    # Results are redundant once the merge and per-position accumulators exist.
    unity.pop("results", None)
    halves = unity.get("subwedges", {})
    output = workflow.apply_position_scales(unity, gains)
    output["subwedges"] = (
        workflow.apply_position_scales(
            {"groups": halves, "frame_gains": unity["frame_gains"]}, gains
        )["groups"]
        if halves
        else {}
    )
    for group in (output["groups"]["merged_q"], *output["subwedges"].values()):
        group["axis"] = group["axis"] / 10
        group["unit"] = "q_A^-1"
    return output


def check_anisotropy(
    halves: Mapping[str, Any],
    azimuth: tuple[float, float] | None,
    max_asymmetry: float,
) -> dict[str, Any]:
    """Compare the two halves of the azimuth wedge (anisotropy.py)."""
    if max_asymmetry <= 0:
        return {"status": "disabled"}
    import eiger_correction.eiger_workflow as workflow

    if azimuth is None:
        return {"status": "not_applicable", "reason": "all azimuths (--all-azimuths)"}
    if workflow.split_wedge(azimuth) is None:
        return {
            "status": "not_applicable",
            "reason": "the azimuth wedge is not centred on the vertical plane, so "
            "its halves are not mirror images",
        }
    if not halves:
        raise ValueError("the two halves of the azimuth wedge were not integrated")
    low, high = halves["low"], halves["high"]
    result = anisotropy.compare(
        low["axis"],
        low["intensity"],
        high["intensity"],
        low["sigma"],
        high["sigma"],
        max_asymmetry,
    )
    result["wedges_chi_deg"] = {"low": low["wedge"], "high": high["wedge"]}
    result["status"] = "warning" if result["warning"] else "passed"
    return result


def raw_audit(
    workflow: ModuleType,
    raw: Scan,
    scan: Scan,
    groups: Sequence[NDArray[np.integer[Any]]],
    model: PhysicalModel,
    fit: Mapping[str, Any],
    final: Mapping[str, Any],
    theta_range: tuple[float, float],
    npt: int,
    saturation: float,
) -> dict[str, Any]:
    index = int(np.argmax(scan.angles))
    counts = np.zeros(scan.shape)
    invalid = np.zeros(scan.shape, dtype=bool)
    source_frames = workflow.source_frame_indices(raw)
    with h5py.File(raw.detector_path, "r") as source:
        frames = workflow.h5_dataset(source, raw.detector_dataset)
        for member in groups[index]:
            frame = np.asarray(frames[int(source_frames[member])], dtype=float)
            bad = ~np.isfinite(frame) | (frame < 0) | (frame >= saturation)
            invalid |= bad
            counts += np.where(bad, 0, frame)
    counts[invalid] = np.nan
    result = workflow.integrate_frame(
        model,
        counts,
        scan.angles[index],
        scan.i0[index],
        final["mask"],
        fit["combined_divisor"],
        npt,
        theta_range,
        unit="2th_deg",
        frame_gain=final["frame_gains"][index],
        saturation=np.inf,
    )
    for field, attr in enumerate(
        ("sum_signal", "sum_normalization", "sum_variance", "count")
    ):
        np.testing.assert_allclose(
            getattr(result, attr),
            final["groups"]["merged_2theta"]["per_frame"][index, field],
            rtol=3e-6,
            atol=1e-20,
        )
    return {"status": "passed", "position": index, "raw_frames": len(groups[index])}


def save_xy(
    directory: Path,
    processed: Mapping[str, Any],
    stem: str = "pattern",
) -> dict[str, str]:
    """Write supported bins of both independently integrated radial grids.

    Plain two-column data with no header line; units and provenance are in
    the pattern HDF5 and reports.
    """
    outputs = {}
    for name, suffix in (("merged_2theta", "tth"), ("merged_q", "q")):
        group = processed["groups"][name]
        supported = (group["accumulators"][1] > 0) & np.isfinite(group["intensity"])
        if not supported.any():
            raise ValueError(f"No supported final output bins in {name}")
        xy = np.column_stack((group["axis"][supported], group["intensity"][supported]))
        filename = f"{stem}_{suffix}.xy"
        with (directory / filename).open("x", encoding="ascii") as stream:
            np.savetxt(stream, xy, fmt="%.10g")
        np.testing.assert_allclose(
            np.loadtxt(directory / filename, ndmin=2), xy, rtol=6e-10, atol=1e-12
        )
        outputs[f"xy_{suffix}"] = filename
    return outputs


# Multi-point scans: one complete diffraction pattern per value of a slow
# "data point" axis (currently the blower temperature), each made from a full
# 2theta sweep. Points are processed independently because the sample pattern,
# and therefore the stage-1 common profile, changes between points.
POINT_AXIS_PATH = "entry/fastcs_eiger/blower-temperature"
POINT_AXIS_NAME = "blower-temperature"
# Data-point status when its frames show no beam; the point is not processed.
SKIPPED_NO_BEAM = "skipped_no_beam"
COLLECTION_SPECIFICATION_PATH = "entry/plan_metadata/collection_specification"
# Allowed difference between recorded motor 2theta and the planned 2theta when
# assigning frames to data points from the collection specification.
SPECIFICATION_ANGLE_TOLERANCE = 0.05


def _points_from_specification(
    blob: object, angles: NDArray[np.floating[Any]]
) -> list[dict[str, Any]] | None:
    """Frame ranges from a per-temperature collection specification, if present.

    Returns None when the metadata does not have the per-point form. A
    specification of that form that disagrees with the recorded frames is an
    error rather than a silent fallback.
    """
    if isinstance(blob, np.ndarray):
        if blob.size != 1:
            return None
        blob = blob.reshape(-1)[0]
    if isinstance(blob, bytes):
        blob = blob.decode("utf-8", errors="replace")
    if not isinstance(blob, str):
        return None
    try:
        specification = json.loads(blob)
    except ValueError:
        return None
    if (
        not isinstance(specification, list)
        or not specification
        or not all(
            isinstance(item, dict)
            and isinstance(item.get("collection_specification"), list)
            for item in specification
        )
    ):
        return None
    points: list[dict[str, Any]] = []
    expected: list[float] = []
    start = 0
    for item in specification:
        steps = item["collection_specification"]
        try:
            frames = [int(step["frames"]) for step in steps]
            planned = [float(step["tth"]) for step in steps]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Malformed {COLLECTION_SPECIFICATION_PATH}: each step needs "
                "'tth' and 'frames'"
            ) from error
        if any(count < 1 for count in frames):
            raise ValueError(f"{COLLECTION_SPECIFICATION_PATH}: frames must be >= 1")
        setpoint = item.get("temperature_celsius")
        points.append(
            {
                "start": start,
                "stop": start + sum(frames),
                "setpoint": None if setpoint is None else float(setpoint),
                "unit": str(item.get("temperature_unit", "C")),
                "planned_positions": len(steps),
            }
        )
        expected.extend(np.repeat(planned, frames).tolist())
        start += sum(frames)
    if start != len(angles):
        raise ValueError(
            f"{COLLECTION_SPECIFICATION_PATH} plans {start} frames but the scan "
            f"recorded {len(angles)}"
        )
    deviation = np.abs(np.asarray(expected) - angles)
    if np.any(deviation > SPECIFICATION_ANGLE_TOLERANCE):
        frame = int(np.argmax(deviation))
        raise ValueError(
            f"Recorded 2theta {angles[frame]:.5g} at frame {frame} differs from the "
            f"planned {expected[frame]:.5g} in {COLLECTION_SPECIFICATION_PATH}"
        )
    return points


def _points_from_sweeps(
    angles: NDArray[np.floating[Any]], tolerance: float
) -> list[dict[str, Any]]:
    """Fallback: a new data point starts wherever 2theta returns to lower angle."""
    starts = [0, *(np.flatnonzero(np.diff(angles) < -tolerance) + 1).tolist()]
    stops = [*starts[1:], len(angles)]
    return [
        {"start": start, "stop": stop, "setpoint": None, "unit": "C"}
        for start, stop in zip(starts, stops, strict=True)
    ]


def point_label(index: int, setpoint: float | None) -> str:
    """Stable, filesystem-safe name such as ``point_01_50C``."""
    label = f"point_{index + 1:02d}"
    if setpoint is not None:
        label += f"_{setpoint:g}C".replace("-", "m").replace(".", "p")
    return label


def find_data_points(
    scan_path: str | Path,
    angles: NDArray[np.floating[Any]],
    angle_tolerance: float = 0.001,
) -> list[dict[str, Any]] | None:
    """Partition a multi-point scan into contiguous frame ranges.

    Returns None for ordinary single-point scans (no data-point axis). Frames
    are assigned from the plan's collection specification when available,
    otherwise from 2theta sweep restarts. Each point records the measured
    data-point axis readings for its frames.
    """
    angles = np.asarray(angles, dtype=float).reshape(-1)
    with h5py.File(scan_path, "r") as source:
        node = source.get(POINT_AXIS_PATH)
        if not isinstance(node, h5py.Dataset):
            return None
        readings = np.asarray(node[()], dtype=float).reshape(-1)
        specification = source.get(COLLECTION_SPECIFICATION_PATH)
        blob = specification[()] if isinstance(specification, h5py.Dataset) else None
    if readings.shape != angles.shape:
        raise ValueError(
            f"{POINT_AXIS_PATH} has {readings.size} readings for {angles.size} frames"
        )
    points = _points_from_specification(blob, angles)
    method = "collection_specification"
    if points is None:
        points = _points_from_sweeps(angles, angle_tolerance)
        method = "2theta_sweep_restart"
    for index, point in enumerate(points):
        values = readings[point["start"] : point["stop"]]
        finite = values[np.isfinite(values)]
        point.update(
            index=index,
            label=point_label(index, point["setpoint"]),
            axis=POINT_AXIS_NAME,
            partition=method,
            raw_frames=point["stop"] - point["start"],
            readings=values,
            measured_mean=float(finite.mean()) if finite.size else None,
            measured_std=float(finite.std()) if finite.size else None,
            measured_min=float(finite.min()) if finite.size else None,
            measured_max=float(finite.max()) if finite.size else None,
        )
    return points


def check_point_beams(
    args: argparse.Namespace, raw: Scan, points: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Run the no-beam check on each data point's own frames.

    Returns one ``{"summary", "no_beam"}`` result per point; ``no_beam`` is the
    NoBeamError message for a dark point (to be skipped) and None otherwise.
    Raises NoBeamError only when no point has beam.
    """
    import eiger_correction.eiger_workflow as workflow

    results: list[dict[str, Any]] = []
    for point in points:
        subset = workflow.subset_scan(raw, np.arange(point["start"], point["stop"]))
        try:
            summary = workflow.check_beam(
                subset, args.min_beam_counts, saturation=args.saturation
            )
        except workflow.NoBeamError as error:
            results.append({"summary": error.summary, "no_beam": str(error)})
        else:
            results.append({"summary": summary, "no_beam": None})
    if all(result["no_beam"] is not None for result in results):
        raise workflow.NoBeamError(
            f"No beam in any of the {len(points)} data points; "
            f"{points[0]['label']}: {results[0]['no_beam']}"
        )
    return results


class PointContext:
    """Where one data point's record entries, stages and products go.

    For an ordinary scan ``data`` is the top-level record, so the report keeps
    its original layout. For a multi-point scan each point gets its own record
    dictionary, stage-name prefix and product subdirectory.
    """

    def __init__(
        self,
        record: RunRecord,
        data: dict[str, Any],
        directory: Path,
        product_directory: Path,
        pattern_path: Path,
        xy_stem: str = "pattern",
        label: str | None = None,
    ) -> None:
        self.record = record
        self.data = data
        self.directory = directory
        self.product_directory = product_directory
        self.pattern_path = pattern_path
        self.xy_stem = xy_stem
        self.label = label

    def stage(self, name: str) -> Any:
        return self.record.stage(f"{self.label}/{name}" if self.label else name)

    def warn(self, message: str) -> None:
        if self.label is None:
            self.record.data["warnings"].append(message)
        else:
            self.data.setdefault("warnings", []).append(message)
            self.record.data["warnings"].append(f"{self.label}: {message}")

    def relative(self, path: Path) -> str:
        """Report-relative product path."""
        return path.relative_to(self.directory).as_posix()


def process_point(
    args: argparse.Namespace,
    raw: Scan,
    geometry: Mapping[str, Any],
    azimuth: tuple[float, float] | None,
    q_max: float | None,
    context: PointContext,
    output_range: tuple[float, float] | None = None,
) -> Payload:
    """Aggregate, fit, integrate, export and diagnose one complete 2theta sweep."""
    import eiger_correction.eiger_workflow as workflow
    from eiger_correction.eiger_diagnostics import save_diagnostics

    record, data = context.record, context.data
    fit_q_range = (float(args.fit_q_range[0] * 10), float(args.fit_q_range[1] * 10))
    fit_bins = radial_bins(tuple(args.fit_q_range), args.q_step_size)
    with tempfile.TemporaryDirectory(
        dir=context.directory, prefix=".grouped_"
    ) as temporary:
        with context.stage("aggregation"):
            scan, groups = workflow.aggregate_equal_angle_frames(
                raw,
                Path(temporary) / "frames.h5",
                saturation=args.saturation,
                angle_tolerance=args.angle_tolerance,
            )
            sizes = [len(members) for members in groups]
            np.testing.assert_array_equal(
                np.sort(np.concatenate(groups)), np.arange(len(raw.angles))
            )
            np.testing.assert_allclose(
                scan.angles,
                [np.mean(raw.angles[members]) for members in groups],
                rtol=0,
                atol=0,
            )
            np.testing.assert_allclose(
                scan.i0, [raw.i0[members].sum() for members in groups], rtol=1e-14
            )
            data["aggregation"] = {
                "positions": len(groups),
                "group_sizes": sizes,
                "angle_spans_deg": [
                    float(np.ptp(raw.angles[members])) for members in groups
                ],
                "angles_deg": scan.angles,
                "summed_i0": scan.i0,
                "checks": (
                    "Complete frame partition; arithmetic mean motor angles; summed I0"
                ),
            }
            if args.max_repeat_spread > 0:
                stability = workflow.repeat_frame_stability(
                    raw, groups, saturation=args.saturation
                )
                spreads = np.asarray(stability["spreads"], dtype=float)
                unstable = np.flatnonzero(spreads > args.max_repeat_spread)
                data["aggregation"]["repeat_spreads"] = spreads
                data["aggregation"]["unstable_positions"] = unstable
                if unstable.size:
                    worst = unstable[np.argsort(spreads[unstable])[::-1][:3]]
                    examples = ", ".join(
                        f"{100 * spreads[i]:.0f}% at 2theta {scan.angles[i]:.1f} deg"
                        for i in worst
                    )
                    context.warn(
                        f"Repeat frames disagree at {unstable.size} of "
                        f"{len(groups)} angles by more than "
                        f"{100 * args.max_repeat_spread:g}% in I0-normalised "
                        f"counts (worst: {examples}). The sample or beam changed "
                        "during the scan without I0 following it; the detector "
                        "fit assumes a steady sample and results may be unreliable."
                    )
        with context.stage("geometry"):
            model = workflow.PhysicalModel(
                geometry, scan, args.polarization, args.density, azimuth_range=azimuth
            )
            boundary, sensors = workflow.detector_layout(scan.shape)
            base_mask = scan.native_mask | boundary
            sensors[base_mask] = -1
            vertical = model.vertical_check()
            workflow.constant_pattern_check(model, base_mask, fit_q_range, fit_bins)
            data["geometry_checks"] = {
                "vertical": vertical,
                "constant_pattern": "passed",
                "fixed_mask_pixels": int(base_mask.sum()),
            }
        options: dict[str, Any] = {
            "npt": fit_bins,
            "iterations": args.iterations,
            "fit_frame_gains": True,
            "fractional_floor": 0.003,
            "reject_z": 5.0,
            "minimum_observations": 8,
            "shrink_weight": 300.0,
            "frame_prior_sigma": 0.01,
            "pixel_gain_clip": args.pixel_gain_clip,
            "max_bad_pixel_fraction": args.max_bad_pixel_fraction,
        }
        settings = {
            **options,
            "q_range": fit_q_range,
            "q_range_unit": "nm^-1",
            "q_step_size_angstrom_inverse": args.q_step_size,
            "two_theta_step_size_deg": args.two_theta_step_size,
            "azimuth_range_deg": azimuth,
            "angle_aggregation": {
                "enabled": True,
                "method": "sum",
                "angle_tolerance_deg": args.angle_tolerance,
                "source_frame_count": len(raw.angles),
                "analysis_position_count": len(groups),
                "group_sizes": sizes,
            },
        }
        with context.stage("fit_cache"):
            cache = workflow.build_cache(
                scan,
                model,
                base_mask,
                fit_q_range,
                fit_bins,
                saturation=np.inf,
            )
            indices = np.array(sorted(cache), dtype=int)
            data["cache"] = {
                "positions": indices,
                "observations": sum(len(item["pixels"]) for item in cache.values()),
                "bytes": sum(
                    array.nbytes for item in cache.values() for array in item.values()
                ),
            }
        reports: list[dict[str, Any]] = []
        with context.stage("held_out_validation"):
            if args.validation == "basic":
                context.warn(
                    "Independent detector validation disabled (--validation basic)."
                )
            else:
                folds = [(indices[::2], indices[1::2])]
                if args.validation == "full":
                    folds.append((indices[1::2], indices[::2]))
                sensor_gains: list[NDArray[np.floating[Any]]] = []
                for fold, (train, test) in enumerate(folds, start=1):
                    held_fit = workflow.fit_response(
                        cache,
                        train,
                        sensors,
                        len(scan.angles),
                        **{**options, "minimum_observations": 4},
                    )
                    validation = workflow.validate_response(
                        scan,
                        model,
                        cache,
                        held_fit,
                        test,
                        base_mask,
                        fit_q_range,
                        fit_bins,
                        saturation=np.inf,
                        validate_frame_gains=args.validation == "full",
                    )
                    reports.append(
                        {
                            "fold": fold,
                            "train_positions": train.tolist(),
                            "test_positions": test.tolist(),
                            "minimum_observations": 4,
                            "validate_frame_gains": args.validation == "full",
                            "metrics": validation["summary"],
                            "frame_gain_checks": validation["frame_rows"],
                        }
                    )
                    sensor_gains.append(held_fit["sensor_gains"])
                    metrics = {row["label"]: row for row in validation["summary"]}
                    for metric in (
                        "absolute_overlap_percent",
                        "centered_overlap_percent",
                        "higher_q_rms_percent",
                    ):
                        before, after = (
                            metrics["physical_only"][metric],
                            metrics["detector_only"][metric],
                        )
                        if (
                            not np.isfinite(before)
                            or not np.isfinite(after)
                            or after > before
                        ):
                            context.warn(
                                f"Fold {fold}: detector-only {metric} did not "
                                "improve or is nonfinite; inspect held-out metrics."
                            )
                    data["held_out_validation"] = reports
                    record.save()
                    del held_fit, validation
                if len(sensor_gains) == 2:
                    data["fold_sensor_log_gain_rms_percent"] = float(
                        100
                        * np.sqrt(
                            np.mean(
                                (np.log(sensor_gains[0]) - np.log(sensor_gains[1])) ** 2
                            )
                        )
                    )
        with context.stage("detector_fit"):
            fit = workflow.fit_response(
                cache, indices, sensors, len(scan.angles), **options
            )
            fit["q_range"] = fit_q_range
            thresholds = record.data["detector_health_thresholds"]
            health = detector_health.measure(fit, options["minimum_observations"])
            data["detector_fit"] = {
                "sensor_gains": fit["sensor_gains"],
                "bad_pixels": int(fit["bad_pixel_mask"].sum()),
                "history": fit["history"],
                "stage1_gains": fit["frame_gains"],
                "health": health
                | {"status": detector_health.status(health, thresholds)},
            }
            for message in detector_health.assess(health, thresholds):
                context.warn(message)
            del cache
        with context.stage("theta_integration"):
            theta_range = workflow.theta_range_for_scan(
                scan,
                model,
                base_mask | fit["bad_pixel_mask"],
            )
            theta_bins = radial_bins(theta_range, args.two_theta_step_size)
            unity = integrate_theta(
                scan, model, fit, base_mask, theta_range, theta_bins, sizes
            )
            data["theta_range_deg"] = theta_range
        with context.stage("overlap_scales"):
            scale_fit = workflow.refine_position_scales(
                unity["groups"]["merged_2theta"],
                minimum_pixel_weight=args.overlap_min_pixels,
                minimum_overlap_bins=args.overlap_min_bins,
                fractional_floor=args.overlap_floor,
                prior_sigma=args.overlap_prior_sigma or None,
            )
            final = workflow.apply_position_scales(unity, scale_fit["frame_gains"])
            data["position_scale_refinement"] = scale_fit
            if scale_fit["n_components"] > 1:
                largest = max(scale_fit["components"], key=len)
                held = sorted(set(range(scale_fit["n_positions"])) - set(largest))
                context.warn(
                    f"{len(held)} of {scale_fit['n_positions']} positions share no "
                    "usable overlap with the rest (too few counts or bins), so "
                    f"their scales are held near 1 by the prior: positions {held}"
                )
            data["integrity_checks"] = check_conservation(unity, final, scale_fit)
            if data["integrity_checks"]["unsupported_bins"]:
                context.warn(
                    "Unsupported final bins are omitted from XY; inspect HDF5 coverage."
                )
        if args.raw_audit:
            with context.stage("raw_audit"):
                data["raw_audit"] = raw_audit(
                    workflow,
                    raw,
                    scan,
                    groups,
                    model,
                    fit,
                    final,
                    theta_range,
                    theta_bins,
                    args.saturation,
                )
        else:
            data["raw_audit"] = {"status": "not_requested"}
        with context.stage("final_integration"):
            if output_range is None:
                output_range = output_theta_range(
                    q_max, model.geometry.wavelength, theta_range
                )
            output = integrate_output(
                scan,
                model,
                fit,
                base_mask,
                output_range,
                args.two_theta_step_size,
                args.q_step_size,
                final["frame_gains"],
                subwedges=args.max_wedge_asymmetry > 0,
            )
            data["output_theta_range_deg"] = output_range
        with context.stage("anisotropy"):
            data["anisotropy"] = check_anisotropy(
                output.pop("subwedges", {}), azimuth, args.max_wedge_asymmetry
            )
            if data["anisotropy"].get("warning"):
                context.warn(data["anisotropy"]["warning"])
        with context.stage("exports"):
            settings.update(
                position_scale_model="two_stage_overlap",
                refine_all_position_scales=True,
                position_scale_refinement={
                    **scale_fit["settings"],
                    "range": (
                        "full unmasked scan 2theta range; independent of output crop"
                    ),
                    "theta_range_deg": theta_range,
                    "gauge": scale_fit["gauge"],
                    "replaces_stage1_gains": True,
                },
            )
            calibration_path = context.product_directory / "detector_corrections.h5"
            export_fit = {**fit, "frame_gains": final["frame_gains"]}
            workflow.save_calibration(
                calibration_path,
                scan,
                model,
                export_fit,
                base_mask,
                sensors,
                settings,
                reports,
            )
            # Augment only our newly-created local output; never source files.
            with h5py.File(calibration_path, "r+") as target:
                diagnostic = workflow.h5_group(target, "fit_diagnostics")
                nuisance = diagnostic.create_dataset(
                    "detector_fit_nuisance_frame_gains", data=fit["frame_gains"]
                )
                nuisance.attrs["stage"] = (
                    "stage 1 diagnostic only; not the final applied gains"
                )
                diagnostic.attrs["validation_scope"] = record.data["validation_scope"]
                diagnostic.attrs["frame_gains_stage"] = "full-range overlaps"
                diagnostic.attrs["position_scale_refinement_json"] = json.dumps(
                    json_safe(scale_fit), allow_nan=False
                )
                diagnostic.attrs["scale_uncertainty"] = (
                    "not propagated; overlap edges and split bins are correlated"
                )
            calibration = workflow.load_calibration(calibration_path)
            np.testing.assert_array_equal(
                calibration["frame_gains"], final["frame_gains"]
            )
            workflow.save_processed(
                context.pattern_path, scan, calibration, model, output
            )
            data["outputs"] = {
                "calibration": context.relative(calibration_path),
                **save_xy(context.directory, output, context.xy_stem),
            }
        with context.stage("jpeg_diagnostics"):
            summary = save_diagnostics(
                context.product_directory,
                raw,
                scan,
                groups,
                model,
                base_mask,
                fit,
                unity,
                final,
                scale_fit,
                theta_range=theta_range,
                diagnostic_range=tuple(args.diagnostic_range),
                min_pixel_weight=args.overlap_min_pixels,
                dpi=args.jpeg_dpi,
            )
            summary["figures"] = [
                context.relative(context.product_directory / name)
                for name in summary.get("figures", [])
            ]
            data["diagnostics"] = summary
            for message in summary.get("warnings", []):
                context.warn(message)
    return output


def combine_point_pattern(
    target: h5py.File, source_path: Path, point: Mapping[str, Any]
) -> None:
    """Copy one point's pattern entry into the combined multi-point file."""
    import eiger_correction.eiger_workflow as workflow

    name = point["label"]
    with h5py.File(source_path, "r") as source:
        source.copy(source["entry"], target, name=name)
        entry = workflow.h5_group(target, name)
        # File-level provenance moves onto the entry; the file-level plot
        # pointer ("default" -> "entry") must not replace the entry's own.
        for key, value in source.attrs.items():
            if key not in ("default", "NX_class"):
                entry.attrs[key] = value
    entry.attrs["NX_class"] = "NXentry"
    entry.attrs["data_point_index"] = point["index"]
    collection = entry.create_group("data_point")
    collection.attrs["NX_class"] = "NXcollection"
    collection.attrs["axis"] = point["axis"]
    collection.attrs["partition"] = point["partition"]
    if point["setpoint"] is not None:
        setpoint = collection.create_dataset("setpoint", data=point["setpoint"])
        setpoint.attrs["units"] = point["unit"]
    readings = collection.create_dataset("readings", data=point["readings"])
    readings.attrs["units"] = point["unit"]
    readings.attrs["description"] = f"{point['axis']} reading for each raw frame"
    collection.create_dataset(
        "source_frame_indices", data=np.arange(point["start"], point["stop"])
    )
    for key in ("measured_mean", "measured_std", "measured_min", "measured_max"):
        if point[key] is not None:
            collection.attrs[key] = point[key]


def check_combined_pattern(
    path: Path, label: str, processed: Mapping[str, Any]
) -> None:
    """Read back a combined entry against the integrated arrays."""
    import eiger_correction.eiger_workflow as workflow

    with h5py.File(path, "r") as file:
        for name, payload in processed["groups"].items():
            group = workflow.h5_group(file, f"{label}/{name}")
            for key in ("intensity", "sigma"):
                np.testing.assert_allclose(
                    workflow.h5_dataset(group, key)[()], payload[key], equal_nan=True
                )


SUMMARY_ENTRY = "summary"


def common_output_range(
    raw: Scan,
    geometry: Mapping[str, Any],
    args: argparse.Namespace,
    azimuth: tuple[float, float] | None,
    q_max: float | None,
) -> tuple[float, float]:
    """One final 2theta range for every data point, so their grids can be stacked.

    An output Q limit already gives a fixed range. Otherwise use the largest
    unmasked pyFAI pixel-centre angle over all motor positions in the scan with
    the fixed (native + module-gap) mask only: it cannot depend on any point's
    fitted bad pixels, so bins a point cannot reach are unsupported, not cropped.
    """
    import eiger_correction.eiger_workflow as workflow

    positions = replace(raw, angles=np.unique(raw.angles), source_frames=None)
    positions.i0 = np.ones(len(positions.angles))
    model = workflow.PhysicalModel(
        geometry, positions, args.polarization, args.density, azimuth_range=azimuth
    )
    if q_max is not None:
        return output_theta_range(q_max, model.geometry.wavelength, (0.0, 180.0))
    boundary, _ = workflow.detector_layout(raw.shape)
    return workflow.theta_range_for_scan(
        positions, model, np.asarray(raw.native_mask) | boundary
    )


def write_stacked_summary(
    path: Path,
    points: Sequence[Mapping[str, Any]],
    skipped: Collection[str] = (),
) -> dict[str, Any]:
    """Add a 2D [data point, radial bin] final-intensity dataset per grid.

    Each row is that point's final diffraction pattern exactly as exported to
    its XY file; bins the XY omits as unsupported are NaN here. Every point must
    share the same grid (no regridding or interpolation). Uncertainties and
    accumulators stay in the per-point entries. Points in ``skipped`` (no beam)
    have no entry and are whole NaN rows, so the point axis stays complete.
    """
    import eiger_correction.eiger_workflow as workflow

    labels = [str(point["label"]) for point in points]
    present = [label for label in labels if label not in skipped]
    if not present:
        raise ValueError("No processed data points to stack")
    setpoints = [point["setpoint"] for point in points]
    measured = np.array(
        [
            np.nan if point["measured_mean"] is None else point["measured_mean"]
            for point in points
        ]
    )
    unit = str(points[0]["unit"])
    units = "degC" if unit == "C" else unit
    has_setpoints = all(value is not None for value in setpoints)
    steps = np.diff(np.asarray(setpoints, dtype=float)) if has_setpoints else None
    # A plotting axis must be monotonic; heat/cool cycles fall back to index.
    primary = (
        "setpoint"
        if steps is not None and (np.all(steps > 0) or np.all(steps < 0))
        else "point_index"
    )
    summary: dict[str, Any] = {
        "entry": SUMMARY_ENTRY,
        "point_axis": primary,
        "datasets": {},
        "skipped_points": [label for label in labels if label in skipped],
    }
    with h5py.File(path, "r+") as file:
        entry = file.create_group(SUMMARY_ENTRY)
        entry.attrs["NX_class"] = "NXentry"
        entry.attrs["default"] = "merged_q"
        description = (
            "Final diffraction patterns stacked as [data point, radial bin]; "
            "rows equal the per-point XY intensities, NaN where unsupported"
        )
        if summary["skipped_points"]:
            entry.attrs["skipped_points"] = summary["skipped_points"]
            description += "; skipped (no beam) points are NaN rows"
        entry.attrs["description"] = description
        for name, axis_name in (
            ("merged_q", "q_angstrom"),
            ("merged_2theta", "two_theta_deg"),
        ):
            sources = {
                label: workflow.h5_group(file, f"{label}/{name}") for label in present
            }
            reference = sources[present[0]]
            axis = workflow.h5_dataset(reference, axis_name)[()]
            for label, source in sources.items():
                if not np.array_equal(workflow.h5_dataset(source, axis_name)[()], axis):
                    raise ValueError(
                        f"{label}/{name} grid differs from {present[0]}; "
                        "cannot stack data points"
                    )
            group = entry.create_group(name)
            group.create_dataset(axis_name, data=axis)
            group[axis_name].attrs.update(dict(reference[axis_name].attrs))
            intensity = np.stack(
                [
                    workflow.h5_dataset(sources[label], "intensity")[()]
                    if label in sources
                    else np.full(axis.shape, np.nan)
                    for label in labels
                ]
            )
            group.create_dataset(
                "intensity", data=intensity, compression="gzip", shuffle=True
            )
            group.create_dataset("point_index", data=np.arange(len(points)))
            group.create_dataset("point_label", data=labels, dtype=h5py.string_dtype())
            group.create_dataset("measured_temperature", data=measured)
            group["measured_temperature"].attrs["units"] = units
            group["measured_temperature"].attrs["long_name"] = (
                f"Mean {points[0]['axis']} reading ({units})"
            )
            point_axes = ["point_index", "measured_temperature"]
            if has_setpoints:
                group.create_dataset(
                    "setpoint", data=np.asarray(setpoints, dtype=float)
                )
                group["setpoint"].attrs["units"] = units
                group["setpoint"].attrs["long_name"] = f"Setpoint ({units})"
                point_axes.append("setpoint")
            group["point_index"].attrs["long_name"] = "Data point index"
            # Same NeXus + legacy dataset-level tags as the per-point entries, so
            # DAWN and other readers plot intensity against the primary axes.
            workflow.tag_nxdata(group, "intensity", (primary, axis_name), "image")
            for point_axis in point_axes:
                group.attrs[f"{point_axis}_indices"] = 0
            group["intensity"].attrs["long_name"] = "Normalized intensity (a.u.)"
            summary["datasets"][name] = {
                "path": f"/{SUMMARY_ENTRY}/{name}/intensity",
                "shape": list(intensity.shape),
            }
        file.attrs["NX_class"] = "NXroot"
        file.attrs["default"] = SUMMARY_ENTRY
    return summary


def reconcile_energies(
    raw: Scan,
    geometry: Mapping[str, Any],
    geometry_source: str,
    record: RunRecord,
) -> Scan:
    """Warn when the recorded incident energies disagree; never block processing.

    Up to three sources: the EIGER metadata energy (the detector's own setting,
    for its threshold and flatfield), the NeXus geometry wavelength, and an
    explicit --geometry wavelength. The geometry's wavelength (an explicit
    file's, as the user's deliberate choice) is the photons' energy: it is used
    for integration and for everything physical (sensor absorption, the
    polarisation default, the detector-health band).
    A wrong EIGER energy compromises the detector's own calibration and cannot
    be repaired here, but integration still runs, with a warning.
    """
    energies = {
        "eiger": raw.energy_kev,
        "nexus_geometry": HC_KEV_ANGSTROM / (raw.wavelength_m * 1e10),
    }
    if geometry_source == "file" and "wavelength" in geometry:
        # A file without a wavelength fails later, in PhysicalModel.
        wavelength = float(geometry["wavelength"])
        energies["geometry_file"] = HC_KEV_ANGSTROM / (wavelength * 1e10)
        raw = replace(raw, wavelength_m=wavelength)
    record.data["incident_energies_kev"] = energies
    values = list(energies.values())
    if max(values) - min(values) > ENERGY_RTOL * min(values):
        labels = {
            "eiger": "EIGER metadata",
            "nexus_geometry": "NeXus geometry",
            "geometry_file": "--geometry file",
        }
        listed = ", ".join(f"{labels[k]} {v:.4f} keV" for k, v in energies.items())
        used = "--geometry file" if "geometry_file" in energies else "NeXus geometry"
        record.data["warnings"].append(
            f"Incident energies disagree by more than {ENERGY_RTOL:.1%}: {listed}. "
            f"Integration and sensor absorption use the {used} wavelength. If "
            "the EIGER energy is wrong, its threshold and flatfield were set for "
            "the wrong energy."
        )
    return raw


def write_reduced_pattern(
    record: RunRecord, directory: Path, source: Path, raw: Any
) -> None:
    """The reduced pattern contract that PDF backends read (reduced.py)"""
    with record.stage("reduced_pattern"):
        provenance = {
            "producer": "eiger-correction",
            "producer_version": __version__,
            "source_scan": str(raw.path),
            "geometry_source": str(record.data["inputs"].get("geometry_source", "")),
            "polarization_source": record.data["polarization"]["source"],
            "converted_from": source.name,
        }
        count = reduced.write(source, directory / reduced.FILENAME, provenance)
        record.data["reduced_pattern"] = {"file": reduced.FILENAME, "patterns": count}


def extract(args: argparse.Namespace, directory: Path, record: RunRecord) -> None:
    # Register compressed detector filters and import scientific libraries inside
    # the captured run, so library messages/warnings go to run.log as well.
    import hdf5plugin  # noqa: F401

    import eiger_correction.eiger_workflow as workflow

    with record.stage("inputs"):
        check_arguments(args)
        geometry, geometry_provenance = load_geometry(args.scan, args.geometry)
        record.data["inputs"] = {"scan": args.scan.resolve(), **geometry_provenance}
        raw = workflow.load_scan(args.scan, args.detector, args.monitor, args.metadata)
        raw = reconcile_energies(
            raw, geometry, geometry_provenance["geometry_source"], record
        )
        q_max, q_max_source = resolve_q_max(args.scan, args.q_max)
        record.data["detector_threshold_kev"] = raw.threshold_kev
        if raw.threshold_kev is None:
            record.data["warnings"].append(
                "The detector metadata records no energy threshold "
                "(_dectris/threshold_energy/threshold_1); PDF backends cannot "
                "leave out simulated photons the detector did not count"
            )
        factor, source, warning = resolve_polarization(
            args.polarization, workflow.beam_energy_kev(raw)
        )
        args.polarization = factor
        record.data["polarization"] = {"factor": factor, "source": source}
        if warning:
            record.data["warnings"].append(warning)
        record.data["detector_health_thresholds"] = detector_health.resolve_thresholds(
            workflow.beam_energy_kev(raw),
            args.max_pixel_gain_sigma,
            args.max_large_gain_pixels,
            args.health_config,
        )
        record.data["output_q_max_angstrom_inverse"] = q_max
        record.data["output_q_max_source"] = q_max_source
        # Tiny optional metadata read, not another detector-data pass.
        with h5py.File(raw.path, "r") as source:
            current_path = "entry/instrument/synchrotron/current"
            if current_path in source:
                try:
                    raw.ring_current = np.asarray(
                        workflow.h5_dataset(source, current_path)[()], dtype=float
                    ).reshape(-1)
                except (ValueError, TypeError, OSError):
                    record.data["warnings"].append(
                        "Optional ring-current metadata could not be decoded; "
                        "overlay omitted."
                    )
        points = find_data_points(raw.path, raw.angles, args.angle_tolerance)
        # Single sweep: one whole-scan check. Multi-point: check each point, so
        # a beam dropout skips only the affected points.
        beam_check: dict[str, Any] | None = None
        point_beams: list[dict[str, Any]] | None = None
        if args.min_beam_counts > 0:
            if points is None:
                beam_check = workflow.check_beam(
                    raw, args.min_beam_counts, saturation=args.saturation
                )
            else:
                point_beams = check_point_beams(args, raw, points)
        azimuth = workflow.validate_azimuth_range(
            None if args.all_azimuths else args.azimuth_range
        )
        packages: dict[str, str] = {}
        for name in (
            "numpy",
            "scipy",
            "h5py",
            "pyFAI",
            "xraylib",
            "matplotlib",
            "hdf5plugin",
        ):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = "unknown"
        record.data["software"] = {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": packages,
            "source_sha256": {
                name: hashlib.sha256(
                    Path(__file__).with_name(name).read_bytes()
                ).hexdigest()
                for name in (
                    "extract_eiger_corrections.py",
                    "eiger_workflow.py",
                    "eiger_diagnostics.py",
                    "eiger_report.py",
                    "detector_health.py",
                )
            },
        }
        record.data["inputs"] = {
            "scan": raw.path,
            "detector": raw.detector_path,
            **geometry_provenance,
            "raw_frames": len(raw.angles),
            "azimuth_range_deg": azimuth,
            "beam_check": beam_check,
        }
        if points is not None:
            record.data["inputs"]["data_point_axis"] = POINT_AXIS_NAME
            record.data["inputs"]["data_point_partition"] = points[0]["partition"]
            record.data["data_points"] = [
                {
                    key: point[key]
                    for key in (
                        "index",
                        "label",
                        "axis",
                        "setpoint",
                        "unit",
                        "start",
                        "stop",
                        "raw_frames",
                        "measured_mean",
                        "measured_std",
                        "measured_min",
                        "measured_max",
                        "readings",
                    )
                }
                | {"status": "pending"}
                for point in points
            ]
            for data, beam in zip(
                record.data["data_points"], point_beams or [], strict=False
            ):
                data["beam_check"] = beam["summary"]
                if beam["no_beam"] is not None:
                    data["status"] = SKIPPED_NO_BEAM
                    data["warnings"] = [beam["no_beam"]]
                    record.data["warnings"].append(
                        f"{data['label']}: skipped. {beam['no_beam']}"
                    )

    if points is None:
        process_point(
            args,
            raw,
            geometry,
            azimuth,
            q_max,
            PointContext(
                record, record.data, directory, directory, directory / "pattern.h5"
            ),
        )
        write_reduced_pattern(record, directory, directory / "pattern.h5", raw)
        record.data["outputs"] = {
            "calibration": record.data["outputs"]["calibration"],
            "pattern": "pattern.h5",
            "reduced_pattern": reduced.FILENAME,
            **{
                key: value
                for key, value in record.data["outputs"].items()
                if key.startswith("xy_")
            },
            "log": "run.log",
        }
        return

    skipped = {
        data["label"]
        for data in record.data["data_points"]
        if data["status"] == SKIPPED_NO_BEAM
    }
    # One pattern file holds every processed data point as its own NXentry.
    combined = directory / "patterns.h5"
    with h5py.File(combined, "x") as target:
        target.attrs["schema"] = "eiger_processed_multi_point_v1"
        target.attrs["source_scan"] = str(raw.path)
        target.attrs["data_point_axis"] = POINT_AXIS_NAME
        target.attrs["data_points"] = len(points)
        target.attrs["default"] = next(
            point["label"] for point in points if point["label"] not in skipped
        )
        if skipped:
            target.attrs["skipped_data_points"] = sorted(skipped)
    with record.stage("common_output_range"):
        output_range = common_output_range(raw, geometry, args, azimuth, q_max)
        record.data["output_theta_range_deg"] = output_range
    outputs: dict[str, str] = {"pattern": combined.name}
    point_records: list[dict[str, Any]] = record.data["data_points"]
    for point, data in zip(points, point_records, strict=True):
        label = point["label"]
        if label in skipped:
            continue
        data["status"] = "running"
        point_directory = directory / label
        point_directory.mkdir(exist_ok=False)
        try:
            with tempfile.TemporaryDirectory(
                dir=directory, prefix=".pattern_"
            ) as staging:
                pattern_path = Path(staging) / "pattern.h5"
                output = process_point(
                    args,
                    workflow.subset_scan(raw, np.arange(point["start"], point["stop"])),
                    geometry,
                    azimuth,
                    q_max,
                    PointContext(
                        record,
                        data,
                        directory,
                        point_directory,
                        pattern_path,
                        xy_stem=label,
                        label=label,
                    ),
                    output_range,
                )
                with record.stage(f"{label}/combine_pattern"):
                    with h5py.File(combined, "r+") as target:
                        combine_point_pattern(target, pattern_path, point)
                    check_combined_pattern(combined, label, output)
        except BaseException:
            data["status"] = "failed"
            raise
        data["status"] = "completed"
        data["outputs"]["pattern"] = f"{combined.name}::/{label}"
        for key, value in data["outputs"].items():
            if key.startswith("xy_"):
                outputs[f"{label}_{key}"] = value
        del output
    with record.stage("stacked_summary"):
        record.data["stacked_patterns"] = write_stacked_summary(
            combined, points, skipped
        )
    write_reduced_pattern(record, directory, combined, raw)
    outputs["reduced_pattern"] = reduced.FILENAME
    outputs["log"] = "run.log"
    record.data["outputs"] = outputs

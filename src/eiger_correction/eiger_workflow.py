"""Raw EIGER calibration and processing routines for the extraction CLI."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import pyFAI
import xraylib
from numpy.typing import ArrayLike, NDArray
from pyFAI.containers import Integrate1dResult
from pyFAI.goniometer import Goniometer
from pyFAI.integrator.azimuthal import AzimuthalIntegrator

from eiger_correction.constants import CDTE_DENSITY_G_CM3

SCHEMA = "eiger_joint_calibration_v1"
METHOD = ("bbox", "csr", "cython")
UNCERTAINTY = (
    "Raw-count Poisson propagation only; excludes calibration, I0, "
    "model uncertainty and bin covariance"
)

FloatArray = NDArray[np.floating[Any]]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.integer[Any]]
Payload = dict[str, Any]
Cache = dict[int, dict[str, NDArray[Any]]]


def h5_dataset(node: h5py.Group, path: str) -> h5py.Dataset:
    """Look up a dataset without a runtime type check, so test mocks still work."""
    return cast(h5py.Dataset, node[path])


def h5_group(node: h5py.Group, path: str) -> h5py.Group:
    """Look up a group without a runtime type check."""
    return cast(h5py.Group, node[path])


def _array(file: h5py.Group, path: str) -> NDArray[Any]:
    dataset = file[path]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{path} is not a dataset")
    return np.asarray(dataset[()])


def _text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


#: hc (keV Å), to convert a wavelength to a photon energy
HC_KEV_ANGSTROM = 12.398419843320026


@dataclass
class Scan:
    path: Path
    detector_path: Path
    detector_dataset: str
    angles: FloatArray
    i0: FloatArray
    native_mask: BoolArray
    energy_kev: float
    thickness_m: float
    material: str
    orientation: int
    wavelength_m: float
    shape: tuple[int, int]
    # Optional raw-frame synchrotron ring current, used only for diagnostics.
    ring_current: FloatArray | None = None
    # Detector-file frame index of each entry in ``angles`` when this scan is a
    # subset (one data point of a multi-point scan); None means 0..n-1.
    source_frames: IntArray | None = None
    # The detector's lower energy threshold (keV): photons below it are not
    # counted. None when the metadata does not record it.
    threshold_kev: float | None = None


def beam_energy_kev(scan: Scan) -> float:
    """The photon energy (keV), from the wavelength the geometry was calibrated
    with and integration uses; ``scan.energy_kev`` is the detector's own
    setting, for its threshold and flatfield"""
    return HC_KEV_ANGSTROM / (scan.wavelength_m * 1e10)


#: The lower energy threshold in the detector metadata file (eV)
THRESHOLD_PATH = "_dectris/threshold_energy/threshold_1"


def source_frame_indices(scan: Scan) -> IntArray:
    """Detector-file frame indices for each frame of ``scan``, in order."""
    frames = getattr(scan, "source_frames", None)
    if frames is None:
        return np.arange(len(scan.angles))
    return np.asarray(frames, dtype=np.intp)


def subset_scan(scan: Scan, frames: ArrayLike) -> Scan:
    """Select raw frames (e.g. one data point) without copying detector data.

    ``frames`` index ``scan.angles``; detector reads are redirected through
    ``source_frames`` so the subset can be grouped and audited like a full scan.
    """
    frames = np.asarray(frames, dtype=np.intp).reshape(-1)
    if not frames.size or np.any((frames < 0) | (frames >= len(scan.angles))):
        raise ValueError("Data-point frames must be nonempty valid frame indices")
    if np.unique(frames).size != frames.size:
        raise ValueError("Data-point frames must not repeat")
    ring = scan.ring_current
    if ring is not None:
        ring = np.asarray(ring)
        ring = ring[frames] if ring.shape == scan.angles.shape else None
    return replace(
        scan,
        angles=np.asarray(scan.angles)[frames],
        i0=np.asarray(scan.i0)[frames],
        ring_current=ring,
        source_frames=source_frame_indices(scan)[frames],
    )


def load_scan(
    path: str | Path,
    detector_path: str | Path | None = None,
    monitor_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> Scan:
    path = Path(path).resolve()
    detector_path = (
        Path(detector_path)
        if detector_path
        else path.with_name(path.stem + "-fastcs_eiger_000001.h5")
    )
    monitor_path = (
        Path(monitor_path) if monitor_path else path.with_name(path.stem + "-i0.h5")
    )
    metadata_path = (
        Path(metadata_path)
        if metadata_path
        else path.with_name(path.stem + "-fastcs_eiger_meta.h5")
    )
    detector_dataset = "data"
    with h5py.File(path, "r") as file:
        angles = _array(file, "entry/fastcs_eiger/tth").astype(float).reshape(-1)
        calibration = file["entry/plan_metadata/geometry_calibration"]
        if isinstance(calibration, h5py.Dataset):
            calibration_config = json.loads(_text(calibration[()]))
            orientation = int(calibration_config["detector_config"]["orientation"])
            wavelength = float(calibration_config["wavelength"])
        else:
            group = cast(h5py.Group, calibration)
            orientation = int(_array(group, "detector_config/orientation"))
            wavelength = float(_array(group, "wavelength"))
        nexus_mask = (
            _array(file, "entry/instrument/fastcs_eiger/pixel_mask")
            if "entry/instrument/fastcs_eiger/pixel_mask" in file
            else None
        )
        if not detector_path.exists():
            detector_path, detector_dataset = path, "entry/fastcs_eiger/data"
    with h5py.File(monitor_path, "r") as file:
        i0 = _array(file, "entry/data/data").astype(float).reshape(-1)
    with h5py.File(metadata_path, "r") as file:
        mask = _array(file, "mask") != 0
        energy = float(_array(file, "_dectris/incident_energy").reshape(-1)[0]) / 1000
        thickness = float(_array(file, "_dectris/sensor_thickness").reshape(-1)[0])
        material = _text(_array(file, "_dectris/sensor_material").reshape(-1)[0])
        threshold_kev = (
            float(_array(file, THRESHOLD_PATH).reshape(-1)[0]) / 1000
            if THRESHOLD_PATH in file
            else None
        )
    with h5py.File(detector_path, "r") as file:
        shape = h5_dataset(file, detector_dataset).shape
    if (
        shape != (len(angles), 512, 1028)
        or len(i0) != len(angles)
        or mask.shape != shape[1:]
    ):
        raise ValueError(
            "Expected matching frame, angle, I0 and mask arrays "
            "for EIGER2 CdTe 500K (512,1028)"
        )
    if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(i0) & (i0 > 0)):
        raise ValueError(
            "Angles must be finite and every I0 must be finite and positive "
            "(I0 at or below zero usually means there was no beam)"
        )
    if material != "CdTe" or energy <= 0 or thickness <= 0:
        raise ValueError(
            "This workflow requires positive energy/thickness and CdTe metadata"
        )
    if nexus_mask is not None and nexus_mask.shape == mask.shape:
        mask |= nexus_mask != 0
    return Scan(
        path,
        detector_path.resolve(),
        detector_dataset,
        angles,
        i0,
        mask,
        energy,
        thickness,
        material,
        orientation,
        wavelength,
        (shape[1], shape[2]),
        threshold_kev=threshold_kev,
    )


class NoBeamError(ValueError):
    """The detector frames hold no diffracted beam (shutter closed, beam off).

    ``summary`` holds the sampled-frame statistics when they were measured.
    """

    def __init__(self, message: str, summary: Payload | None = None) -> None:
        super().__init__(message)
        self.summary = summary


# Mean counts per valid pixel per frame below which a frame is treated as dark.
# Surveyed i15-1 2026 scans: beam-off scans sit near 1e-5 (single noise counts),
# while real 2theta sweeps are >= 0.3 and typically 30-400. I0 is not used
# because its amplifier offset and gain make it unreliable as a beam indicator.
MIN_BEAM_COUNTS_PER_PIXEL = 1e-3


def check_beam(
    scan: Scan,
    min_counts_per_pixel: float = MIN_BEAM_COUNTS_PER_PIXEL,
    sample_frames: int = 32,
    saturation: float = 1e7,
) -> Payload:
    """Fail fast when the detector saw no beam, before any expensive stage.

    Reads up to ``sample_frames`` evenly spaced frames and computes each one's
    mean counts per valid pixel (native mask, negative, nonfinite and saturated
    values excluded). If the median frame is below ``min_counts_per_pixel``,
    most of the scan is dark and :class:`NoBeamError` is raised.
    """
    if not np.isfinite(min_counts_per_pixel) or min_counts_per_pixel <= 0:
        raise ValueError("min_counts_per_pixel must be finite and positive")
    if sample_frames < 1:
        raise ValueError("sample_frames must be positive")
    if not np.isfinite(saturation) or saturation <= 0:
        raise ValueError("saturation must be finite and positive")
    sources = source_frame_indices(scan)
    if sources.size == 0:
        raise ValueError("Scan has no frames")
    picks = np.unique(
        np.linspace(0, sources.size - 1, min(sources.size, sample_frames)).astype(
            np.intp
        )
    )
    means = np.empty(picks.size)
    with h5py.File(scan.detector_path, "r") as file:
        data = h5_dataset(file, scan.detector_dataset)
        for position, pick in enumerate(picks):
            frame = np.asarray(data[int(sources[pick])], dtype=np.float64)
            valid = (
                ~scan.native_mask
                & np.isfinite(frame)
                & (frame >= 0)
                & (frame < saturation)
            )
            if not valid.any():
                raise ValueError(f"Frame {int(sources[pick])} has no valid pixels")
            means[position] = frame[valid].mean()
    median = float(np.median(means))
    summary: Payload = {
        "sampled_frames": int(picks.size),
        "median_counts_per_pixel": median,
        "min_counts_per_pixel": float(means.min()),
        "max_counts_per_pixel": float(means.max()),
        "threshold_counts_per_pixel": float(min_counts_per_pixel),
        "dark_frame_fraction": float(np.mean(means < min_counts_per_pixel)),
    }
    if median < min_counts_per_pixel:
        raise NoBeamError(
            f"No beam: median {median:.3g} counts per pixel per frame over "
            f"{picks.size} sampled frames is below {min_counts_per_pixel:g} "
            f"(median I0 {float(np.median(scan.i0)):.3g}). Check whether the "
            "shutter was open and the beam was on during this scan; use "
            "--min-beam-counts 0 to skip this check.",
            summary,
        )
    return summary


def aggregate_equal_angle_frames(
    scan: Scan,
    output_path: str | Path,
    saturation: float = 1e7,
    angle_tolerance: float = 0.0,
) -> tuple[Scan, list[NDArray[np.intp]]]:
    """Sum equal or tolerance-matched angle frames and I0 into a compact file.

    A detector pixel is retained in an aggregate only when every constituent
    frame has a finite, nonnegative, nonsaturated value at that pixel. This
    avoids treating a missing/saturated frame as a zero-count measurement.
    Group angles are arithmetic means of motor readings (one per frame),
    independent of I0; summed I0 is used only for intensity normalization.
    The original scan files are never modified.
    """
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite aggregated data: {output_path}")
    if not np.isfinite(saturation) or saturation <= 0:
        raise ValueError("saturation must be finite and positive")
    if not np.isfinite(angle_tolerance) or angle_tolerance < 0:
        raise ValueError("angle_tolerance must be finite and nonnegative")

    unique_angles, inverse = np.unique(scan.angles, return_inverse=True)
    angle_clusters: list[list[int]] = []
    for angle_index, angle in enumerate(unique_angles):
        if (
            not angle_clusters
            or angle - unique_angles[angle_clusters[-1][0]] > angle_tolerance
        ):
            angle_clusters.append([angle_index])
        else:
            angle_clusters[-1].append(angle_index)
    cluster_for_angle = np.empty(len(unique_angles), dtype=np.int32)
    for cluster_index, cluster in enumerate(angle_clusters):
        cluster_for_angle[cluster] = cluster_index
    group_for_frame = cluster_for_angle[inverse]
    group_members = [
        np.flatnonzero(group_for_frame == group_index)
        for group_index in range(len(angle_clusters))
    ]
    grouped_i0 = np.array(
        [scan.i0[members].sum() for members in group_members], dtype=float
    )
    grouped_angles = np.array(
        [np.mean(scan.angles[members]) for members in group_members], dtype=float
    )
    if not np.all(np.isfinite(grouped_i0) & (grouped_i0 > 0)):
        raise ValueError("Aggregated I0 values must be finite and positive")

    with (
        h5py.File(scan.detector_path, "r") as source,
        h5py.File(output_path, "x") as target,
    ):
        source_data = h5_dataset(source, scan.detector_dataset)
        aggregated = target.create_dataset(
            "data",
            shape=(len(angle_clusters), *scan.shape),
            dtype=np.float64,
            chunks=(1, *scan.shape),
            compression="lzf",
        )
        source_frames = source_frame_indices(scan)
        for group_index, members in enumerate(group_members):
            total = np.zeros(scan.shape, dtype=np.float64)
            invalid = np.zeros(scan.shape, dtype=bool)
            for frame_index in members:
                frame = np.asarray(
                    source_data[int(source_frames[frame_index])], dtype=np.float64
                )
                frame_invalid = (
                    ~np.isfinite(frame) | (frame < 0) | (frame >= saturation)
                )
                invalid |= frame_invalid
                total += np.where(frame_invalid, 0.0, frame)
            total[invalid] = np.nan
            aggregated[group_index] = total

        offsets = np.zeros(len(group_members) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(members) for members in group_members])
        target.create_dataset("group_offsets", data=offsets)
        target.create_dataset(
            "source_frame_indices",
            data=source_frames[np.concatenate(group_members)],
        )
        target.attrs["aggregation"] = (
            "angle-group raw-count sum; I0 summed; "
            "any invalid constituent masks that pixel"
        )
        target.attrs["angle_tolerance_deg"] = angle_tolerance
        target.attrs["source_scan"] = str(scan.path)

    return replace(
        scan,
        detector_path=output_path,
        detector_dataset="data",
        angles=grouped_angles,
        i0=grouped_i0,
        # Raw-frame metadata does not describe the grouped positions.
        ring_current=None,
        source_frames=None,
    ), group_members


# Largest tolerated spread, (max - min) / median, of I0-normalised total counts
# between repeat frames at one detector angle. Repeat frames share geometry and
# detector, so only the sample or beam can change them.
MAX_REPEAT_SPREAD = 0.03


def repeat_frame_stability(
    scan: Scan,
    groups: Sequence[ArrayLike],
    saturation: float = 1e7,
) -> Payload:
    """Measure how far repeat frames at each detector angle disagree.

    Each frame's total counts over valid pixels (native mask, negative,
    nonfinite and saturated values excluded) is divided by its I0. Within one
    angle group these should agree to well under 1%; a larger spread means the
    scattering changed in time without I0 following it (sample moving or
    settling, beam drifting across a capillary). Single-frame groups have no
    spread. Indices in ``groups`` refer to ``scan.angles``.
    """
    if not np.isfinite(saturation) or saturation <= 0:
        raise ValueError("saturation must be finite and positive")
    sources = source_frame_indices(scan)
    spreads = np.zeros(len(groups))
    with h5py.File(scan.detector_path, "r") as file:
        data = h5_dataset(file, scan.detector_dataset)
        for group_index, members in enumerate(groups):
            members = np.asarray(members, dtype=np.intp).reshape(-1)
            if members.size < 2:
                continue
            totals = np.empty(members.size)
            for position, member in enumerate(members):
                frame = np.asarray(data[int(sources[member])], dtype=np.float64)
                valid = (
                    ~scan.native_mask
                    & np.isfinite(frame)
                    & (frame >= 0)
                    & (frame < saturation)
                )
                totals[position] = frame[valid].sum() / scan.i0[member]
            median = float(np.median(totals))
            if median > 0:
                spreads[group_index] = (totals.max() - totals.min()) / median
    return {
        "spreads": spreads,
        "max_spread": float(spreads.max(initial=0.0)),
        "median_spread": float(np.median(spreads)) if spreads.size else 0.0,
    }


def detector_layout(
    shape: tuple[int, ...],
) -> tuple[BoolArray, NDArray[np.int16]]:
    if shape != (512, 1028):
        raise ValueError("Only the documented EIGER2 CdTe 500K layout is supported")
    boundaries = np.zeros(shape, dtype=bool)
    boundaries[:2] = boundaries[-2:] = True
    boundaries[:, :2] = boundaries[:, -2:] = True
    boundaries[254:258] = True
    for start, stop in ((254, 258), (511, 517), (770, 774)):
        boundaries[:, start:stop] = True
    sensors = np.full(shape, -1, dtype=np.int16)
    index = 0
    for start_column, stop_column in ((2, 254), (258, 511), (517, 770), (774, 1026)):
        for start_row, stop_row in ((2, 254), (258, 510)):
            sensors[start_row:stop_row, start_column:stop_column] = index
            index += 1
    return boundaries, sensors


def _geometry_from_config(config: Mapping[str, Any]) -> Goniometer:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json") as file:
        json.dump(config, file)
        file.flush()
        return Goniometer.sload(file.name)


def validate_azimuth_range(
    azimuth_range: ArrayLike | None,
) -> tuple[float, float] | None:
    """Normalize a directed, inclusive chi wedge in degrees; None keeps all chi.

    Bounds may cross the +/-180-degree seam, e.g. (170, -170). Equal
    endpoints are invalid; a +/-360-degree span explicitly selects all chi.
    """
    if azimuth_range is None:
        return None
    message = (
        "azimuth_range must be None or two finite degree bounds with 0 < width <= 360"
    )
    try:
        limits = np.asarray(azimuth_range, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error
    if limits.shape != (2,) or not np.all(np.isfinite(limits)):
        raise ValueError(message)
    lower, upper = map(float, limits)
    if not 0 < abs(upper - lower) <= 360:
        raise ValueError(message)
    return lower, upper


def azimuth_mask(
    model: PhysicalModel,
    angle: float,
    integrator: AzimuthalIntegrator | None = None,
    azimuth_range: tuple[float, float] | None = None,
) -> BoolArray:
    """True outside the model's chi wedge, evaluated at this motor position.

    This is a pixel-centre mask, not fractional clipping at wedge boundaries.
    It is geometry dependent and must never be folded into a fixed pixel mask.
    Models without an azimuth_range attribute retain legacy all-chi behaviour.
    ``azimuth_range`` overrides the model's wedge (e.g. for a sub-wedge).
    """
    limits = validate_azimuth_range(
        azimuth_range
        if azimuth_range is not None
        else getattr(model, "azimuth_range", None)
    )
    if limits is None:
        return np.zeros(model.shape, dtype=bool)
    if integrator is None:
        integrator = model.geometry.get_ai(float(angle))
    chi = np.rad2deg(integrator.center_array(model.shape, unit="chi_rad"))
    lower, upper = limits
    if abs(upper - lower) == 360:
        return ~np.isfinite(chi)
    width = (upper - lower) % 360
    offset = (chi - lower) % 360
    # Include endpoints despite radian/degree round-off, including at the seam.
    inside = (offset <= width + 1e-10) | (offset >= 360 - 1e-10)
    return ~np.isfinite(chi) | ~inside


class PhysicalModel:
    def __init__(
        self,
        geometry_config: Mapping[str, Any],
        scan: Scan,
        polarization: float = 0.95,
        density: float = CDTE_DENSITY_G_CM3,
        azimuth_range: ArrayLike | None = None,
    ) -> None:
        self.azimuth_range = validate_azimuth_range(azimuth_range)
        self.config = geometry_config
        self.geometry = _geometry_from_config(geometry_config)
        if not np.isclose(
            self.geometry.wavelength, scan.wavelength_m, rtol=1e-6, atol=0
        ):
            raise ValueError("Scan and geometry wavelengths do not match")
        if int(geometry_config["detector_config"]["orientation"]) != scan.orientation:
            raise ValueError("Scan and geometry detector orientations do not match")
        if not -1 <= polarization <= 1 or density <= 0:
            raise ValueError("Invalid polarization factor or sensor density")
        self.shape = scan.shape
        self.polarization = polarization
        self.density = density
        # sensor absorption at the photons' energy, the geometry's wavelength
        self.energy = beam_energy_kev(scan)
        self.thickness = scan.thickness_m
        self.material = scan.material
        self.mu = xraylib.CS_Total_CP(self.material, self.energy) * density
        self.transmission = float(np.exp(-self.mu * self.thickness * 100))
        self.efficiency = 1 - self.transmission
        if not 0 < self.transmission < 1:
            raise ValueError("Degenerate attenuation model")

    def arrays(
        self, angle: float
    ) -> tuple[AzimuthalIntegrator, FloatArray, FloatArray, FloatArray, float]:
        integrator = self.geometry.get_ai(float(angle))
        theta = integrator.center_array(self.shape, unit="2th_rad")
        wavelength = cast(float, integrator.wavelength)
        q_pixels = 4 * np.pi * np.sin(theta / 2) / (wavelength * 1e9)
        prefactor = float(integrator.pixel1 * integrator.pixel2 / integrator.dist**2)
        transmission = cast(
            FloatArray,
            integrator.calc_transmission(self.transmission, shape=self.shape),
        )
        absorption = transmission * self.efficiency
        solid_angle = cast(FloatArray, integrator.solidAngleArray(self.shape))
        polarization = cast(
            FloatArray, integrator.polarization(self.shape, factor=self.polarization)
        )
        norm = solid_angle * prefactor * polarization * absorption
        return integrator, q_pixels, norm, absorption, prefactor

    def vertical_check(self) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        for angle in (20, 40, 60):
            integrator = self.geometry.get_ai(angle)
            ray_z, ray_y, ray_x = integrator.calc_pos_zyx(
                d1=np.array([255.5]), d2=np.array([513.5])
            )
            fraction = float(abs(ray_y[0]) / np.hypot(ray_x[0], ray_y[0]))
            chi = integrator.center_array(self.shape, unit="chi_rad")
            rows.append(
                {
                    "angle_deg": angle,
                    "vertical_fraction": fraction,
                    "chi_deg": float(np.rad2deg(chi)[256, 514]),
                }
            )
            if fraction < 0.99:
                raise ValueError(
                    "Geometry is not predominantly vertical: "
                    "verify polarization convention before proceeding"
                )
        return rows


def integrate_frame(
    model: PhysicalModel,
    counts: ArrayLike,
    angle: float,
    monitor: float,
    mask: BoolArray,
    divisor: FloatArray | float,
    npt: int,
    radial_range: tuple[float, float],
    unit: str = "q_nm^-1",
    frame_gain: float = 1.0,
    saturation: float = 1e7,
    azimuth_range: tuple[float, float] | None = None,
) -> Integrate1dResult:
    integrator, q_pixels, norm, absorption, prefactor = model.arrays(angle)
    counts = np.asarray(counts, dtype=float)
    bad = (
        mask
        | azimuth_mask(model, angle, integrator, azimuth_range)
        | ~np.isfinite(counts)
        | (counts < 0)
        | (counts >= saturation)
    )
    if not np.any(~bad):
        raise ValueError("Frame has no unmasked pixels")
    if not np.isfinite(frame_gain) or frame_gain <= 0:
        raise ValueError("Invalid frame gain")
    return integrator.integrate1d(
        np.where(bad, 0, counts / divisor),
        npt,
        mask=bad,
        variance=np.where(bad, 0, counts / divisor**2),
        unit=unit,
        radial_range=radial_range,
        method=METHOD,
        normalization_factor=float(monitor) * prefactor * frame_gain,
        correctSolidAngle=True,
        polarization_factor=model.polarization,
        absorption=absorption,
    )


def constant_pattern_check(
    model: PhysicalModel,
    base_mask: BoolArray,
    q_range: tuple[float, float],
    npt: int,
) -> None:
    integrator, q_pixels, norm, absorption, prefactor = model.arrays(40)
    result = integrate_frame(
        model, 1e10 * norm, 40, 1, base_mask, np.ones(model.shape), npt, q_range
    )
    count = np.asarray(result.count)
    np.testing.assert_allclose(result.intensity[count > 0], 1e10, rtol=3e-6)


def build_cache(
    scan: Scan,
    model: PhysicalModel,
    base_mask: BoolArray,
    q_range: tuple[float, float] = (200, 400),
    npt: int = 800,
    saturation: float = 1e7,
) -> Cache:
    if not 0 < q_range[0] < q_range[1] or not 16 <= npt <= 65535:
        raise ValueError("Invalid fitting q range or bin count")
    cache: Cache = {}
    step = (q_range[1] - q_range[0]) / npt
    with h5py.File(scan.detector_path, "r") as file:
        for index, angle in enumerate(scan.angles):
            integrator, q_pixels, norm, absorption, prefactor = model.arrays(angle)
            counts = h5_dataset(file, scan.detector_dataset)[index]
            valid = (
                ~(base_mask | azimuth_mask(model, angle, integrator))
                & np.isfinite(counts)
                & (counts < saturation)
            )
            valid &= (q_pixels >= q_range[0]) & (q_pixels < q_range[1])
            if valid.any():
                pixels = np.flatnonzero(valid).astype(np.int32)
                cache[index] = {
                    "pixels": pixels,
                    "bins": np.minimum(
                        np.floor((q_pixels.ravel()[pixels] - q_range[0]) / step),
                        npt - 1,
                    ).astype(np.uint16),
                    "counts": counts.ravel()[pixels].astype(np.float32),
                    "log_norm": np.log(norm.ravel()[pixels] * scan.i0[index]).astype(
                        np.float32
                    ),
                }
    if len(cache) < 4:
        raise ValueError(
            "Too few contributing scan positions; "
            "choose a supported fitting range or denser scan"
        )
    return cache


class DetectorFitError(ValueError):
    """The detector-response fit could not describe the scan positions."""


# Healthy scans flag well under 1% of observed pixels as bad (at most ~0.6%,
# at 40 keV with the old +/-0.15 gain clip). A large bad fraction means the
# positions disagree, not that the detector is faulty.
MAX_BAD_PIXEL_FRACTION = 0.05


#: Counts a pooled profile window should hold (see _profile_log)
PROFILE_WINDOW_COUNTS = 25.0


def _profile_log(
    counts: FloatArray, expected: FloatArray, supported: BoolArray
) -> FloatArray:
    """The common log profile per Q bin as a ratio of sums, counts over the
    expected counts without the profile.

    Where a bin holds few counts, neighbouring supported bins are pooled
    (symmetrically, widening until the window holds PROFILE_WINDOW_COUNTS),
    so that sparse data give a smooth, unbiased profile instead of the
    log-of-small-counts bias. Bins without geometric support are interpolated.
    """
    npt = counts.size
    where = np.flatnonzero(supported)
    c, e = counts[where], expected[where]
    cum_c = np.concatenate(([0.0], np.cumsum(c)))
    cum_e = np.concatenate(([0.0], np.cumsum(e)))
    n = where.size
    ratio = np.full(n, np.nan)
    pending = np.ones(n, dtype=bool)
    half = 0
    while pending.any():
        k = np.flatnonzero(pending)
        lo = np.maximum(k - half, 0)
        hi = np.minimum(k + half + 1, n)
        window_c = cum_c[hi] - cum_c[lo]
        window_e = cum_e[hi] - cum_e[lo]
        done = (window_c >= PROFILE_WINDOW_COUNTS) | ((lo == 0) & (hi == n))
        ratio[k[done]] = (window_c[done] + 0.5) / window_e[done]
        pending[k[done]] = False
        half = max(1, 2 * half)
    log_ratio = np.log(ratio)
    return np.interp(np.arange(npt), where, log_ratio)


def count_z(
    counts: ArrayLike, predicted: ArrayLike, fractional_floor: float
) -> FloatArray:
    """Residual of counts against their predicted mean, for robust weights
    and outlier rejection.

    Uses the Anscombe transform 2*sqrt(N + 3/8), with the fractional floor
    adding the model's relative uncertainty. At high counts it equals the
    log-space residual over sqrt(1/predicted + floor**2). Below about one count
    it is compressed (its spread is under 1), so an empty pixel, or a single
    count, where the model expects a tiny fraction of a count is not mistaken
    for an outlier, as it is by a residual of log(N + 0.5).
    """
    counts = np.asarray(counts, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    anscombe = 2 * (np.sqrt(counts + 0.375) - np.sqrt(predicted + 0.375))
    return anscombe / np.sqrt(1 + predicted * fractional_floor**2)


def fit_response(
    cache: Cache,
    indices: ArrayLike,
    sensor_ids: IntArray,
    frame_count: int,
    npt: int = 800,
    iterations: int = 10,
    fit_frame_gains: bool = True,
    fractional_floor: float = 0.003,
    reject_z: float = 5.0,
    minimum_observations: int = 8,
    shrink_weight: float = 300.0,
    frame_prior_sigma: float = 0.01,
    pixel_gain_clip: float = 0.5,
    max_bad_pixel_fraction: float = MAX_BAD_PIXEL_FRACTION,
) -> Payload:
    """Fit per-pixel, per-sensor and per-frame log gains to cached observations.

    ``pixel_gain_clip`` bounds each pixel's fitted log gain. Pixels whose true
    response lies beyond the bound keep a large residual, are repeatedly rejected
    and end up flagged bad, so the bound must exceed the real pixel spread
    (about 6% sigma with heavy tails at 40 keV, where +-0.15 flagged ~3000 pixels).

    Raises :class:`DetectorFitError` when more than ``max_bad_pixel_fraction``
    of pixels with at least ``minimum_observations`` observations end up
    flagged bad.
    """
    indices = np.asarray(indices, dtype=int)
    if len(indices) < 2 or any(int(index) not in cache for index in indices):
        raise ValueError("Invalid fit positions")
    if not np.isfinite(pixel_gain_clip) or pixel_gain_clip <= 0:
        raise ValueError("pixel_gain_clip must be finite and positive")
    if not 0 < max_bad_pixel_fraction <= 1:
        raise ValueError("max_bad_pixel_fraction must be in (0, 1]")
    shape = sensor_ids.shape
    sensors_flat = sensor_ids.ravel()
    pixel_log = np.zeros(sensor_ids.size)
    sensor_log = np.zeros(8)
    frame_log = np.zeros(frame_count)
    profile_counts, profile_expected = np.zeros(npt), np.zeros(npt)
    for index in indices:
        frame = cache[int(index)]
        profile_counts += np.bincount(
            frame["bins"], weights=frame["counts"], minlength=npt
        )
        profile_expected += np.bincount(
            frame["bins"], weights=np.exp(frame["log_norm"]), minlength=npt
        )
    supported = profile_expected > 0
    if supported.sum() < npt // 2:
        raise ValueError("Insufficient fitting-q support")
    profile_log = _profile_log(profile_counts, profile_expected, supported)
    history: list[dict[str, float]] = []
    for iteration in range(iterations):
        previous_pixel, previous_sensor, previous_frame = (
            pixel_log.copy(),
            sensor_log.copy(),
            frame_log.copy(),
        )
        weights_by_frame: dict[int, FloatArray] = {}
        count_weights_by_frame: dict[int, FloatArray] = {}
        profile_counts[:] = profile_expected[:] = 0
        for index in indices:
            index = int(index)
            frame = cache[index]
            pixels, bins = frame["pixels"], frame["bins"]
            sensors = sensors_flat[pixels]
            model = (
                profile_log[bins]
                + pixel_log[pixels]
                + sensor_log[sensors]
                + frame_log[index]
            )
            predicted = np.exp(np.clip(model + frame["log_norm"], -10, 30))
            scale = np.sqrt(1 / np.maximum(predicted, 1) + fractional_floor**2)
            z = count_z(frame["counts"], predicted, fractional_floor)
            robust = np.minimum(1, 2 / np.maximum(np.abs(z), 1e-12))
            if iteration >= 2:
                robust[np.abs(z) > reject_z] = 0
            weights = robust / scale**2
            weights_by_frame[index] = weights
            # For the gain updates: per-count weights, capped by the floor
            count_weights_by_frame[index] = robust / (
                1 + predicted * fractional_floor**2
            )
            v = count_weights_by_frame[index]
            profile_counts += np.bincount(
                bins, weights=v * frame["counts"], minlength=npt
            )
            profile_expected += np.bincount(
                bins,
                weights=v
                * np.exp(
                    np.clip(
                        frame["log_norm"]
                        + pixel_log[pixels]
                        + sensor_log[sensors]
                        + frame_log[index],
                        -30,
                        30,
                    )
                ),
                minlength=npt,
            )
        supported = profile_expected > 0
        profile_log = _profile_log(profile_counts, profile_expected, supported)
        # Pixel gains as a ratio of sums, log((sum vN + s) / (sum v lambda + s)),
        # with lambda the model without the pixel term and s = shrink_weight
        # pseudo-counts. It equals the log-space weighted mean to first order
        # at high counts, but stays unbiased at low counts, where the mean of
        # log(N + 0.5) does not follow the expected rate and would leave a
        # spurious, normalisation-shaped gain pattern; and it shrinks a pixel
        # towards gain 1 in proportion to the counts it actually collected.
        pixel_counts, pixel_expected = (
            np.zeros(sensor_ids.size),
            np.zeros(sensor_ids.size),
        )
        pixel_weight = np.zeros(sensor_ids.size)
        observations = np.zeros(sensor_ids.size, dtype=np.uint32)
        for index in indices:
            index = int(index)
            frame = cache[index]
            pixels, bins = frame["pixels"], frame["bins"]
            weights = weights_by_frame[index]
            v = count_weights_by_frame[index]
            expected = np.exp(
                np.clip(
                    frame["log_norm"]
                    + profile_log[bins]
                    + sensor_log[sensors_flat[pixels]]
                    + frame_log[index],
                    -30,
                    30,
                )
            )
            pixel_counts += np.bincount(
                pixels, weights=v * frame["counts"], minlength=sensor_ids.size
            )
            pixel_expected += np.bincount(
                pixels, weights=v * expected, minlength=sensor_ids.size
            )
            pixel_weight[pixels] += weights
            observations[pixels] += weights > 0
        usable = observations >= minimum_observations
        pixel_log[:] = 0
        pixel_log[usable] = np.clip(
            np.log(
                (pixel_counts[usable] + shrink_weight)
                / (pixel_expected[usable] + shrink_weight)
            ),
            -pixel_gain_clip,
            pixel_gain_clip,
        )
        for sensor_index in range(8):
            selected = usable & (sensors_flat == sensor_index)
            if not selected.any():
                raise ValueError(
                    f"Sensor {sensor_index + 1} has too few repeated pixel "
                    "observations; lower minimum_observations only with "
                    "justification or use a denser scan"
                )
            offset = np.average(pixel_log[selected], weights=pixel_weight[selected])
            pixel_log[selected] -= offset
            sensor_log[sensor_index] += offset
        sensor_counts, sensor_expected = np.zeros(8), np.zeros(8)
        for index in indices:
            index = int(index)
            frame = cache[index]
            pixels, bins = frame["pixels"], frame["bins"]
            v = count_weights_by_frame[index]
            expected = np.exp(
                np.clip(
                    frame["log_norm"]
                    + profile_log[bins]
                    + pixel_log[pixels]
                    + frame_log[index],
                    -30,
                    30,
                )
            )
            sensor_counts += np.bincount(
                sensors_flat[pixels], weights=v * frame["counts"], minlength=8
            )
            sensor_expected += np.bincount(
                sensors_flat[pixels], weights=v * expected, minlength=8
            )
        prior = 1 / 0.05**2  # pseudo-counts: sensor gains within a few %
        sensor_log = np.clip(
            np.log((sensor_counts + prior) / (sensor_expected + prior)), -0.10, 0.10
        )
        offset = sensor_log.mean()
        sensor_log -= offset
        profile_log += offset
        if fit_frame_gains:
            for index in indices:
                index = int(index)
                frame = cache[index]
                pixels, bins = frame["pixels"], frame["bins"]
                v = count_weights_by_frame[index]
                expected = np.exp(
                    np.clip(
                        frame["log_norm"]
                        + profile_log[bins]
                        + pixel_log[pixels]
                        + sensor_log[sensors_flat[pixels]],
                        -30,
                        30,
                    )
                )
                prior = 1 / frame_prior_sigma**2  # pseudo-counts
                frame_log[index] = np.clip(
                    np.log(
                        (np.sum(v * frame["counts"]) + prior)
                        / (np.sum(v * expected) + prior)
                    ),
                    -0.05,
                    0.05,
                )
            offset = frame_log[indices].mean()
            frame_log[indices] -= offset
            profile_log += offset
        rejected = sum(
            np.count_nonzero(weights == 0) for weights in weights_by_frame.values()
        )
        total = sum(len(weights) for weights in weights_by_frame.values())
        change = max(
            np.max(np.abs(pixel_log - previous_pixel)),
            np.max(np.abs(sensor_log - previous_sensor)),
            np.max(np.abs(frame_log - previous_frame)),
        )
        history.append(
            {
                "iteration": iteration + 1,
                "rejected_percent": 100 * rejected / total,
                "max_log_gain_change": float(change),
            }
        )
        print(history[-1])
    rejected = np.zeros(sensor_ids.size, dtype=np.uint32)
    observed_count = np.zeros(sensor_ids.size, dtype=np.uint32)
    for index in indices:
        frame = cache[int(index)]
        pixels, bins = frame["pixels"], frame["bins"]
        model = (
            profile_log[bins]
            + pixel_log[pixels]
            + sensor_log[sensors_flat[pixels]]
            + frame_log[index]
        )
        predicted = np.exp(np.clip(model + frame["log_norm"], -10, 30))
        z = count_z(frame["counts"], predicted, fractional_floor)
        rejected[pixels] += np.abs(z) > reject_z
        observed_count[pixels] += 1
    fraction = np.divide(
        rejected,
        observed_count,
        out=np.zeros(sensor_ids.size),
        where=observed_count > 0,
    )
    bad_pixels = (
        (observed_count >= minimum_observations) & (rejected >= 3) & (fraction >= 0.2)
    )
    eligible = int(np.count_nonzero(observed_count >= minimum_observations))
    bad_count = int(np.count_nonzero(bad_pixels))
    if eligible and bad_count / eligible > max_bad_pixel_fraction:
        last_rejected = history[-1]["rejected_percent"] if history else 0.0
        raise DetectorFitError(
            f"Detector fit flagged {bad_count} of {eligible} observed pixels "
            f"({100 * bad_count / eligible:.1f}%) as bad, more than "
            f"{100 * max_bad_pixel_fraction:g}%; the final iteration rejected "
            f"{last_rejected:.1f}% of observations. The scan "
            "positions do not share one diffraction pattern, usually because "
            "the sample or beam changed during the scan (see any repeat-frame "
            "warning). Check the sample and re-measure; "
            "--max-bad-pixel-fraction 1 disables this check."
        )
    sensor_map = np.ones(shape)
    for index in range(8):
        sensor_map[sensor_ids == index] = np.exp(sensor_log[index])
    pixel_map = np.exp(pixel_log).reshape(shape)
    divisor = pixel_map * sensor_map
    return {
        "pixel_divisor": pixel_map,
        "sensor_divisor": sensor_map,
        "sensor_gains": np.exp(sensor_log),
        "combined_divisor": divisor,
        "bad_pixel_mask": bad_pixels.reshape(shape),
        "frame_gains": np.exp(frame_log),
        "profile_log": profile_log,
        "observations": observed_count.reshape(shape),
        "outlier_fraction": fraction.reshape(shape),
        "history": history,
        "fit_indices": indices,
        "supported_q_bins": supported,
        "fit_frame_gains": fit_frame_gains,
    }


def merge_results(results: Mapping[int, Integrate1dResult]) -> Payload:
    if not results:
        raise ValueError("No integrations to merge")
    axis = next(iter(results.values())).radial.copy()
    totals = np.zeros((4, len(axis)))
    for result in results.values():
        np.testing.assert_allclose(result.radial, axis)
        for field_index, field in enumerate(
            ("sum_signal", "sum_normalization", "sum_variance", "count")
        ):
            values = np.asarray(getattr(result, field), dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Nonfinite integration accumulator: {field}")
            totals[field_index] += values
    supported = totals[1] > 0
    intensity = np.divide(
        totals[0], totals[1], out=np.full(len(axis), np.nan), where=supported
    )
    sigma = np.divide(
        np.sqrt(totals[2]), totals[1], out=np.full(len(axis), np.nan), where=supported
    )
    return {
        "axis": axis,
        "intensity": intensity,
        "sigma": sigma,
        "accumulators": totals,
    }


def overlap_summary(results: Mapping[int, Integrate1dResult]) -> dict[str, float]:
    centered: list[float] = []
    absolute: list[float] = []
    indices = sorted(results)
    for left_index, right_index in zip(indices[:-1], indices[1:], strict=True):
        left, right = results[left_index], results[right_index]
        valid = (
            (np.asarray(left.count) >= 100)
            & (np.asarray(right.count) >= 100)
            & (left.intensity > 0)
            & (right.intensity > 0)
        )
        if valid.sum() >= 20:
            ratio = np.log(left.intensity[valid] / right.intensity[valid])
            centered.append(np.sqrt(np.mean((ratio - np.median(ratio)) ** 2)))
            absolute.append(np.sqrt(np.mean(ratio**2)))
    if not centered:
        raise ValueError("Too few overlapping bins for validation")
    return {
        "centered_overlap_percent": float(100 * np.median(centered)),
        "absolute_overlap_percent": float(100 * np.median(absolute)),
    }


def _position_accumulators(group: Mapping[str, Any]) -> FloatArray:
    """Validate the common axis and four-field position accumulator layout."""
    try:
        frames = np.asarray(group["per_frame"], dtype=float)
        axis = np.asarray(group["axis"], dtype=float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("group requires numeric per_frame and axis arrays") from error
    if (
        frames.ndim != 3
        or frames.shape[1] != 4
        or frames.shape[0] == 0
        or frames.shape[2] == 0
    ):
        raise ValueError(
            "per_frame must have shape (positions, 4, bins), "
            "with nonempty positions/bins"
        )
    if axis.shape != (frames.shape[2],) or not np.all(np.isfinite(axis)):
        raise ValueError("axis must be finite and match per_frame bins")
    return frames


#: Prior on each position's log intensity scale (refine_position_scales)
POSITION_PRIOR_SIGMA = 0.05


def refine_position_scales(
    group: Mapping[str, Any],
    *,
    minimum_pixel_weight: float = 100,
    minimum_overlap_bins: int = 20,
    fractional_floor: float = 0.003,
    prior_sigma: float | None = POSITION_PRIOR_SIGMA,
) -> Payload:
    """Fit one positive intensity divisor per position from same-bin overlaps.

    ``group`` is a process_scan merged_2theta payload, integrated with UNITY
    frame gains. This is a required caller precondition: a group alone does
    not carry the processed-level gain provenance. No merged intensity, fit
    range restriction, smoothing, bounds or Q-dependent fit is used.

    Each pair contributes one edge, the log ratio of the two positions'
    intensities summed over their shared bins with common weights
    w = 1/(1/N_i + 1/N_j) (N the normalisation accumulators):
    delta_ij = log(sum w I_i / sum w I_j). It is exact for a pure scale
    difference, and unlike a mean of log ratios it stays unbiased when bins
    hold only a few counts (empty bins are kept). Its variance is
    var(sum w I_i)/(sum w I_i)**2 + the same for j + fractional_floor**2 /
    n_bins, with var(I) = V/N**2 from the variance accumulators.
    Negative/nonfinite variances, nonpositive normalizations and insufficient
    pixel weights are excluded per sample; pairs whose shared bins hold no
    signal give no edge.

    ``prior_sigma`` adds a weak prior, log(g) = 0 with that standard
    deviation, to every position: negligible against strong overlaps, it
    damps the random walk of noisy edges along a weak scan and holds positions
    without usable overlaps at 1, so a weak scan degrades towards unit gains
    instead of failing (vaxadium plan decision 11). Disconnected positions
    are then reported in ``components``, not raised. ``None`` removes the
    prior: every position must then belong to one connected overlap graph
    (at least two positions), otherwise ValueError is raised.

    Weighted graph least squares solves log(g_i)-log(g_j)=delta_ij, with
    equal-position mean log(g)=0, so I_i/g_i is on a common scale. Edges share
    observations and bins can be correlated: weights and residual RMS are
    descriptive, NOT calibrated standard errors or independent validation.
    Edge deltas, residuals and RMS diagnostics are in natural-log units;
    n_pair_bins counts bin uses across pairs, not independent observations.
    """
    for name, value in (
        ("minimum_pixel_weight", minimum_pixel_weight),
        ("fractional_floor", fractional_floor),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    if (
        isinstance(minimum_overlap_bins, (bool, np.bool_))
        or not isinstance(minimum_overlap_bins, (int, np.integer))
        or minimum_overlap_bins < 1
    ):
        raise ValueError("minimum_overlap_bins must be a positive integer")
    if prior_sigma is not None and (not np.isfinite(prior_sigma) or prior_sigma <= 0):
        raise ValueError("prior_sigma must be None or finite and positive")
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        floor_variance = np.square(float(fractional_floor))
        inverse_floor = np.divide(1.0, floor_variance)
    if (
        not np.isfinite(floor_variance)
        or floor_variance <= 0
        or not np.isfinite(inverse_floor)
    ):
        raise ValueError("fractional_floor squared must have a finite positive inverse")

    frames = _position_accumulators(group)
    n_positions = frames.shape[0]
    if n_positions < 2:
        raise ValueError("Overlap refinement requires at least two connected positions")
    signal, normalization, variance, count = (frames[:, index] for index in range(4))
    valid = (
        np.all(np.isfinite(frames), axis=1)
        & (signal >= 0)
        & (normalization > 0)
        & (variance >= 0)
        & (count >= minimum_pixel_weight)
    )
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        intensity = np.where(valid, signal / normalization, 0.0)
        intensity_variance = np.where(valid, variance / normalization**2, 0.0)
    edges: list[dict[str, Any]] = []
    neighbors: list[set[int]] = [set() for _ in range(n_positions)]
    for i in range(n_positions):
        for j in range(i + 1, n_positions):
            selected = valid[i] & valid[j]
            n_bins = int(selected.sum())
            if n_bins < minimum_overlap_bins:
                continue
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                w = 1.0 / (
                    1.0 / normalization[i, selected] + 1.0 / normalization[j, selected]
                )
                sum_i = float(np.dot(w, intensity[i, selected]))
                sum_j = float(np.dot(w, intensity[j, selected]))
                if not (sum_i > 0 and sum_j > 0):
                    continue  # no signal shared: no information
                log_variance = (
                    float(np.dot(w**2, intensity_variance[i, selected])) / sum_i**2
                    + float(np.dot(w**2, intensity_variance[j, selected])) / sum_j**2
                    + floor_variance / n_bins
                )
                weight = 1.0 / log_variance
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("Nonfinite total overlap edge weight")
            delta = float(np.log(sum_i / sum_j))
            edges.append(
                {"i": i, "j": j, "n_bins": n_bins, "delta": delta, "weight": weight}
            )
            neighbors[i].add(j)
            neighbors[j].add(i)

    components: list[list[int]] = []
    unseen = set(range(n_positions))
    while unseen:
        pending = [min(unseen)]
        unseen.remove(pending[0])
        component: list[int] = []
        while pending:
            position = pending.pop()
            component.append(position)
            discovered = neighbors[position] & unseen
            unseen.difference_update(discovered)
            pending.extend(sorted(discovered))
        components.append(sorted(component))
    if len(components) != 1 and prior_sigma is None:
        unsupported = [i for i in range(n_positions) if not neighbors[i]]
        raise ValueError(
            f"Disconnected overlap graph: components={components}; "
            f"unsupported positions={unsupported}"
        )

    design = np.zeros((len(edges), n_positions))
    for row, edge in enumerate(edges):
        design[row, edge["i"]] = 1.0
        design[row, edge["j"]] = -1.0
    weights = np.array([edge["weight"] for edge in edges], dtype=float)
    delta = np.array([edge["delta"] for edge in edges], dtype=float)
    if prior_sigma is None:
        root_weight = np.sqrt(weights / weights.max())
        # Anchor the last position for the solve, then impose the gauge.
        solution, _, rank, _ = np.linalg.lstsq(
            design[:, :-1] * root_weight[:, None], delta * root_weight, rcond=None
        )
        if rank != n_positions - 1:
            raise ValueError("Overlap graph is numerically rank deficient")
        log_gains = np.r_[solution, 0.0]
    else:
        # Every position also observes log(g) = 0 with weight 1/prior_sigma**2
        prior_weight = 1.0 / prior_sigma**2
        scale = max(float(weights.max(initial=0.0)), prior_weight)
        rows = np.vstack((design, np.eye(n_positions)))
        root_weight = np.sqrt(
            np.r_[weights, np.full(n_positions, prior_weight)] / scale
        )
        log_gains, *_ = np.linalg.lstsq(
            rows * root_weight[:, None],
            np.r_[delta, np.zeros(n_positions)] * root_weight,
            rcond=None,
        )
    log_gains -= log_gains.mean()
    with np.errstate(over="ignore", under="ignore"):
        gains = np.exp(log_gains)
    if not np.all(np.isfinite(gains) & (gains > 0)):
        raise ValueError("Overlap solution does not yield finite positive gains")
    residual = delta - design @ log_gains
    for edge, after in zip(edges, residual, strict=True):
        edge.update({"residual_before": edge["delta"], "residual_after": float(after)})
    normalized_weights = weights / weights.sum() if edges else np.zeros(0, dtype=float)
    return {
        "frame_gains": gains,
        "edges": edges,
        "components": components,
        "n_components": len(components),
        "n_positions": n_positions,
        "n_edges": len(edges),
        "position_valid_bins": valid.sum(axis=1).tolist(),
        "position_edge_counts": [len(adjacent) for adjacent in neighbors],
        "n_pair_bins": sum(edge["n_bins"] for edge in edges),
        "edge_rms_before": float(np.sqrt(np.mean(delta**2))) if edges else 0.0,
        "edge_rms_after": float(np.sqrt(np.mean(residual**2))) if edges else 0.0,
        "weighted_edge_rms_before": float(
            np.sqrt(np.dot(normalized_weights, delta**2))
        ),
        "weighted_edge_rms_after": float(
            np.sqrt(np.dot(normalized_weights, residual**2))
        ),
        "settings": {
            "minimum_pixel_weight": float(minimum_pixel_weight),
            "minimum_overlap_bins": int(minimum_overlap_bins),
            "fractional_floor": float(fractional_floor),
            "prior_sigma": None if prior_sigma is None else float(prior_sigma),
        },
        "gauge": "equal-position mean log(frame_gains) = 0",
        "uncertainty": "Correlated overlap edges; no calibrated scale standard errors",
    }


def apply_position_scales(processed: Mapping[str, Any], gains: ArrayLike) -> Payload:
    """Return a new processed payload with normalization multiplied by gains.

    The original processed frame_gains must be exactly unity, not merely close.
    Signal, variance and pixel count are unchanged in every group, including
    merged_q and merged_2theta. Recompute merged I=S/N and sigma=sqrt(V)/N;
    sigma is conditional on the fitted scales and EXCLUDES their uncertainty.
    Preserve other metadata (including masks, axes and fit-range flags).
    Remove top-level/group 'results': underlying pyFAI objects would be stale.
    Input arrays/dictionaries are never written to; unchanged metadata may be
    shared with the returned payload.
    """
    try:
        gains = np.asarray(gains, dtype=float)
        original_gains = np.asarray(processed["frame_gains"], dtype=float)
        groups = processed["groups"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "processed requires groups and unity frame_gains; gains must be numeric"
        ) from error
    if (
        gains.ndim != 1
        or gains.size == 0
        or not np.all(np.isfinite(gains) & (gains > 0))
    ):
        raise ValueError("gains must be a nonempty finite positive 1D array")
    if original_gains.shape != gains.shape or not np.all(original_gains == 1.0):
        raise ValueError(
            "Original frame_gains must be exactly unity and match gains length "
            "(no double application)"
        )
    if not isinstance(groups, dict) or not groups:
        raise ValueError("processed groups must be a nonempty dict")
    updated_groups: dict[str, Payload] = {}
    for name, group in groups.items():
        frames = _position_accumulators(group)
        if frames.shape[0] != gains.size:
            raise ValueError(f"{name}: position count must match gains length")
        if not np.all(np.isfinite(frames)) or np.any(frames[:, 1:] < 0):
            raise ValueError(
                f"{name}: accumulators must be finite with nonnegative "
                "normalization, variance and count"
            )
        scaled = frames.copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled[:, 1] *= gains[:, None]
            totals = scaled.sum(axis=0)
        if (
            not np.all(np.isfinite(totals))
            or not np.all(np.isfinite(scaled))
            or np.any((frames[:, 1] > 0) & (scaled[:, 1] <= 0))
        ):
            raise ValueError(
                f"{name}: scaled normalization/accumulators overflow or underflow"
            )
        supported = totals[1] > 0
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            intensity = np.divide(
                totals[0],
                totals[1],
                out=np.full(totals.shape[1], np.nan),
                where=supported,
            )
            sigma = np.divide(
                np.sqrt(totals[2]),
                totals[1],
                out=np.full(totals.shape[1], np.nan),
                where=supported,
            )
        if not np.all(
            np.isfinite(intensity[supported]) & np.isfinite(sigma[supported])
        ):
            raise ValueError(
                f"{name}: scaled intensity/sigma must be finite in supported bins"
            )
        updated_groups[name] = {
            key: value for key, value in group.items() if key != "results"
        }
        updated_groups[name].update(
            per_frame=scaled, accumulators=totals, intensity=intensity, sigma=sigma
        )
    updated = {key: value for key, value in processed.items() if key != "results"}
    updated.update(groups=updated_groups, frame_gains=gains.copy())
    return updated


def validate_response(
    scan: Scan,
    model: PhysicalModel,
    cache: Cache,
    fit: Mapping[str, Any],
    test_indices: Iterable[int | np.integer[Any]],
    base_mask: BoolArray,
    q_range: tuple[float, float],
    npt: int,
    saturation: float = 1e7,
    *,
    validate_frame_gains: bool = True,
) -> Payload:
    """Compare responses, optionally inferring frame gains from lower-Q pixels.

    Disabling frame-gain validation removes the lower-Q support requirement
    and gain-corrected result; frame rows report unity gains. Higher-Q scoring
    uses the same cutoff and support requirements in either mode.
    """
    results: dict[str, dict[int, Integrate1dResult]] = {
        "physical_only": {},
        "detector_only": {},
    }
    if validate_frame_gains:
        results["lower_q_frame_gain"] = {}
    high_q_scores: dict[str, list[float]] = {label: [] for label in results}
    frame_rows: list[dict[str, Any]] = []
    step = (q_range[1] - q_range[0]) / npt
    with h5py.File(scan.detector_path, "r") as file:
        for index in test_indices:
            index = int(index)
            frame = cache[index]
            bins = frame["bins"]
            cutoff = int(np.quantile(np.unique(bins), 0.4))
            inferred_gain = 1.0
            variants: list[tuple[str, FloatArray, float]] = [
                ("physical_only", np.ones(scan.shape), 1.0),
                ("detector_only", fit["combined_divisor"], 1.0),
            ]
            if validate_frame_gains:
                pixels = frame["pixels"]
                log_gain = np.log(fit["combined_divisor"].ravel()[pixels])
                residual = (
                    np.log(frame["counts"] + 0.5)
                    - frame["log_norm"]
                    - fit["profile_log"][bins]
                    - log_gain
                )
                selected = (bins <= cutoff) & ~fit["bad_pixel_mask"].ravel()[pixels]
                if selected.sum() < 100:
                    raise ValueError(
                        "Too few lower-q pixels for independent frame-gain validation"
                    )
                inferred_gain = float(
                    np.exp(np.clip(np.median(residual[selected]), -0.05, 0.05))
                )
                variants.append(
                    ("lower_q_frame_gain", fit["combined_divisor"], inferred_gain)
                )
            counts = h5_dataset(file, scan.detector_dataset)[index]
            for label, divisor, gain in variants:
                result = integrate_frame(
                    model,
                    counts,
                    scan.angles[index],
                    scan.i0[index],
                    base_mask | fit["bad_pixel_mask"],
                    divisor,
                    npt,
                    q_range,
                    frame_gain=gain,
                    saturation=saturation,
                )
                results[label][index] = result
                high = (
                    (np.arange(npt) > cutoff + 2)
                    & (np.asarray(result.count) >= 100)
                    & (result.intensity > 0)
                    & fit["supported_q_bins"]
                )
                if not high.any():
                    raise ValueError("No supported higher-q bins for frame validation")
                ratio = np.log(result.intensity[high]) - fit["profile_log"][high]
                high_q_scores[label].append(100 * np.sqrt(np.mean(ratio**2)))
            frame_rows.append(
                {
                    "index": index,
                    "angle_deg": float(scan.angles[index]),
                    "inferred_gain": inferred_gain,
                    "cutoff_q_nm": q_range[0] + (cutoff + 0.5) * step,
                }
            )
    summary = [
        {
            "label": label,
            **overlap_summary(values),
            "higher_q_rms_percent": float(np.median(high_q_scores[label])),
        }
        for label, values in results.items()
    ]
    return {"summary": summary, "frame_rows": frame_rows, "results": results}


def tag_nxdata(
    group: h5py.Group, signal_name: str, axes: Sequence[str], interpretation: str
) -> None:
    """Modern NeXus plot declarations plus legacy dataset tags for DAWN readers."""
    group.attrs["NX_class"] = "NXdata"
    group.attrs["signal"] = signal_name
    group.attrs["axes"] = np.asarray(axes, dtype=h5py.string_dtype("utf-8"))
    signal = group[signal_name]
    signal.attrs["signal"] = 1
    signal.attrs["axes"] = ":".join(axes)
    signal.attrs["interpretation"] = interpretation
    for dimension, name in enumerate(axes):
        group.attrs[f"{name}_indices"] = dimension
        group[name].attrs["axis"] = dimension + 1
        group[name].attrs["primary"] = 1


def _tag_calibration_plot(file: h5py.File) -> None:
    """Link an NXentry default view to existing corrections without copying data."""
    correction = h5_group(file, "corrections")
    for dimension, name, label in (
        (0, "detector_row", "Detector row (pixel index)"),
        (1, "detector_column", "Detector column (pixel index)"),
    ):
        if name not in correction:
            divisor = h5_dataset(correction, "combined_divisor")
            correction.create_dataset(name, data=np.arange(divisor.shape[dimension]))
        correction[name].attrs["units"] = "1"
        correction[name].attrs["long_name"] = label
    tag_nxdata(
        correction, "combined_divisor", ("detector_row", "detector_column"), "image"
    )
    correction["combined_divisor"].attrs["units"] = "1"
    correction["combined_divisor"].attrs["long_name"] = (
        "Combined pixel x sensor intensity divisor"
    )
    file.attrs["default"] = "entry"
    entry = file.require_group("entry")
    entry.attrs["NX_class"] = "NXentry"
    entry.attrs["default"] = "corrections"
    if "corrections" not in entry:
        entry["corrections"] = correction  # HDF5 hard link, not a second map.


def _tag_pattern_plot(file: h5py.File) -> None:
    """Select intensity versus scattering coordinate and label conditional sigma."""
    file.attrs["default"] = "entry"
    entry = h5_group(file, "entry")
    entry.attrs["NX_class"] = "NXentry"
    entry.attrs["default"] = "merged_2theta"
    for name in ("merged_2theta", "merged_q"):
        if name not in entry:
            continue
        group = h5_group(entry, name)
        q_angstrom = group.attrs.get("unit") == "q_A^-1"
        axis_name = (
            ("q_angstrom" if q_angstrom else "q_nm")
            if name == "merged_q"
            else "two_theta_deg"
        )
        tag_nxdata(group, "intensity", (axis_name,), "spectrum")
        q_unit = "angstrom^-1" if q_angstrom else "nm^-1"
        group[axis_name].attrs["units"] = q_unit if name == "merged_q" else "degrees"
        group[axis_name].attrs["long_name"] = (
            f"Q ({q_unit})" if name == "merged_q" else "Scattering 2theta (degrees)"
        )
        group["intensity"].attrs["long_name"] = "Normalized intensity (a.u.)"
        group["sigma"].attrs["long_name"] = "Conditional Poisson sigma (a.u.)"
        group["sigma"].attrs["uncertainty"] = UNCERTAINTY
        group["intensity"].attrs["uncertainties"] = "sigma"
        if "intensity_errors" not in group:
            group["intensity_errors"] = group["sigma"]


def save_calibration(
    path: str | Path,
    scan: Scan,
    model: PhysicalModel,
    fit: Mapping[str, Any],
    base_mask: BoolArray,
    sensor_ids: IntArray,
    fit_settings: Mapping[str, Any],
    validation: object,
) -> Path:
    # Persist the actual model selection even for callers other than the notebook.
    fit_settings = {
        **fit_settings,
        "azimuth_range_deg": validate_azimuth_range(
            getattr(model, "azimuth_range", None)
        ),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as file:
        file.attrs["schema"] = SCHEMA
        file.attrs["status"] = (
            "exploratory; validate on independent scans before production use"
        )
        file.attrs["source_scan"] = str(scan.path)
        file.attrs["pyfai_version"] = pyFAI.version
        file.attrs["fit_settings_json"] = json.dumps(fit_settings)
        file.create_dataset("geometry_json", data=json.dumps(model.config))
        physical = file.create_group("physical")
        for name, value in {
            "polarization_factor": model.polarization,
            "density_g_cm3": model.density,
            "energy_kev": model.energy,
            "sensor_thickness_m": model.thickness,
            "material": model.material,
            "orientation": scan.orientation,
            "wavelength_m": scan.wavelength_m,
            "linear_attenuation_cm_inverse": model.mu,
            "normal_transmission": model.transmission,
            "normal_efficiency": model.efficiency,
        }.items():
            physical.attrs[name] = value
        if scan.threshold_kev is not None:
            physical.attrs["threshold_kev"] = scan.threshold_kev
        physical.attrs["model"] = (
            "absolute solid angle, pyFAI polarization, xraylib planar "
            "Beer-Lambert CdTe absorption; not measured detector QE"
        )
        correction = file.create_group("corrections")
        for name in (
            "pixel_divisor",
            "sensor_divisor",
            "sensor_gains",
            "combined_divisor",
            "bad_pixel_mask",
            "observations",
            "outlier_fraction",
        ):
            correction.create_dataset(
                name, data=fit[name], compression="gzip", shuffle=True
            )
        correction.create_dataset("base_mask", data=base_mask, compression="gzip")
        correction.create_dataset("sensor_ids", data=sensor_ids, compression="gzip")
        correction.attrs["semantics"] = (
            "Divide raw counts by combined_divisor, raw variance by its square"
        )
        diagnostics = file.create_group("fit_diagnostics")
        diagnostics.attrs["history_json"] = json.dumps(fit["history"])
        diagnostics.create_dataset("frame_angles_deg", data=scan.angles)
        diagnostics.create_dataset("frame_i0", data=scan.i0)
        diagnostics.create_dataset("frame_gains", data=fit["frame_gains"])
        diagnostics.create_dataset("fit_indices", data=fit["fit_indices"])
        diagnostics.create_dataset("profile_log", data=fit["profile_log"])
        diagnostics.create_dataset("supported_q_bins", data=fit["supported_q_bins"])
        diagnostics.attrs["frame_gains_not_transferable"] = True
        diagnostics.attrs["validation_json"] = json.dumps(validation)
        _tag_calibration_plot(file)
    loaded = load_calibration(path)
    for name in (
        "combined_divisor",
        "pixel_divisor",
        "sensor_divisor",
        "bad_pixel_mask",
    ):
        np.testing.assert_array_equal(loaded[name], fit[name])
    return path.resolve()


def load_calibration(path: str | Path) -> Payload:
    path = Path(path).resolve()
    with h5py.File(path, "r") as file:
        if file.attrs.get("schema") != SCHEMA:
            raise ValueError(f"Unsupported calibration schema; expected {SCHEMA}")
        correction = h5_group(file, "corrections")
        diagnostics = h5_group(file, "fit_diagnostics")
        payload: Payload = {
            name: _array(correction, name)
            for name in (
                "combined_divisor",
                "pixel_divisor",
                "sensor_divisor",
                "sensor_gains",
                "bad_pixel_mask",
                "base_mask",
                "sensor_ids",
            )
        }
        payload.update(
            {
                "path": path,
                "geometry": json.loads(_text(h5_dataset(file, "geometry_json")[()])),
                "physical": dict(file["physical"].attrs),
                "fit_settings": json.loads(_text(file.attrs["fit_settings_json"])),
                "source_scan": _text(file.attrs["source_scan"]),
                "frame_angles": _array(diagnostics, "frame_angles_deg"),
                "frame_i0": _array(diagnostics, "frame_i0"),
                "frame_gains": _array(diagnostics, "frame_gains"),
            }
        )
    divisor = payload["combined_divisor"]
    if divisor.shape != (512, 1028) or not np.all(np.isfinite(divisor) & (divisor > 0)):
        raise ValueError("Invalid saved detector divisor")
    np.testing.assert_allclose(
        payload["pixel_divisor"] * payload["sensor_divisor"], divisor
    )
    return payload


def model_for_processing(scan: Scan, calibration: Mapping[str, Any]) -> PhysicalModel:
    physical = calibration["physical"]
    for name, actual in (
        ("energy_kev", beam_energy_kev(scan)),
        ("sensor_thickness_m", scan.thickness_m),
        ("wavelength_m", scan.wavelength_m),
    ):
        if not np.isclose(actual, physical[name], rtol=1e-6, atol=0):
            raise ValueError(
                f"Scan/calibration {name} mismatch; "
                "do not silently transfer this calibration"
            )
    if (
        scan.material != _text(physical["material"])
        or scan.orientation != physical["orientation"]
    ):
        raise ValueError("Scan/calibration material or detector orientation mismatch")
    model = PhysicalModel(
        calibration["geometry"],
        scan,
        float(physical["polarization_factor"]),
        float(physical["density_g_cm3"]),
        azimuth_range=calibration["fit_settings"].get("azimuth_range_deg"),
    )
    np.testing.assert_allclose(
        model.transmission, physical["normal_transmission"], rtol=1e-6
    )
    model.vertical_check()
    return model


def theta_range_for_scan(
    scan: Scan,
    model: PhysicalModel,
    mask: ArrayLike,
    theta_max: float | None = None,
) -> tuple[float, float]:
    """Return (0, maximum) 2theta degrees without reading detector counts.

    The automatic maximum uses finite, unmasked pyFAI pixel centres over all
    scan positions, including the model's per-position azimuth wedge, not
    pixel corners or count-dependent frame masks.
    """
    message = (
        "theta_max must be None or a finite number with 0 < theta_max <= 180 degrees"
    )
    if theta_max is not None:
        if not isinstance(theta_max, (int, float, np.integer, np.floating)):
            raise ValueError(message)
        upper = float(theta_max)
        if not np.isfinite(upper) or not 0 < upper <= 180:
            raise ValueError(message)
        return 0.0, upper
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != scan.shape:
        raise ValueError("Theta-range mask must match the detector shape")
    if np.all(mask):
        raise ValueError("Cannot determine theta range: no unmasked pixels")
    upper = -np.inf
    for angle in scan.angles:
        integrator = model.geometry.get_ai(float(angle))
        theta = np.rad2deg(integrator.center_array(scan.shape, unit="2th_rad"))
        valid = ~(mask | azimuth_mask(model, angle, integrator)) & np.isfinite(theta)
        if np.any(valid):
            upper = max(upper, float(theta[valid].max()))
    if not np.isfinite(upper) or not 0 < upper <= 180:
        raise ValueError(
            "Cannot determine theta range: no finite, positive unmasked pyFAI maximum"
        )
    return 0.0, upper


def split_wedge(
    azimuth_range: ArrayLike | None,
) -> dict[str, tuple[float, float]] | None:
    """The two halves of a chi wedge centred on the vertical plane (chi = +/-90
    degrees), which are mirror images about it; None if there is no wedge or
    it is not centred there (then the halves are not equivalent)."""
    limits = validate_azimuth_range(azimuth_range)
    if limits is None:
        return None
    lower, upper = limits
    centre = 0.5 * (lower + upper)
    if not np.isclose(abs(centre), 90.0, atol=1e-6) or upper <= lower:
        return None
    return {"low": (lower, centre), "high": (centre, upper)}


def _merged_group(values: Mapping[int, Integrate1dResult]) -> Payload:
    return {
        **merge_results(values),
        "per_frame": np.array(
            [
                [
                    getattr(result, field)
                    for field in (
                        "sum_signal",
                        "sum_normalization",
                        "sum_variance",
                        "count",
                    )
                ]
                for result in values.values()
            ]
        ),
    }


def process_scan(
    scan: Scan,
    calibration: Mapping[str, Any],
    model: PhysicalModel,
    q_range: tuple[float, float] = (200, 400),
    q_npt: int = 800,
    theta_npt: int = 1000,
    apply_calibration_frame_gains: bool = False,
    allow_extrapolation: bool = True,
    saturation: float = 1e7,
    theta_range: tuple[float, float] | None = None,
    subwedges: bool = False,
) -> Payload:
    """Integrate with optional explicit (lower, upper) 2theta limits in degrees.

    None starts at zero and uses the maximum unmasked pyFAI pixel centre.
    Explicit (lower, upper) tuples remain supported for existing callers.
    With ``subwedges``, the two halves of a vertical chi wedge (split_wedge) are
    also integrated on the Q grid, into ``subwedges`` (kept out of ``groups``,
    so they never reach the pattern files).
    """
    theta_limits: tuple[float, float] | None = None
    if theta_range is not None:
        message = (
            "theta_range must be a finite (lower, upper) tuple "
            "with 0 <= lower < upper <= 180 degrees"
        )
        if not isinstance(theta_range, tuple) or len(theta_range) != 2:
            raise ValueError(message)
        try:
            limits = np.asarray(theta_range, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(message) from error
        if (
            limits.shape != (2,)
            or not np.all(np.isfinite(limits))
            or not 0 <= limits[0] < limits[1] <= 180
        ):
            raise ValueError(message)
        theta_limits = (float(limits[0]), float(limits[1]))
    fit_range = calibration["fit_settings"]["q_range"]
    if not allow_extrapolation:
        raise ValueError(
            "Full-range 2theta export extrapolates the fitted detector response; "
            "explicitly enable allow_extrapolation"
        )
    gains = np.ones(len(scan.angles))
    if apply_calibration_frame_gains:
        if str(scan.path) != calibration["source_scan"]:
            raise ValueError(
                "Calibration-frame gains may only be applied to the exact source scan"
            )
        np.testing.assert_array_equal(scan.angles, calibration["frame_angles"])
        np.testing.assert_array_equal(scan.i0, calibration["frame_i0"])
        gains = calibration["frame_gains"].copy()
    divisor = calibration["combined_divisor"]
    mask = (
        calibration["base_mask"].astype(bool)
        | calibration["bad_pixel_mask"].astype(bool)
        | scan.native_mask
    )
    if theta_limits is None:
        theta_limits = theta_range_for_scan(scan, model, mask)
    results: dict[str, dict[int, Integrate1dResult]] = {
        "merged_q": {},
        "merged_2theta": {},
    }
    halves = (
        split_wedge(getattr(model, "azimuth_range", None)) if subwedges else None
    ) or {}
    half_results: dict[str, dict[int, Integrate1dResult]] = {
        name: {} for name in halves
    }
    with h5py.File(scan.detector_path, "r") as file:
        for index, angle in enumerate(scan.angles):
            counts = h5_dataset(file, scan.detector_dataset)[index]
            for name, npt, radial_range, unit in (
                ("merged_q", q_npt, q_range, "q_nm^-1"),
                ("merged_2theta", theta_npt, theta_limits, "2th_deg"),
            ):
                results[name][index] = integrate_frame(
                    model,
                    counts,
                    angle,
                    scan.i0[index],
                    mask,
                    divisor,
                    npt,
                    radial_range,
                    unit,
                    gains[index],
                    saturation,
                )
            for name, wedge in halves.items():
                half_results[name][index] = integrate_frame(
                    model,
                    counts,
                    angle,
                    scan.i0[index],
                    mask,
                    divisor,
                    q_npt,
                    q_range,
                    "q_nm^-1",
                    gains[index],
                    saturation,
                    azimuth_range=wedge,
                )
    payload = {name: _merged_group(values) for name, values in results.items()}
    for name, group in payload.items():
        np.testing.assert_allclose(
            group["per_frame"].sum(axis=0), group["accumulators"]
        )
        q_values = (
            group["axis"]
            if name == "merged_q"
            else 4
            * np.pi
            * np.sin(np.deg2rad(group["axis"]) / 2)
            / (model.geometry.wavelength * 1e9)
        )
        group["within_fit_range"] = (q_values >= fit_range[0]) & (
            q_values <= fit_range[1]
        )
    return {
        "groups": payload,
        "subwedges": {
            name: {**_merged_group(values), "unit": "q_nm^-1", "wedge": halves[name]}
            for name, values in half_results.items()
        },
        "frame_gains": gains,
        "mask": mask,
        "saturation": saturation,
        "results": results,
        "azimuth_range_deg": validate_azimuth_range(
            getattr(model, "azimuth_range", None)
        ),
    }


def save_processed(
    path: str | Path,
    scan: Scan,
    calibration: Mapping[str, Any],
    model: PhysicalModel,
    processed: Mapping[str, Any],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as file:
        file.attrs["schema"] = "eiger_processed_v1"
        file.attrs["calibration_path"] = str(calibration["path"])
        file.attrs["source_scan"] = str(scan.path)
        file.attrs["uncertainty"] = UNCERTAINTY
        file.attrs["no_response_refinement"] = True
        entry = file.create_group("entry")
        entry.attrs["default"] = "merged_2theta"
        for name, payload in processed["groups"].items():
            group = entry.create_group(name)
            unit = payload.get("unit", "q_nm^-1" if name == "merged_q" else "2th_deg")
            axis_name = (
                ("q_angstrom" if unit == "q_A^-1" else "q_nm")
                if name == "merged_q"
                else "two_theta_deg"
            )
            group.attrs["unit"] = unit
            group.attrs["n_frames"] = len(scan.angles)
            group.attrs["reference_based_dynamic_rejection"] = False
            for key, values in (
                (axis_name, payload["axis"]),
                ("intensity", payload["intensity"]),
                ("sigma", payload["sigma"]),
                ("within_detector_fit_q_range", payload["within_fit_range"]),
                ("frame_accumulators", payload["per_frame"]),
            ):
                group.create_dataset(key, data=values, compression="gzip", shuffle=True)
            for index, field in enumerate(
                ("sum_signal", "sum_normalization", "sum_variance", "count")
            ):
                group.create_dataset(field, data=payload["accumulators"][index])
            group["frame_accumulators"].attrs["field_order"] = (
                "sum_signal,sum_normalization,sum_variance,count"
            )
            for key, values in (
                ("frame_angles_deg", scan.angles),
                ("frame_i0", scan.i0),
                ("frame_intensity_gains", processed["frame_gains"]),
                ("frame_effective_i0", scan.i0 * processed["frame_gains"]),
            ):
                group.create_dataset(key, data=values)
        correction = entry.create_group("calibration")
        correction.create_dataset(
            "geometry_json", data=json.dumps(calibration["geometry"])
        )
        for name in (
            "pixel_divisor",
            "sensor_divisor",
            "sensor_gains",
            "combined_divisor",
            "bad_pixel_mask",
        ):
            correction.create_dataset(name, data=calibration[name], compression="gzip")
        correction.create_dataset(
            "applied_fixed_mask", data=processed["mask"], compression="gzip"
        )
        correction.attrs["azimuth_range_deg_json"] = json.dumps(
            processed.get("azimuth_range_deg")
        )
        correction.attrs["azimuth_mask_convention"] = (
            "pyFAI chi degrees; inclusive pixel-centre wedge "
            "evaluated per motor position"
        )
        correction.attrs["source_calibration_scan"] = calibration["source_scan"]
        physical = entry.create_group("physical_corrections")
        for name, value in calibration["physical"].items():
            physical.attrs[name] = value
        physical.attrs["absolute_solid_angle"] = True
        entry.attrs["saturation_threshold"] = processed["saturation"]
        _tag_pattern_plot(file)
    with h5py.File(path, "r") as file:
        for name, payload in processed["groups"].items():
            group = h5_group(file, f"entry/{name}")
            intensity = _array(group, "intensity")
            sigma = _array(group, "sigma")
            np.testing.assert_allclose(intensity, payload["intensity"], equal_nan=True)
            np.testing.assert_allclose(sigma, payload["sigma"], equal_nan=True)
            totals = np.array(
                [
                    _array(group, field)
                    for field in (
                        "sum_signal",
                        "sum_normalization",
                        "sum_variance",
                        "count",
                    )
                ]
            )
            np.testing.assert_allclose(
                _array(group, "frame_accumulators").sum(axis=0), totals
            )
            valid = totals[1] > 0
            np.testing.assert_allclose(
                intensity[valid], totals[0, valid] / totals[1, valid]
            )
            np.testing.assert_allclose(
                sigma[valid], np.sqrt(totals[2, valid]) / totals[1, valid]
            )
            np.testing.assert_array_equal(
                _array(group, "frame_intensity_gains"), processed["frame_gains"]
            )
        np.testing.assert_array_equal(
            _array(file, "entry/calibration/combined_divisor"),
            calibration["combined_divisor"],
        )
    return path.resolve()

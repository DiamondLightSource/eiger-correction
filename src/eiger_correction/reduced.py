"""The reduced pattern contract: what PDF backends read.

eiger-correction's own ``pattern.h5`` / ``patterns.h5`` hold everything it
needs for its reports and notebooks. PDF backends (vaxadium, pdfgetx3, ...)
read ``reduced_pattern.h5`` instead: the same merged 2θ patterns in the
``i15-1-reduced-pattern`` layout, which also says what was already corrected
(``applied``) so that no backend corrects anything twice. The layout and its
reference reader/writer are ``i15_1_processing_configuration.reduced_pattern``
(``docs/reduced-pattern.md`` in that package).

Every processed data point is one entry, named by its label; a single sweep
is one entry, ``entry``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from i15_1_processing_configuration import reduced_pattern as contract

#: The file PDF backends read, next to pattern.h5 / patterns.h5
FILENAME = "reduced_pattern.h5"

#: The cross-section eiger-correction's sensor efficiency uses (xraylib
#: CS_Total_CP: total attenuation, Beer–Lambert at oblique incidence)
CROSS_SECTION = "total"


class ReducedPatternError(ValueError):
    """eiger-correction's output cannot be expressed in the contract."""


def wedge(azimuth_range_deg: tuple[float, float] | None) -> tuple[float, str]:
    """pyFAI χ range (deg) -> (φ_max, side) in the contract's lab terms.

    φ is the angle out of the vertical scattering plane. The wedge must be
    centred on the vertical plane (χ = ±90°); None, every azimuth, is the full
    ring. The sign of χ says up or down only for a given detector orientation;
    simulations folded about the vertical plane treat both alike.
    """
    if azimuth_range_deg is None:
        return 90.0, "both"
    lo, hi = (float(x) for x in azimuth_range_deg)
    centre = 0.5 * (lo + hi)
    if not np.isclose(abs(centre), 90.0, atol=1e-6):
        raise ReducedPatternError(
            f"the azimuth wedge χ {lo}–{hi}° is not centred on the vertical plane "
            "(χ = ±90°), so it has no φ_max; PDF backends cannot use it"
        )
    return 0.5 * (hi - lo), ("up" if centre > 0 else "down")


def patterns_from(path: str | Path, provenance: Mapping[str, Any]):
    """The contract patterns in a finished ``pattern.h5`` (one) or
    ``patterns.h5`` (one per processed data point)."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        groups = [
            (str(name), obj)
            for name, obj in f.items()
            if isinstance(obj, h5py.Group)
            and isinstance(obj.get("merged_2theta"), h5py.Group)
        ]
        if "entry" in dict(groups):
            entries = [("entry", dict(groups)["entry"])]  # pattern.h5
        else:  # patterns.h5: every processed data point
            entries = [
                (name, g)
                for name, g in groups
                if name != "summary" and _attr(g, "NX_class") == "NXentry"
            ]
        if not entries:
            raise ReducedPatternError(f"{path}: no merged patterns")
        return [_pattern(e, label, provenance) for label, e in entries]


def _pattern(e, label: str, provenance: Mapping[str, Any]):
    group = e["merged_2theta"]
    unit = _attr(group, "unit")
    if unit not in ("2th_deg", None):
        raise ReducedPatternError(f"{label}: merged_2theta unit {unit}")
    phys = e["physical_corrections"].attrs
    phi_max, side = wedge(
        json.loads(_attr(e["calibration"], "azimuth_range_deg_json") or "null")
    )
    point = e.get("data_point")
    setpoint = measured = None
    if point is not None:
        if "setpoint" in point:
            setpoint = (
                float(point["setpoint"][()]),
                _attr(point["setpoint"], "units") or "",
            )
        mean = point.attrs.get("measured_mean")
        if mean is not None and np.isfinite(mean):
            units = _attr(point["readings"], "units") if "readings" in point else None
            measured = (float(mean), units or "")
    return contract.ReducedPattern(
        two_theta=group["two_theta_deg"][()],
        intensity=group["intensity"][()],
        sigma=group["sigma"][()],
        wavelength=float(phys["wavelength_m"]) * 1e10,
        phi_max=phi_max,
        side=side,
        applied=contract.AppliedCorrections(
            polarization_factor=float(phys["polarization_factor"]),
            solid_angle=bool(phys.get("absolute_solid_angle", True)),
            monitor=True,  # every frame is normalised by I0
            detector_efficiency=contract.DetectorEfficiency(
                material=_attr(phys, "material") or "",
                thickness=float(phys["sensor_thickness_m"]) * 1000,
                density=float(phys["density_g_cm3"]),
                energy=float(phys["energy_kev"]),
                cross_section=CROSS_SECTION,
                threshold=(
                    float(phys["threshold_kev"]) if "threshold_kev" in phys else None
                ),
            ),
        ),
        provenance={k: str(v) for k, v in provenance.items()},
        label=label,
        setpoint=setpoint,
        measured=measured,
    )


def write(source: str | Path, target: str | Path, provenance: Mapping[str, Any]):
    """Write ``target`` (the contract) from a finished ``source``
    (pattern.h5 / patterns.h5), and read it back with the reference reader.
    Returns the number of patterns written."""
    patterns = patterns_from(source, provenance)
    contract.write(target, patterns)
    back = contract.read(target)
    if [p.label for p in back] != [p.label for p in patterns]:
        raise ReducedPatternError(f"{target}: entries did not read back")
    for a, b in zip(patterns, back, strict=True):
        if not np.array_equal(a.intensity, b.intensity, equal_nan=True):
            raise ReducedPatternError(
                f"{target}:{a.label}: intensity did not read back"
            )
    return len(patterns)


def _attr(obj, name: str):
    attrs = obj.attrs if hasattr(obj, "attrs") else obj
    value = attrs.get(name)
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value[()]
        return value.decode() if isinstance(value, bytes) else str(value)
    return str(value)

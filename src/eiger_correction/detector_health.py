"""Detector-health metrics from the stage-1 pixel fit, with energy-dependent warnings.

The fitted per-pixel log gain spread is a proxy for trapped charge in the CdTe
sensor (cleared by an HV bias reset). Warning levels come from the command line
or, when not given there, from a TOML table of energy bands (see
``data/detector_health.toml``).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

LARGE_GAIN_LOG = 0.15
"""|log gain| above which a pixel counts towards ``large_gain_pixels``."""

SCHEMA = 1
THRESHOLD_KEYS = ("max_pixel_gain_sigma", "max_large_gain_pixels")


def default_config_text() -> tuple[str, str]:
    resource = resources.files("eiger_correction") / "data" / "detector_health.toml"
    return resource.read_text(encoding="utf-8"), "packaged:detector_health.toml"


def _positive(value: object, name: str, integer: bool = False) -> float | int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def load_bands(path: str | Path | None = None) -> tuple[list[dict[str, Any]], str]:
    """Parse and validate the warning-level table; return (bands, source)."""
    if path is None:
        text, source = default_config_text()
    else:
        resolved = Path(path).resolve()
        text, source = resolved.read_text(encoding="utf-8"), str(resolved)
    try:
        config = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ValueError(
            f"Invalid detector-health TOML in {source}: {error}"
        ) from error
    if config.get("schema") != SCHEMA:
        raise ValueError(f"{source}: expected schema = {SCHEMA}")
    unknown = set(config) - {"schema", "band"}
    if unknown:
        raise ValueError(f"{source}: unknown top-level keys {sorted(unknown)}")
    raw_bands = config.get("band", [])
    if not isinstance(raw_bands, list):
        raise ValueError(f"{source}: [[band]] must be an array of tables")
    bands: list[dict[str, Any]] = []
    for number, band in enumerate(raw_bands, start=1):
        where = f"{source} band {number}"
        unknown = set(band) - {"name", "energy_kev", *THRESHOLD_KEYS}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        name = band.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: name must be a nonempty string")
        limits = band.get("energy_kev")
        if not isinstance(limits, list) or len(limits) != 2:
            raise ValueError(f"{where}: energy_kev must be [low, high]")
        low, high = (_positive(v, f"{where} energy_kev") for v in limits)
        if not low < high:
            raise ValueError(f"{where}: energy_kev must be increasing")
        entry: dict[str, Any] = {"name": name, "energy_kev": [low, high]}
        if "max_pixel_gain_sigma" in band:
            entry["max_pixel_gain_sigma"] = float(
                _positive(band["max_pixel_gain_sigma"], f"{where} max_pixel_gain_sigma")
            )
        if "max_large_gain_pixels" in band:
            entry["max_large_gain_pixels"] = int(
                _positive(
                    band["max_large_gain_pixels"],
                    f"{where} max_large_gain_pixels",
                    integer=True,
                )
            )
        bands.append(entry)
    ordered = sorted(bands, key=lambda b: b["energy_kev"][0])
    for before, after in zip(ordered, ordered[1:], strict=False):
        if after["energy_kev"][0] < before["energy_kev"][1]:
            raise ValueError(
                f"{source}: bands {before['name']!r} and {after['name']!r} overlap"
            )
    return bands, source


def resolve_thresholds(
    energy_kev: float,
    max_pixel_gain_sigma: float | None = None,
    max_large_gain_pixels: int | None = None,
    config: str | Path | None = None,
) -> dict[str, Any]:
    """Warning levels for this energy: command line first, then the config band."""
    bands, source = load_bands(config)
    band = next(
        (b for b in bands if b["energy_kev"][0] <= energy_kev < b["energy_kev"][1]),
        None,
    )
    result: dict[str, Any] = {
        "energy_kev": energy_kev,
        "config": source,
        "band": None if band is None else band["name"],
        "large_gain_log_level": LARGE_GAIN_LOG,
    }
    for key, cli_value in (
        ("max_pixel_gain_sigma", max_pixel_gain_sigma),
        ("max_large_gain_pixels", max_large_gain_pixels),
    ):
        if cli_value is not None:
            result[key], result[f"{key}_source"] = cli_value, "command line"
        elif band is not None and key in band:
            result[key], result[f"{key}_source"] = band[key], source
        else:
            result[key], result[f"{key}_source"] = None, None
    return result


def measure(fit: Mapping[str, Any], minimum_observations: int) -> dict[str, Any]:
    """Summarise the fitted pixel log gains over usable, non-bad pixels."""
    usable = (np.asarray(fit["observations"]) >= minimum_observations) & ~np.asarray(
        fit["bad_pixel_mask"], dtype=bool
    )
    log_gain = np.log(np.asarray(fit["pixel_divisor"], dtype=float))[usable]
    return {
        "usable_pixels": int(usable.sum()),
        "pixel_gain_sigma": float(log_gain.std()) if log_gain.size else float("nan"),
        "large_gain_pixels": int(np.count_nonzero(np.abs(log_gain) > LARGE_GAIN_LOG)),
    }


def assess(metrics: Mapping[str, Any], thresholds: Mapping[str, Any]) -> list[str]:
    """Return warning messages for metrics above their configured levels."""
    where = (
        f"{thresholds['band']} band"
        if thresholds.get("band")
        else f"{thresholds['energy_kev']:.2f} keV"
    )
    advice = "possible trapped charge; consider an HV bias reset."
    messages = []
    sigma_level = thresholds.get("max_pixel_gain_sigma")
    if sigma_level is not None and not metrics["pixel_gain_sigma"] <= sigma_level:
        messages.append(
            f"Detector health: pixel gain spread {metrics['pixel_gain_sigma']:.4f} "
            f"exceeds the {sigma_level:.4f} warning level ({where}); {advice}"
        )
    count_level = thresholds.get("max_large_gain_pixels")
    if count_level is not None and metrics["large_gain_pixels"] > count_level:
        messages.append(
            f"Detector health: {metrics['large_gain_pixels']} pixels need more than "
            f"±{LARGE_GAIN_LOG:g} log gain, above the {count_level} warning level "
            f"({where}); {advice}"
        )
    return messages


def status(metrics: Mapping[str, Any], thresholds: Mapping[str, Any]) -> str:
    if all(thresholds.get(key) is None for key in THRESHOLD_KEYS):
        return "no warning levels configured"
    return "warning" if assess(metrics, thresholds) else "ok"

"""Sub-wedge consistency: is the sample isotropic? (vaxadium plan §2.6)

A 1D pattern integrated over a χ wedge is only representative of the sample if
the scattering does not depend on azimuth. The two halves of a wedge centred
on the vertical plane are mirror images about it: the polarisation factor and
the attenuation of a horizontal capillary are the same in both. For an
isotropic sample they agree; texture or a spotty (coarse-grained) sample makes
them differ. This is checked here, upstream of any PDF backend, which cannot
see it in the 1D pattern.

The halves are compared in fixed Q bands. In each band: the relative
difference D = Σ(I_low − I_high) / Σ ½(I_low + I_high), its uncertainty from
the propagated σ, and the mean normalised residual χ²/N. A band is flagged
when |D| exceeds the limit *and* is significant (|D| > 5σ), so a weak scan
(e.g. an empty capillary) does not warn on noise alone.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

#: Width of the Q bands compared (Å⁻¹)
BAND_WIDTH = 2.0
#: How many standard deviations a difference must be to count
SIGNIFICANCE = 5.0


def compare(
    q: ArrayLike,
    low: ArrayLike,
    high: ArrayLike,
    sigma_low: ArrayLike,
    sigma_high: ArrayLike,
    max_asymmetry: float,
    band_width: float = BAND_WIDTH,
) -> dict[str, Any]:
    """The comparison of the two halves, for report.json, with a warning if
    any band differs by more than ``max_asymmetry`` (a fraction) and by more
    than SIGNIFICANCE standard deviations."""
    q, low, high = (np.asarray(x, dtype=float) for x in (q, low, high))
    sigma_low, sigma_high = (
        np.asarray(x, dtype=float) for x in (sigma_low, sigma_high)
    )
    both = (
        np.isfinite(low)
        & np.isfinite(high)
        & np.isfinite(sigma_low)
        & np.isfinite(sigma_high)
        & (sigma_low > 0)
        & (sigma_high > 0)
    )
    result: dict[str, Any] = {
        "band_width_angstrom_inverse": band_width,
        "max_asymmetry": max_asymmetry,
        "significance_sigma": SIGNIFICANCE,
        "bands": [],
        "flagged_bands": [],
        "warning": None,
    }
    if not both.any():
        result["warning"] = "the two halves of the azimuth wedge share no Q bins"
        return result
    start = np.floor(q[both].min() / band_width) * band_width
    edges = np.arange(start, q[both].max() + band_width, band_width)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        inside = both & (q >= lo) & (q < hi)
        if inside.sum() < 2:
            continue
        difference = low[inside] - high[inside]
        variance = sigma_low[inside] ** 2 + sigma_high[inside] ** 2
        mean = 0.5 * (low[inside] + high[inside]).sum()
        if mean <= 0:
            continue
        relative = float(difference.sum() / mean)
        sigma = float(np.sqrt(variance.sum()) / mean)
        band = {
            "q_min": float(lo),
            "q_max": float(hi),
            "bins": int(inside.sum()),
            "relative_difference": relative,
            "relative_difference_sigma": sigma,
            "chi2_per_bin": float(np.mean(difference**2 / variance)),
        }
        result["bands"].append(band)
        if abs(relative) > max_asymmetry and abs(relative) > SIGNIFICANCE * sigma:
            result["flagged_bands"].append(band)
    if result["bands"]:
        worst = max(result["bands"], key=lambda b: abs(b["relative_difference"]))
        result["max_relative_difference"] = worst["relative_difference"]
        result["max_relative_difference_q"] = [worst["q_min"], worst["q_max"]]
    flagged = result["flagged_bands"]
    if flagged:
        worst = max(flagged, key=lambda b: abs(b["relative_difference"]))
        result["warning"] = (
            f"the two halves of the azimuth wedge differ by up to "
            f"{100 * abs(worst['relative_difference']):.1f}% "
            f"(Q {worst['q_min']:g}-{worst['q_max']:g} A^-1, "
            f"{len(flagged)} of {len(result['bands'])} bands above "
            f"{100 * max_asymmetry:g}%): the sample may be textured or spotty, "
            "so a 1D pattern may not represent it"
        )
    return result

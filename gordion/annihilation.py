"""Capture--annihilation population evolution without evaporation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tdpy.numerics import has_masked_or_complex_values


@dataclass(frozen=True)
class AnnihilationHistory:
    """Captured population and annihilation rate at one elapsed time."""

    captured_particles: float
    annihilation_rate_per_second: float
    equilibrium_fraction: float
    equilibration_timescale_s: float


def evolve_capture_annihilation(
    capture_rate_per_second: float,
    annihilation_coefficient_per_second: float,
    age_s: float,
) -> AnnihilationHistory:
    """Solve constant capture and s-wave annihilation from an empty reservoir.

    The model solves ``dN/dt = C - C_A N^2`` with no evaporation. The effective
    coefficient ``C_A`` may encode a particle cross section and an assumed
    spatial distribution. Callers supply it as an input.
    """

    values = (capture_rate_per_second, annihilation_coefficient_per_second, age_s)
    if any(has_masked_or_complex_values(value) for value in values):
        raise ValueError("capture rate, annihilation coefficient, and age must be unmasked real values")
    if not np.isfinite(values).all() or min(values) < 0.0:
        raise ValueError(
            "capture rate, annihilation coefficient, and age must be finite and nonnegative"
        )
    if capture_rate_per_second == 0.0 or annihilation_coefficient_per_second == 0.0:
        with np.errstate(over='ignore', under='ignore'):
            captured_particles = float(capture_rate_per_second) * float(age_s)  # [particles]
        return AnnihilationHistory(captured_particles, 0.0, 0.0, float("inf"))

    capture_root = np.sqrt(capture_rate_per_second)
    annihilation_root = np.sqrt(annihilation_coefficient_per_second)
    with np.errstate(over='ignore', under='ignore'):
        equilibration_rate = capture_root * annihilation_root  # [s^-1]
        equilibration_timescale_s = 1.0 / equilibration_rate  # [s]
        scaled_age = age_s * equilibration_rate
        time_factor = np.tanh(scaled_age)
        if scaled_age < 1.0:
            ratio = 1.0 if scaled_age == 0.0 else time_factor / scaled_age
            captured_particles = ((capture_rate_per_second * age_s) * ratio if age_s <= 1.0
                                  else capture_rate_per_second * (age_s * ratio))
        else:
            captured_particles = (capture_root * time_factor) / annihilation_root
        equilibrium_fraction = float(time_factor * time_factor)
        annihilation_rate_per_second = (
            0.5 * capture_rate_per_second * time_factor * time_factor
        )  # [s^-1]
    return AnnihilationHistory(
        float(captured_particles),
        float(annihilation_rate_per_second),
        equilibrium_fraction,
        float(equilibration_timescale_s),
    )
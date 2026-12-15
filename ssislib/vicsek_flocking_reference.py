"""Closed-form Vicsek flocking limits: disorder, global-coupling order and neighbour count."""

import math
from typing import Any

from ssislib.vacuum_validation import _finite


def vicsek_order_limits(
    *,
    particle_count: int = 120,
    box_length_m: float = 4.0,
    interaction_radius_m: float = 1.0,
    noise_width_rad: float = 0.4,
) -> dict[str, Any]:
    """Return analytic order-parameter limits for N headings with uniform noise in [-eta/2, +eta/2].

    Disorder (independent uniform headings): phi_rms = 1/sqrt(N) exactly, phi_mean -> sqrt(pi)/(2 sqrt(N)).
    Global coupling (everyone sees everyone): each heading is the common direction plus the noise, so
    phi -> sinc = 2 sin(eta/2)/eta as N grows and phi_rms^2 = sinc^2 + (1 - sinc^2)/N for finite N.
    """
    if type(particle_count) is not int or particle_count <= 0:
        raise ValueError("particle_count must be a positive integer")
    box = _finite(box_length_m, "box_length_m", positive=True)
    radius = _finite(interaction_radius_m, "interaction_radius_m", positive=True)
    noise = _finite(noise_width_rad, "noise_width_rad", nonnegative=True)
    if noise > 2.0 * math.pi:
        raise ValueError("noise_width_rad is out of range")

    half = 0.5 * noise
    alignment = 1.0 if half < 1e-8 else math.sin(half) / half
    density = particle_count / (box * box)
    seen_area = min(math.pi * radius * radius, box * box)

    return {
        "disordered_rms_order_parameter": 1.0 / math.sqrt(particle_count),
        "disordered_mean_order_parameter": math.sqrt(math.pi) / (2.0 * math.sqrt(particle_count)),
        "global_order_parameter": alignment,
        "global_rms_order_parameter": math.sqrt(alignment * alignment + (1.0 - alignment * alignment) / particle_count),
        "number_density_m2": density,
        "mean_neighbour_count": 1.0 + (particle_count - 1) * seen_area / (box * box),
        "is_globally_coupled": radius >= box * math.sqrt(0.5),
    }

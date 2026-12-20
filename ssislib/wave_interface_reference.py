"""Normal-incidence wave-interface closed forms (stdlib only).

For characteristic impedances Z1 and Z2, a plane wave meeting a flat
boundary head-on has pressure coefficients

    R = (Z2 - Z1) / (Z2 + Z1)
    T = 2 Z2 / (Z2 + Z1) = 1 + R

and intensity coefficients

    tau = 4 Z1 Z2 / (Z1 + Z2)^2
    rho = R^2

with rho + tau = 1. tau is unchanged if the two media are swapped.
Equal impedances give R = 0, T = 1, tau = 1.

Z = density * sound_speed is the characteristic impedance of a fluid.
The same ratios apply to any two positive real impedances. This module
does not solve a cochlear filterbank, a duct resonance, or a 3D field.
Aoi owns the identity checks. No animation.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

__all__ = (
    "characteristic_impedance",
    "normal_incidence_interface",
    "wave_interface_facts",
)


def characteristic_impedance(density_kg_m3, sound_speed_mps) -> float:
    """Return Z = rho * c for a fluid."""
    density = _finite(density_kg_m3, "density_kg_m3", positive=True)
    speed = _finite(sound_speed_mps, "sound_speed_mps", positive=True)
    return density * speed


def normal_incidence_interface(impedance_1, impedance_2) -> dict[str, float]:
    """Return pressure and intensity coefficients at a flat normal-incidence boundary."""
    z1 = _finite(impedance_1, "impedance_1", positive=True)
    z2 = _finite(impedance_2, "impedance_2", positive=True)
    total = z1 + z2
    pressure_reflection = (z2 - z1) / total
    pressure_transmission = 2.0 * z2 / total
    intensity_reflection = pressure_reflection * pressure_reflection
    intensity_transmission = 4.0 * z1 * z2 / (total * total)
    return {
        "impedance_1": z1,
        "impedance_2": z2,
        "pressure_reflection": pressure_reflection,
        "pressure_transmission": pressure_transmission,
        "intensity_reflection": intensity_reflection,
        "intensity_transmission": intensity_transmission,
    }


def wave_interface_facts() -> dict[str, str | bool]:
    """Return labels for the normal-incidence interface closed forms."""
    return {
        "kind": "wave-interface",
        "pressure_reflection": "R = (Z2 - Z1) / (Z2 + Z1)",
        "pressure_transmission": "T = 2 Z2 / (Z2 + Z1)",
        "intensity_transmission": "tau = 4 Z1 Z2 / (Z1 + Z2)^2",
        "intensity_sum": "R^2 + tau = 1",
        "aoi_owns_identity_checks": True,
        "ssis_exposes_closed_form": True,
    }

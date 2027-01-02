"""Closed-form molecular point-group vibrations and 2D Bravais tight-binding dispersion (stdlib only).

Physics reference layer paired with:
- Aoi ``grouplib.characters`` (character table orthogonality and irrep decomposition)
- FluidFullSpeedSimulation ``fluidlib.lattice_wavepacket_sim`` (2D periodic square/triangular lattice walk)
- DRAgoWing ``dragolib.group_figures`` (1st Brillouin-zone curves and SVG presentation)
"""

from __future__ import annotations

import math

__all__ = (
    "molecular_normal_modes_reference",
    "bravais_2d_dispersion",
)

_SQRT3 = math.sqrt(3.0)


def _clean_float(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _check_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return _clean_float(out)


def _irrep_dim(label: str) -> int:
    if label.startswith("E"):
        return 2
    if label.startswith("T"):
        return 3
    return 1


_MOLECULES: dict[str, dict[str, object]] = {
    "H2O": {
        "point_group": "C2v",
        "atoms": 3,
        "linear": False,
        "centrosymmetric": False,
        "irrep_counts": {"A1": 2, "B1": 1},
        "ir_active": ("A1", "B1"),
        "raman_active": ("A1", "B1"),
    },
    "NH3": {
        "point_group": "C3v",
        "atoms": 4,
        "linear": False,
        "centrosymmetric": False,
        "irrep_counts": {"A1": 2, "E": 2},
        "ir_active": ("A1", "E"),
        "raman_active": ("A1", "E"),
    },
    "XeF4": {
        "point_group": "D4h",
        "atoms": 5,
        "linear": False,
        "centrosymmetric": True,
        "irrep_counts": {"A1g": 1, "B1g": 1, "B2g": 1, "A2u": 1, "B2u": 1, "Eu": 2},
        "ir_active": ("A2u", "Eu"),
        "raman_active": ("A1g", "B1g", "B2g"),
    },
    "C6H6": {
        "point_group": "D6h",
        "atoms": 12,
        "linear": False,
        "centrosymmetric": True,
        "irrep_counts": {
            "A1g": 2,
            "A2g": 1,
            "B2g": 2,
            "E1g": 1,
            "E2g": 4,
            "A2u": 1,
            "B1u": 2,
            "B2u": 2,
            "E1u": 3,
            "E2u": 2,
        },
        "ir_active": ("A2u", "E1u"),
        "raman_active": ("A1g", "E1g", "E2g"),
    },
}


def molecular_normal_modes_reference(molecule: str) -> dict[str, object]:
    """Return closed-form vibrational irreps, IR/Raman counts, and mutual-exclusion check."""
    if not isinstance(molecule, str) or molecule not in _MOLECULES:
        known = ", ".join(sorted(_MOLECULES))
        raise ValueError(f"unknown molecule {molecule!r}; choose from {known}")

    spec = _MOLECULES[molecule]
    atoms = int(spec["atoms"])  # type: ignore[arg-type]
    linear = bool(spec["linear"])
    expected_modes = 3 * atoms - (5 if linear else 6)
    counts = dict(spec["irrep_counts"])  # type: ignore[arg-type]
    ir_set = set(spec["ir_active"])  # type: ignore[arg-type]
    raman_set = set(spec["raman_active"])  # type: ignore[arg-type]

    total_modes = sum(count * _irrep_dim(label) for label, count in counts.items())
    if total_modes != expected_modes:
        raise ValueError(f"mode count mismatch for {molecule}: {total_modes} != {expected_modes}")

    ir_modes = sum(count * _irrep_dim(label) for label, count in counts.items() if label in ir_set)
    raman_modes = sum(count * _irrep_dim(label) for label, count in counts.items() if label in raman_set)
    both_modes = sum(
        count * _irrep_dim(label) for label, count in counts.items() if label in ir_set and label in raman_set
    )
    silent_modes = sum(
        count * _irrep_dim(label)
        for label, count in counts.items()
        if label not in ir_set and label not in raman_set
    )
    centrosymmetric = bool(spec["centrosymmetric"])
    return {
        "schema": "ssis-molecular-vibrations/1",
        "molecule": molecule,
        "point_group": spec["point_group"],
        "atoms": atoms,
        "linear": linear,
        "centrosymmetric": centrosymmetric,
        "vibrational_modes": expected_modes,
        "irrep_counts": counts,
        "ir_active_modes": ir_modes,
        "raman_active_modes": raman_modes,
        "silent_modes": silent_modes,
        "mutual_exclusion_holds": both_modes == 0,
    }


def bravais_2d_dispersion(
    lattice: str,
    kx: float,
    ky: float,
    hopping_ev: float = -1.0,
) -> dict[str, object]:
    """Return closed-form tight-binding energy, group velocity, and symmetry metadata in 2D."""
    if not isinstance(lattice, str) or lattice not in ("square", "triangular", "honeycomb"):
        raise ValueError(f"unknown lattice {lattice!r}; choose from square, triangular, honeycomb")

    kx_val = _check_real(kx, "kx")
    ky_val = _check_real(ky, "ky")
    t = _check_real(hopping_ev, "hopping_ev")

    if lattice == "square":
        energy = _clean_float(2.0 * t * (math.cos(kx_val) + math.cos(ky_val)))
        vx = _clean_float(-2.0 * t * math.sin(kx_val))
        vy = _clean_float(-2.0 * t * math.sin(ky_val))
        return {
            "schema": "ssis-bravais-2d-dispersion/1",
            "lattice": lattice,
            "kx": kx_val,
            "ky": ky_val,
            "hopping_ev": t,
            "energy_ev": energy,
            "bands_ev": (energy,),
            "group_velocity": (vx, vy),
            "bandwidth_ev": _clean_float(8.0 * abs(t)),
            "ring_family": "gaussian",
            "coordination": 4,
            "point_group": "D4",
        }

    half_kx = 0.5 * kx_val
    half_r3_ky = 0.5 * _SQRT3 * ky_val
    if lattice == "triangular":
        energy = _clean_float(2.0 * t * (math.cos(kx_val) + 2.0 * math.cos(half_kx) * math.cos(half_r3_ky)))
        vx = _clean_float(2.0 * t * (-math.sin(kx_val) - math.sin(half_kx) * math.cos(half_r3_ky)))
        vy = _clean_float(2.0 * t * (-_SQRT3 * math.cos(half_kx) * math.sin(half_r3_ky)))
        return {
            "schema": "ssis-bravais-2d-dispersion/1",
            "lattice": lattice,
            "kx": kx_val,
            "ky": ky_val,
            "hopping_ev": t,
            "energy_ev": energy,
            "bands_ev": (energy,),
            "group_velocity": (vx, vy),
            "bandwidth_ev": _clean_float(9.0 * abs(t)),
            "ring_family": "eisenstein",
            "coordination": 6,
            "point_group": "D6",
        }

    # honeycomb (bipartite Eisenstein lattice, two bands ±|t|*|f(k)|)
    f2 = max(0.0, 3.0 + 2.0 * math.cos(kx_val) + 4.0 * math.cos(half_kx) * math.cos(half_r3_ky))
    mag = math.sqrt(f2)
    abs_t = abs(t)
    energy = _clean_float(abs_t * mag)
    if mag > 1e-12:
        df2_dx = -2.0 * math.sin(kx_val) - 2.0 * math.sin(half_kx) * math.cos(half_r3_ky)
        df2_dy = -2.0 * _SQRT3 * math.cos(half_kx) * math.sin(half_r3_ky)
        scale = abs_t / (2.0 * mag)
        vx = _clean_float(scale * df2_dx)
        vy = _clean_float(scale * df2_dy)
    else:
        vx, vy = 0.0, 0.0
    return {
        "schema": "ssis-bravais-2d-dispersion/1",
        "lattice": lattice,
        "kx": kx_val,
        "ky": ky_val,
        "hopping_ev": t,
        "energy_ev": energy,
        "bands_ev": (_clean_float(-energy), energy),
        "dirac_gap_ev": _clean_float(2.0 * energy),
        "group_velocity": (vx, vy),
        "bandwidth_ev": _clean_float(6.0 * abs_t),
        "ring_family": "eisenstein",
        "coordination": 3,
        "point_group": "D6",
    }

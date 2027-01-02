"""Closed-form crystal-field splitting (Oh/Td/D4h), d-electron CFSE, and SO(3)->T/O/I reductions (stdlib only).

Physics reference layer paired with:
- Aoi ``grouplib.polyhedral`` (2T/2O/2I, T/O/I, SO(3)/SU(2) irrep characters)
- FluidFullSpeedSimulation ``fluidlib.polyhedral_walk_sim`` (Cayley random walk and spinor orbits)
- DRAgoWing ``dragolib.group_figures`` (Platonic wireframes and crystal-field level SVG curves)
"""

from __future__ import annotations

import math

__all__ = (
    "crystal_field_splitting",
    "cfse_d_electron",
    "polyhedral_so3_reduction",
)


def _clean_float(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _check_nonneg_real(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return _clean_float(out)


def _check_real(val: object, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return _clean_float(out)


def _check_int(val: object, name: str, *, low: int, high: int) -> int:
    if type(val) is not int or not low <= val <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {val!r}")
    return val


def crystal_field_splitting(
    geometry: str,
    l: int = 2,
    dq_ev: float = 0.1,
    *,
    ds_ev: float | None = None,
    dt_ev: float | None = None,
) -> dict[str, object]:
    """Return barycenter-preserving crystal-field sublevels for ``octahedral``, ``tetrahedral``, or ``square_planar``."""
    if not isinstance(geometry, str) or geometry not in ("octahedral", "tetrahedral", "square_planar"):
        raise ValueError(
            f"unknown geometry {geometry!r}; choose from octahedral, tetrahedral, square_planar"
        )
    ang_l = _check_int(l, "l", low=0, high=3)
    dq = _check_nonneg_real(dq_ev, "dq_ev")

    if geometry == "octahedral":
        point_group = "Oh"
        raw: list[tuple[str, int, float]] = {
            0: [("a1g", 1, 0.0)],
            1: [("t1u", 3, 0.0)],
            2: [("t2g", 3, -4.0 * dq), ("eg", 2, 6.0 * dq)],
            3: [("a2u", 1, -12.0 * dq), ("t2u", 3, -2.0 * dq), ("t1u", 3, 6.0 * dq)],
        }[ang_l]
    elif geometry == "tetrahedral":
        point_group = "Td"
        scale = 4.0 / 9.0
        delta_t = scale * 10.0 * dq
        raw = {
            0: [("a1", 1, 0.0)],
            1: [("t2", 3, 0.0)],
            2: [("e", 2, -0.6 * delta_t), ("t2", 3, 0.4 * delta_t)],
            3: [
                ("t1", 3, -scale * 6.0 * dq),
                ("t2", 3, scale * 2.0 * dq),
                ("a2", 1, scale * 12.0 * dq),
            ],
        }[ang_l]
    else:
        if ang_l != 2:
            raise ValueError("square_planar crystal-field splitting currently supports l=2 only")
        point_group = "D4h"
        ds = 2.0 * dq if ds_ev is None else _check_real(ds_ev, "ds_ev")
        dt = (4.0 / 7.0) * dq if dt_ev is None else _check_real(dt_ev, "dt_ev")
        raw = [
            ("eg", 2, -4.0 * dq - ds + 4.0 * dt),
            ("a1g", 1, 6.0 * dq - 2.0 * ds - 6.0 * dt),
            ("b2g", 1, -4.0 * dq + 2.0 * ds - dt),
            ("b1g", 1, 6.0 * dq + 2.0 * ds - dt),
        ]

    levels = [
        {"label": label, "degeneracy": deg, "energy_ev": _clean_float(energy)}
        for label, deg, energy in sorted(raw, key=lambda item: (item[2], item[0]))
    ]
    total_deg = sum(int(item["degeneracy"]) for item in levels)  # type: ignore[arg-type]
    if total_deg != 2 * ang_l + 1:
        raise ValueError(f"degeneracy mismatch: {total_deg} != {2 * ang_l + 1}")
    barycenter = _clean_float(
        sum(int(item["degeneracy"]) * float(item["energy_ev"]) for item in levels)  # type: ignore[arg-type]
    )
    energies = [float(item["energy_ev"]) for item in levels]  # type: ignore[arg-type]
    delta_ev = _clean_float(max(energies) - min(energies))
    return {
        "schema": "ssis-crystal-field-splitting/1",
        "geometry": geometry,
        "point_group": point_group,
        "l": ang_l,
        "total_degeneracy": total_deg,
        "dq_ev": dq,
        "delta_ev": delta_ev,
        "barycenter_ev": barycenter,
        "levels": levels,
    }


def cfse_d_electron(
    geometry: str,
    d_count: int,
    *,
    spin: str = "high",
    dq_ev: float = 0.1,
) -> dict[str, object]:
    """Return orbital occupancy, unpaired electron count, and CFSE for ``d^0 .. d^10``."""
    if not isinstance(geometry, str) or geometry not in ("octahedral", "tetrahedral"):
        raise ValueError(f"unknown geometry {geometry!r}; choose from octahedral, tetrahedral")
    if not isinstance(spin, str) or spin not in ("high", "low"):
        raise ValueError(f"spin must be 'high' or 'low', got {spin!r}")
    n_e = _check_int(d_count, "d_count", low=0, high=10)
    dq = _check_nonneg_real(dq_ev, "dq_ev")

    if geometry == "octahedral":
        # t2g (3 orbitals, -4 Dq), eg (2 orbitals, +6 Dq)
        if spin == "high":
            t2g = min(n_e, 3) + max(0, min(n_e - 5, 3))
            eg = max(0, min(n_e - 3, 2)) + max(0, n_e - 8)
            unpaired = min(n_e, 10 - n_e)
        else:
            t2g = min(n_e, 6)
            eg = max(0, n_e - 6)
            unpaired = min(t2g, 6 - t2g) + min(eg, 4 - eg)
        cfse_dq = _clean_float(-4.0 * t2g + 6.0 * eg)
        occupancy = {"t2g": t2g, "eg": eg}
    else:
        # e (2 orbitals, -8/3 Dq), t2 (3 orbitals, +16/9 Dq) since Delta_t = (4/9) * 10 Dq
        if spin == "high":
            e_occ = min(n_e, 2) + max(0, min(n_e - 5, 2))
            t2_occ = max(0, min(n_e - 2, 3)) + max(0, n_e - 7)
            unpaired = min(n_e, 10 - n_e)
        else:
            e_occ = min(n_e, 4)
            t2_occ = max(0, n_e - 4)
            unpaired = min(e_occ, 4 - e_occ) + min(t2_occ, 6 - t2_occ)
        cfse_dq = _clean_float((-6.0 * e_occ + 4.0 * t2_occ) * (4.0 / 9.0))
        occupancy = {"e": e_occ, "t2": t2_occ}

    return {
        "schema": "ssis-cfse-d-electron/1",
        "geometry": geometry,
        "d_count": n_e,
        "spin": spin,
        "dq_ev": dq,
        "occupancy": occupancy,
        "unpaired_electrons": unpaired,
        "cfse_dq": cfse_dq,
        "cfse_ev": _clean_float(cfse_dq * dq),
    }


_IRREP_DIMS = {
    "A": 1,
    "A1": 1,
    "A2": 1,
    "E": 2,
    "T": 3,
    "T1": 3,
    "T2": 3,
    "G": 4,
    "H": 5,
}

_SO3_REDUCTIONS: dict[str, dict[int, dict[str, int]]] = {
    "T": {
        0: {"A": 1},
        1: {"T": 1},
        2: {"E": 1, "T": 1},
        3: {"A": 1, "T": 2},
        4: {"A": 1, "E": 1, "T": 2},
        5: {"E": 1, "T": 3},
        6: {"A": 2, "E": 1, "T": 3},
    },
    "O": {
        0: {"A1": 1},
        1: {"T1": 1},
        2: {"E": 1, "T2": 1},
        3: {"A2": 1, "T1": 1, "T2": 1},
        4: {"A1": 1, "E": 1, "T1": 1, "T2": 1},
        5: {"E": 1, "T1": 2, "T2": 1},
        6: {"A1": 1, "A2": 1, "E": 1, "T1": 1, "T2": 2},
    },
    "I": {
        0: {"A": 1},
        1: {"T1": 1},
        2: {"H": 1},
        3: {"T2": 1, "G": 1},
        4: {"G": 1, "H": 1},
        5: {"T1": 1, "T2": 1, "H": 1},
        6: {"A": 1, "T1": 1, "G": 1, "H": 1},
    },
}


def polyhedral_so3_reduction(group: str, l: int) -> dict[str, object]:
    """Return closed-form ``SO(3) ↓ G`` irrep reduction for ``G ∈ {T, O, I}`` and ``0 <= l <= 6``."""
    if not isinstance(group, str) or group not in _SO3_REDUCTIONS:
        raise ValueError(f"unknown polyhedral group {group!r}; choose from T, O, I")
    ang_l = _check_int(l, "l", low=0, high=6)
    irreps = dict(_SO3_REDUCTIONS[group][ang_l])
    dim = sum(count * _IRREP_DIMS[label] for label, count in irreps.items())
    expected = 2 * ang_l + 1
    if dim != expected:
        raise ValueError(f"SO(3) reduction dimension mismatch for {group}, l={ang_l}: {dim} != {expected}")
    return {
        "schema": "ssis-so3-reduction/1",
        "group": group,
        "l": ang_l,
        "dimension": dim,
        "irreps": irreps,
    }

"""Closed-form orbital shell degeneracy, Madelung periodic blocks, and S_N exchange counting.

Pure analytic reference (stdlib only), complementary to ``hydrogen_orbital_reference``
and ``quantum_occupation_reference``:
- SO(3) orbital degeneracy ``2l + 1`` and Pauli-coupled subshell capacity ``(2s+1)(2l+1)``.
- SO(4) Coulomb principal-shell capacity ``2n²``.
- Madelung ``(n + l, n)`` periodic-table block/period filling (``model="madelung_aufbau"``;
  empirical transition-metal anomalies such as Cr/Cu are intentionally not hardcoded).
- Exact ``S_N`` exchange-symmetry microstate counts for fermions, bosons, and distinguishable particles.
"""

from __future__ import annotations

import math

SUBSHELL_LETTERS = ("s", "p", "d", "f", "g", "h", "i")
NOBLE_GAS_CLOSURES = frozenset((2, 10, 18, 36, 54, 86, 118))

__all__ = (
    "SUBSHELL_LETTERS",
    "NOBLE_GAS_CLOSURES",
    "subshell_capacity",
    "principal_shell_capacity",
    "period_length",
    "madelung_subshell_order",
    "periodic_electron_configuration",
    "exchange_microstate_count",
)


def _check_int(value: object, name: str, *, low: int, high: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < low or (high is not None and value > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be in {bound}, got {value}")
    return value


def _subshell_letter(l: int) -> str:
    return SUBSHELL_LETTERS[l] if l < len(SUBSHELL_LETTERS) else f"l{l}"


def subshell_capacity(l: int, *, spin_multiplicity: int = 2) -> dict[str, object]:
    """Return SO(3) orbital degeneracy ``2l+1`` and spin-coupled capacity ``g_s(2l+1)``."""
    ang = _check_int(l, "l", low=0, high=20)
    spin = _check_int(spin_multiplicity, "spin_multiplicity", low=1, high=10)
    orbitals = 2 * ang + 1
    capacity = spin * orbitals
    return {
        "l": ang,
        "block": _subshell_letter(ang),
        "spin_multiplicity": spin,
        "orbitals": orbitals,
        "capacity": capacity,
    }


def principal_shell_capacity(n: int, *, spin_multiplicity: int = 2) -> dict[str, object]:
    """Return SO(4) principal-shell degeneracy ``n²`` and capacity ``g_s n²`` with subshell breakdown."""
    shell = _check_int(n, "n", low=1, high=20)
    spin = _check_int(spin_multiplicity, "spin_multiplicity", low=1, high=10)
    subshells = [subshell_capacity(l, spin_multiplicity=spin) for l in range(shell)]
    orbitals = shell * shell
    capacity = spin * orbitals
    return {
        "n": shell,
        "spin_multiplicity": spin,
        "orbitals": orbitals,
        "capacity": capacity,
        "subshell_sum": sum(int(item["capacity"]) for item in subshells),
        "subshells": subshells,
    }


def period_length(period: int) -> int:
    """Return closed-form Madelung period length ``2 * ((period + 2) // 2)²``."""
    p = _check_int(period, "period", low=1, high=20)
    half = (p + 2) // 2
    return 2 * half * half


def madelung_subshell_order(max_n_plus_l: int = 8) -> list[dict[str, object]]:
    """Return subshells sorted by Madelung ``(n + l, n)`` rule up to ``max_n_plus_l``."""
    limit = _check_int(max_n_plus_l, "max_n_plus_l", low=1, high=20)
    rows: list[dict[str, object]] = []
    for n_plus_l in range(1, limit + 1):
        for n in range(1, n_plus_l + 1):
            l = n_plus_l - n
            if 0 <= l < n:
                info = subshell_capacity(l, spin_multiplicity=2)
                block = str(info["block"])
                rows.append(
                    {
                        "n": n,
                        "l": l,
                        "n_plus_l": n_plus_l,
                        "label": f"{n}{block}",
                        "block": block,
                        "orbitals": int(info["orbitals"]),
                        "capacity": int(info["capacity"]),
                    }
                )
    return rows


def periodic_electron_configuration(atomic_number: int) -> dict[str, object]:
    """Compute closed-form Madelung/Aufbau configuration and Hund ground-state spin for Z=1..118."""
    z = _check_int(atomic_number, "atomic_number", low=1, high=118)
    remaining = z
    filled: list[dict[str, object]] = []
    for sub in madelung_subshell_order(8):
        if remaining <= 0:
            break
        cap = int(sub["capacity"])
        count = min(remaining, cap)
        filled.append({**sub, "electrons": count})
        remaining -= count

    last = filled[-1]
    orbitals = int(last["orbitals"])
    last_e = int(last["electrons"])
    unpaired = last_e if last_e <= orbitals else (2 * orbitals - last_e)
    period = max(int(sub["n"]) for sub in filled)
    notation = " ".join(f"{sub['label']}{sub['electrons']}" for sub in filled)

    return {
        "schema": "ssis-periodic-shell/1",
        "model": "madelung_aufbau",
        "atomic_number": z,
        "period": period,
        "block": str(last["block"]),
        "last_subshell": str(last["label"]),
        "is_noble_gas_closure": z in NOBLE_GAS_CLOSURES,
        "unpaired_electrons": unpaired,
        "spin_multiplicity": unpaired + 1,
        "notation": notation,
        "subshells": filled,
    }


def exchange_microstate_count(
    num_states: int,
    num_particles: int,
    *,
    statistics: str = "fermion",
) -> dict[str, object]:
    """Compute exact S_N exchange-symmetry microstate multiplicity for g single-particle states."""
    g = _check_int(num_states, "num_states", low=1, high=10_000)
    n = _check_int(num_particles, "num_particles", low=0, high=10_000)
    if statistics == "fermion":
        blocked = n > g
        count = 0 if blocked else math.comb(g, n)
        parity = -1
    elif statistics == "boson":
        blocked = False
        count = math.comb(g + n - 1, n)
        parity = 1
    elif statistics == "distinguishable":
        blocked = False
        count = g**n
        parity = 0
    else:
        raise ValueError(f"statistics must be 'fermion', 'boson', or 'distinguishable', got {statistics!r}")

    return {
        "schema": "ssis-exchange-microstates/1",
        "statistics": statistics,
        "num_states": g,
        "num_particles": n,
        "microstates": count,
        "exchange_parity": parity,
        "pauli_blocked": blocked,
    }

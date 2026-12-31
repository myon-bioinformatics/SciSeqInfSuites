"""Closed-form crystallographic restriction, C_N Bloch ring spectra, and 2D lattice dispersions.

Pure analytic reference (stdlib only), reusing ``ssislib.vacuum_validation._finite``:
- Periodic mass-spring ring: C_N normal frequencies and exact real standing-wave evolution.
- Crystallographic restriction theorem: 2D rotation trace ``2 cos(2π/n)`` is an integer iff
  ``n in {1, 2, 3, 4, 6}`` (oblique, rectangular, hexagonal/Eisenstein Z[ω], square/Gaussian Z[i]).
- Exact tight-binding Bloch ring spectrum for a C_N ring (e.g. N=4 square 90°, N=6 benzene 60°).
- Exact 2D tight-binding dispersions for square (C_4), triangular (C_6), and honeycomb (graphene D_6)
  lattices, including the vanishing Dirac-point gap at K = (4π/(3√3), 0).
"""

from __future__ import annotations

import math

from ssislib.math_primitives import harmonic_state
from ssislib.vacuum_validation import _finite

__all__ = (
    "crystallographic_restriction_check",
    "bloch_ring_spectrum",
    "mass_spring_ring_spectrum",
    "mass_spring_ring_mode_state",
    "lattice_2d_dispersion",
)

_SQRT3 = math.sqrt(3.0)
_ALLOWED_ORDERS = {
    1: "oblique",
    2: "rectangular",
    3: "hexagonal_eisenstein",
    4: "square_gaussian",
    6: "hexagonal_eisenstein",
}


def _check_int(value: object, name: str, *, low: int, high: int | None = None) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < low or (high is not None and value > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ValueError(f"{name} must be in {bound}, got {value}")
    return value


def crystallographic_restriction_check(n: int) -> dict[str, object]:
    """Check whether n-fold rotational symmetry satisfies ``2 cos(2π/n) ∈ Z`` in 2D crystals."""
    order = _check_int(n, "n", low=1, high=360)
    trace = 2.0 * math.cos(math.tau / order)
    nearest = round(trace)
    allowed = abs(trace - nearest) <= 1e-12
    family = _ALLOWED_ORDERS.get(order, "forbidden_quasicrystal") if allowed else "forbidden_quasicrystal"
    return {
        "schema": "ssis-crystallographic-restriction/1",
        "n": order,
        "angle_deg": 360.0 / order,
        "trace": 0.0 if abs(trace) < 1e-15 else trace,
        "nearest_int": nearest,
        "allowed": allowed,
        "lattice_family": family,
    }


def bloch_ring_spectrum(
    sites: int,
    *,
    on_site_ev: float = 0.0,
    hopping_ev: float = -1.0,
) -> dict[str, object]:
    """Return exact C_N Bloch tight-binding eigenvalues ``E_k = α + 2β cos(2πk/N)``."""
    n = _check_int(sites, "sites", low=1, high=256)
    alpha = _finite(on_site_ev, "on_site_ev")
    beta = _finite(hopping_ev, "hopping_ev")

    # Quarter-turn cosine zeros are exact by integer index, not by
    # discarding arbitrary small (but meaningful) energy values.
    levels = [
        alpha if (4 * k == n or 4 * k == 3 * n)
        else alpha + 2.0 * beta * math.cos(math.tau * k / n)
        for k in range(n)
    ]
    sorted_levels = sorted(levels)
    # The sum of all roots of unity is zero for n > 1.
    trace = n * alpha if n > 1 else levels[0]
    bandwidth = sorted_levels[-1] - sorted_levels[0]
    return {
        "schema": "ssis-bloch-ring/1",
        "sites": n,
        "angle_step_deg": 360.0 / n,
        "on_site_ev": alpha,
        "hopping_ev": beta,
        "levels_by_k": levels,
        "sorted_levels_ev": sorted_levels,
        "trace_ev": trace,
        "bandwidth_ev": bandwidth,
    }


def mass_spring_ring_spectrum(
    sites: int,
    *,
    mass_kg: float = 1.0,
    spring_constant_newtons_per_meter: float = 1.0,
) -> dict[str, object]:
    """Normal frequencies of N identical scalar masses with nearest-neighbor ring springs.

    The acceleration is (κ/m)(u[j-1] - 2u[j] + u[j+1]), with periodic indices.
    The cyclic character exp(2πikj/N) has ω_k = 2 sqrt(κ/m) sin(πk/N).
    The free translation k=0 is a zero-frequency mode; k and N-k are degenerate.
    The N>=3 convention excludes rings with ambiguous duplicate bonds.
    """
    n = _check_int(sites, "sites", low=3, high=256)
    mass = _finite(mass_kg, "mass_kg", positive=True)
    spring = _finite(spring_constant_newtons_per_meter, "spring_constant_newtons_per_meter", nonnegative=True)
    # Evaluate square roots before division: the ratio κ/m itself can overflow
    # even when its square root is representable. Fold conjugate mode indices.
    scale = math.sqrt(spring) / math.sqrt(mass)
    frequencies = [0.0] + [scale * (2.0 * math.sin(math.pi * min(k, n-k) / n)) for k in range(1, n)]
    if not all(math.isfinite(omega) for omega in frequencies):
        raise ValueError("ring frequencies must stay finite")
    return {
        "schema": "ssis-mass-spring-ring/1",
        "sites": n,
        "mass_kg": mass,
        "spring_constant_newtons_per_meter": spring,
        "omega_by_k_rad_per_s": frequencies,
    }


def mass_spring_ring_mode_state(
    sites: int,
    mode: int,
    time_s: float,
    *,
    mass_kg: float = 1.0,
    spring_constant_newtons_per_meter: float = 1.0,
    amplitude_m: float = 1.0,
    initial_modal_velocity_mps: float = 0.0,
    phase_rad: float = 0.0,
) -> dict[str, object]:
    """Evolve one real standing wave cos(2πkj/N + phase), including translation.

    Amplitude and modal velocity multiply the same dimensionless site pattern.
    This is one exact mode, not a solver for arbitrary initial conditions.
    """
    spectrum = mass_spring_ring_spectrum(
        sites, mass_kg=mass_kg, spring_constant_newtons_per_meter=spring_constant_newtons_per_meter)
    k = _check_int(mode, "mode", low=0, high=sites-1)
    phase = math.remainder(_finite(phase_rad, "phase_rad"), math.tau)
    omega = spectrum["omega_by_k_rad_per_s"][k]
    position, velocity = harmonic_state(amplitude_m, initial_modal_velocity_mps, omega, time_s)
    pattern = [math.cos(math.tau * ((k * j) % sites) / sites + phase) for j in range(sites)]
    displacements = [position * value for value in pattern]
    velocities = [velocity * value for value in pattern]
    if not all(map(math.isfinite, (*displacements, *velocities))):
        raise ValueError("ring mode state must stay finite")
    return {
        "schema": "ssis-mass-spring-ring-mode/1",
        "sites": sites,
        "mode": k,
        "time_s": float(time_s),
        "omega_rad_per_s": omega,
        "displacements_m": displacements,
        "velocities_mps": velocities,
    }


def lattice_2d_dispersion(
    kx_rad: float,
    ky_rad: float,
    *,
    lattice: str = "square",
    on_site_ev: float = 0.0,
    hopping_ev: float = -1.0,
) -> dict[str, object]:
    """Return exact 2D tight-binding dispersion for square (C_4), triangular (C_6), or honeycomb (D_6)."""
    kx = _finite(kx_rad, "kx_rad")
    ky = _finite(ky_rad, "ky_rad")
    alpha = _finite(on_site_ev, "on_site_ev")
    beta = _finite(hopping_ev, "hopping_ev")

    if lattice == "square":
        energy = alpha + 2.0 * beta * (math.cos(kx) + math.cos(ky))
        return {
            "schema": "ssis-lattice-2d-dispersion/1",
            "lattice": "square",
            "symmetry": "C4_gaussian",
            "kx_rad": kx,
            "ky_rad": ky,
            "energy_ev": energy,
        }
    if lattice == "triangular":
        energy = alpha + 2.0 * beta * (math.cos(kx) + 2.0 * math.cos(0.5 * kx) * math.cos(0.5 * _SQRT3 * ky))
        return {
            "schema": "ssis-lattice-2d-dispersion/1",
            "lattice": "triangular",
            "symmetry": "C6_eisenstein",
            "kx_rad": kx,
            "ky_rad": ky,
            "energy_ev": energy,
        }
    if lattice == "honeycomb":
        cx = math.cos(0.5 * _SQRT3 * kx)
        angle = 1.5 * ky
        # |1 + 2 cx exp(i angle)| avoids squaring/cancelling O(1)
        # terms to recover a small gap near a Dirac point.
        sf = math.hypot(1.0 + 2.0 * cx * math.cos(angle), 2.0 * cx * math.sin(angle))
        mag = abs(beta) * sf
        return {
            "schema": "ssis-lattice-2d-dispersion/1",
            "lattice": "honeycomb",
            "symmetry": "D6_eisenstein",
            "kx_rad": kx,
            "ky_rad": ky,
            "structure_factor_abs": sf,
            "energy_plus_ev": alpha + mag,
            "energy_minus_ev": alpha - mag,
            "band_gap_ev": 2.0 * mag,
        }
    raise ValueError(f"lattice must be 'square', 'triangular', or 'honeycomb', got {lattice!r}")

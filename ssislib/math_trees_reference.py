"""Closed-form and analytical reference functions for six mathematical tree structures.

Inspired by the "@Math_files" video "20 MATHEMATICAL CHRISTMAS TREES"
(https://x.com/Math_files/status/2136273723032268974). Stdlib only.

Topics
------
1. NEWTON    -- Snell's law (reusing ``refraction_reference``) and 6-band
                crown-glass triangular-prism dispersion and deviation.
2. EULER     -- Unit phase ``e^(i theta)`` and 3D conical/cylindrical helix
                geometry (arc-length rate, curvature, torsion).
3. GAUSS     -- Gaussian bell curve, normalized PDF, FWHM, and multi-tier
                superposition.
4. FOURIER   -- Odd-harmonic epicycle chain synthesis ``f(t) = sum c_k e^(i k t)``.
5. RIEMANN   -- Critical-line ``zeta(1/2 + i t)`` via Borwein's accelerated
                Dirichlet eta algorithm and the first ten nontrivial zeros.
6. LISSAJOUS -- Parametric curves ``(sin(a t + delta), sin(b t))``, closure,
                period, degeneracy, and exact self-intersection count.

All angles are in radians and wavelengths are in nanometres.
"""

from __future__ import annotations

import cmath
import fractions
import math
from typing import Any

from ssislib.refraction_reference import critical_angle, snell_refracted_angle
from ssislib.vacuum_validation import _finite

__all__ = (
    "DEFAULT_ODD_HARMONICS",
    "MATH_TREE_TOPICS",
    "PRISM_SPECTRAL_BANDS",
    "RIEMANN_FIRST_TEN_ZEROS",
    "critical_angle",
    "euler_helix_metrics",
    "euler_helix_point",
    "euler_unit_phase",
    "fourier_epicycle_chain",
    "fourier_epicycle_trajectory",
    "fourier_odd_square_coefficients",
    "gaussian_bell",
    "gaussian_fwhm",
    "gaussian_multitier_value",
    "gaussian_pdf",
    "lissajous_closed_curve_info",
    "lissajous_point",
    "lissajous_self_intersections_count",
    "math_tree_entry",
    "prism_deviation_angle",
    "prism_minimum_deviation",
    "prism_spectral_dispersion",
    "riemann_zero_residual",
    "riemann_zeta_critical_line",
    "snell_refraction_angle",
)

# Representative visible-spectrum bands with N-BK7-like crown-glass indices:
# (band_name, wavelength_nm, refractive_index), monotonically increasing.
PRISM_SPECTRAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("red", 656.3, 1.5143),
    ("orange", 605.0, 1.5161),
    ("yellow", 589.3, 1.5168),
    ("green", 546.1, 1.5187),
    ("blue", 486.1, 1.5224),
    ("violet", 435.8, 1.5269),
)

DEFAULT_ODD_HARMONICS: tuple[int, ...] = (1, 3, 5, 7, 9)

# Imaginary parts gamma_1 .. gamma_10 of the first ten nontrivial zeros of zeta(1/2 + i*t).
RIEMANN_FIRST_TEN_ZEROS: tuple[float, ...] = (
    14.134725141734693,
    21.022039638771555,
    25.010857580145688,
    30.424876125859513,
    32.935061587739189,
    37.586178158825671,
    40.918719012147495,
    43.327073280914999,
    48.005150881167160,
    49.773832477672302,
)

_HALF_PI = 0.5 * math.pi
_TWO_PI = 2.0 * math.pi
_SQRT_TWO_PI = math.sqrt(_TWO_PI)
_FWHM_FACTOR = 2.0 * math.sqrt(2.0 * math.log(2.0))


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _finite_complex(value: Any, name: str) -> complex:
    if type(value) is complex:
        real = _finite(value.real, f"{name}.real")
        imag = _finite(value.imag, f"{name}.imag")
        return complex(real, imag)
    return complex(_finite(value, name), 0.0)


def _signed_incidence(theta: float, name: str) -> float:
    angle = _finite(theta, name)
    if abs(angle) > _HALF_PI:
        raise ValueError(f"{name} must lie in [-pi/2, pi/2]")
    return angle


def _prism_apex(apex_angle: float) -> float:
    apex = _finite(apex_angle, "apex_angle", positive=True)
    if apex >= math.pi:
        raise ValueError("apex_angle must lie in (0, pi)")
    return apex


# ---------------------------------------------------------------------------
# 1. NEWTON: Snell's law and 6-band prism dispersion
# ---------------------------------------------------------------------------


def snell_refraction_angle(theta1: float, n1: float, n2: float) -> float:
    """Return refracted angle theta2 [rad] from ``n1 sin(theta1) = n2 sin(theta2)``.

    Accepts signed incidence angles in ``[-pi/2, pi/2]`` and delegates strict
    interior angles to ``refraction_reference.snell_refracted_angle``.
    Raises ``ValueError`` on total internal reflection (``|sin(theta2)| > 1``).
    """
    angle = _signed_incidence(theta1, "theta1")
    index1 = _finite(n1, "n1", positive=True)
    index2 = _finite(n2, "n2", positive=True)
    if 0.0 <= angle < _HALF_PI:
        return snell_refracted_angle(index1, angle, index2)
    if -_HALF_PI < angle < 0.0:
        return -snell_refracted_angle(index1, -angle, index2)
    sine = index1 * math.sin(angle) / index2
    if abs(sine) > 1.0:
        raise ValueError("total internal reflection; no transmitted ray")
    if abs(sine) == 1.0:
        return math.copysign(_HALF_PI, sine)
    return _finite(math.asin(sine), "snell_refraction_angle")


def prism_deviation_angle(
    incidence_angle: float,
    apex_angle: float,
    refractive_index: float,
    ambient_index: float = 1.0,
) -> float:
    """Return triangular prism deviation ``delta = theta1 + theta4 - A`` [rad]."""
    theta1 = _signed_incidence(incidence_angle, "incidence_angle")
    apex = _prism_apex(apex_angle)
    n_prism = _finite(refractive_index, "refractive_index", positive=True)
    n_ambient = _finite(ambient_index, "ambient_index", positive=True)
    theta2 = snell_refraction_angle(theta1, n_ambient, n_prism)
    theta3 = apex - theta2
    theta4 = snell_refraction_angle(theta3, n_prism, n_ambient)
    return _finite(theta1 + theta4 - apex, "prism_deviation_angle")


def prism_minimum_deviation(
    apex_angle: float,
    refractive_index: float,
    ambient_index: float = 1.0,
) -> float:
    """Return minimum deviation ``delta_min = 2 asin((n / n0) sin(A / 2)) - A`` [rad]."""
    apex = _prism_apex(apex_angle)
    n_prism = _finite(refractive_index, "refractive_index", positive=True)
    n_ambient = _finite(ambient_index, "ambient_index", positive=True)
    sine = (n_prism / n_ambient) * math.sin(0.5 * apex)
    if sine > 1.0:
        raise ValueError("minimum deviation unreachable; total internal reflection at exit face")
    return _finite(2.0 * math.asin(sine) - apex, "prism_minimum_deviation")


def prism_spectral_dispersion(
    incidence_angle: float,
    apex_angle: float,
    bands: tuple[tuple[str, float, float], ...] | list[tuple[str, float, float]] = PRISM_SPECTRAL_BANDS,
    ambient_index: float = 1.0,
) -> dict[str, Any]:
    """Return per-band prism deviations and total angular spread (last minus first)."""
    if type(bands) not in (list, tuple) or not bands:
        raise ValueError("bands must be a nonempty sequence of (name, wavelength_nm, index)")
    records = []
    deviations_rad: dict[str, float] = {}
    for entry in bands:
        if type(entry) not in (list, tuple) or len(entry) != 3:
            raise ValueError("each band must be a (name, wavelength_nm, refractive_index) triple")
        name, wavelength_nm, index = entry
        if type(name) is not str or not name:
            raise ValueError("band name must be a nonempty string")
        wl = _finite(wavelength_nm, f"{name}.wavelength_nm", positive=True)
        n_band = _finite(index, f"{name}.refractive_index", positive=True)
        deviation = prism_deviation_angle(
            incidence_angle,
            apex_angle,
            n_band,
            ambient_index=ambient_index,
        )
        records.append(
            {
                "name": name,
                "wavelength_nm": wl,
                "refractive_index": n_band,
                "deviation_rad": deviation,
            }
        )
        deviations_rad[name] = deviation
    spread = records[-1]["deviation_rad"] - records[0]["deviation_rad"]
    return {
        "bands": tuple(records),
        "deviations_rad": deviations_rad,
        "angular_spread_rad": _finite(spread, "angular_spread_rad"),
    }


# ---------------------------------------------------------------------------
# 2. EULER: e^(i theta) unit phase and 3D helix
# ---------------------------------------------------------------------------


def euler_unit_phase(theta: float) -> complex:
    """Return ``e^(i theta) = cos(theta) + i sin(theta)``."""
    angle = _finite(theta, "theta")
    return complex(math.cos(angle), math.sin(angle))


def euler_helix_point(
    theta: float,
    radius: float,
    pitch_per_radian: float,
    taper_rate: float = 0.0,
) -> tuple[float, float, float]:
    """Return 3D helix point ``(r(theta) cos theta, r(theta) sin theta, c theta)``.

    With ``taper_rate >= 0``, the conical radius is ``max(0, radius - taper_rate * theta)``.
    """
    angle = _finite(theta, "theta")
    r0 = _finite(radius, "radius", nonnegative=True)
    pitch = _finite(pitch_per_radian, "pitch_per_radian")
    taper = _finite(taper_rate, "taper_rate", nonnegative=True)
    effective_r = max(0.0, r0 - taper * angle)
    return (
        _finite(effective_r * math.cos(angle), "x"),
        _finite(effective_r * math.sin(angle), "y"),
        _finite(pitch * angle, "z"),
    )


def euler_helix_metrics(radius: float, pitch_per_radian: float) -> dict[str, float]:
    """Return closed-form arc-length rate, curvature, and torsion of a circular helix."""
    r = _finite(radius, "radius", nonnegative=True)
    c = _finite(pitch_per_radian, "pitch_per_radian")
    denom = r * r + c * c
    if denom == 0.0:
        raise ValueError("radius and pitch_per_radian cannot both be zero")
    return {
        "arc_length_rate": math.sqrt(denom),
        "curvature": r / denom,
        "torsion": c / denom,
    }


# ---------------------------------------------------------------------------
# 3. GAUSS: bell curve, normalized PDF, FWHM, and multi-tier superposition
# ---------------------------------------------------------------------------


def gaussian_bell(x: float, sigma: float = 0.150, center: float = 0.0) -> float:
    """Return unnormalized Gaussian ``exp(-((x - center) ** 2) / (2 sigma**2))``."""
    val = _finite(x, "x")
    width = _finite(sigma, "sigma", positive=True)
    mu = _finite(center, "center")
    z = (val - mu) / width
    return math.exp(-0.5 * z * z)


def gaussian_pdf(x: float, sigma: float = 0.150, center: float = 0.0) -> float:
    """Return normalized Gaussian probability density at ``x``."""
    width = _finite(sigma, "sigma", positive=True)
    return gaussian_bell(x, sigma=width, center=center) / (width * _SQRT_TWO_PI)


def gaussian_fwhm(sigma: float = 0.150) -> float:
    """Return full width at half maximum ``2 sqrt(2 ln 2) sigma``."""
    width = _finite(sigma, "sigma", positive=True)
    return _FWHM_FACTOR * width


def gaussian_multitier_value(
    x: float,
    tiers: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]],
) -> float:
    """Evaluate a superposition of ``(amplitude, center, sigma)`` Gaussian tiers."""
    val = _finite(x, "x")
    if type(tiers) not in (list, tuple) or not tiers:
        raise ValueError("tiers must be a nonempty sequence of (amplitude, center, sigma)")
    total = 0.0
    for tier in tiers:
        if type(tier) not in (list, tuple) or len(tier) != 3:
            raise ValueError("each tier must be an (amplitude, center, sigma) triple")
        amplitude, center, sigma = tier
        amp = _finite(amplitude, "amplitude")
        total += amp * gaussian_bell(val, sigma=sigma, center=center)
    return _finite(total, "gaussian_multitier_value")


# ---------------------------------------------------------------------------
# 4. FOURIER: odd-harmonic epicycle synthesis
# ---------------------------------------------------------------------------


def fourier_odd_square_coefficients(
    harmonics: tuple[int, ...] | list[int] = DEFAULT_ODD_HARMONICS,
    amplitude: float = 1.0,
) -> tuple[tuple[int, float], ...]:
    """Return odd-harmonic square-wave coefficients ``(k, amplitude * 4 / (pi k))``."""
    amp = _finite(amplitude, "amplitude")
    if type(harmonics) not in (list, tuple) or not harmonics:
        raise ValueError("harmonics must be a nonempty sequence of positive odd integers")
    coeffs = []
    for k in harmonics:
        if type(k) is not int or k <= 0 or k % 2 == 0:
            raise ValueError("each harmonic index must be a positive odd integer")
        coeffs.append((k, amp * 4.0 / (math.pi * k)))
    return tuple(coeffs)


def fourier_epicycle_chain(
    t: float,
    harmonics: tuple[tuple[int, complex | float], ...] | list[tuple[int, complex | float]],
) -> dict[str, Any]:
    """Evaluate epicycle chain ``f(t) = sum c_k e^(i k t)`` with center, tip, and radius."""
    angle = _finite(t, "t")
    if type(harmonics) not in (list, tuple) or not harmonics:
        raise ValueError("harmonics must be a nonempty sequence of (k, coefficient) pairs")
    chain = []
    current = 0j
    for item in harmonics:
        if type(item) not in (list, tuple) or len(item) != 2:
            raise ValueError("each harmonic item must be a (k, coefficient) pair")
        k, raw_coeff = item
        if type(k) is not int:
            raise ValueError("harmonic order k must be an integer")
        coeff = _finite_complex(raw_coeff, "coefficient")
        center = current
        tip = current + coeff * euler_unit_phase(k * angle)
        chain.append(
            {
                "harmonic": k,
                "center": center,
                "tip": tip,
                "radius": abs(coeff),
            }
        )
        current = tip
    return {"chain": tuple(chain), "point": current}


def fourier_epicycle_trajectory(
    harmonics: tuple[tuple[int, complex | float], ...] | list[tuple[int, complex | float]],
    num_samples: int,
) -> tuple[complex, ...]:
    """Sample the composite epicycle trajectory uniformly over ``[0, 2 pi)``."""
    count = _positive_int(num_samples, "num_samples", minimum=2)
    step = _TWO_PI / count
    return tuple(fourier_epicycle_chain(i * step, harmonics)["point"] for i in range(count))


# ---------------------------------------------------------------------------
# 5. RIEMANN: critical-line zeta evaluation via Borwein's accelerated eta
# ---------------------------------------------------------------------------


def _borwein_weights(n: int) -> list[int]:
    """Return exact integer Borwein weights ``d_0 .. d_n`` for accelerated eta."""
    weights: list[int] = []
    running = 0
    for i in range(n + 1):
        numerator = n * math.factorial(n + i - 1) * (1 << (2 * i))
        denominator = math.factorial(n - i) * math.factorial(2 * i)
        running += numerator // denominator
        weights.append(running)
    return weights


def riemann_zeta_critical_line(t: float, terms: int = 64) -> complex:
    """Evaluate ``zeta(1/2 + i t)`` via Borwein's accelerated Dirichlet eta algorithm.

    Because ``|2^(1 - s)| = sqrt(2) > 1`` on the critical line, the eta-to-zeta
    denominator ``1 - 2^(1 - s)`` never vanishes. With ``terms=64``, all ten
    zeros in ``RIEMANN_FIRST_TEN_ZEROS`` evaluate to residual ``< 1e-13``.
    """
    imag = _finite(t, "t")
    n = _positive_int(terms, "terms", minimum=1)
    weights = _borwein_weights(n)
    d_n = weights[n]
    s = complex(0.5, imag)
    eta = 0j
    for k in range(n):
        scale = (d_n - weights[k]) / d_n
        term = scale * cmath.exp(-s * math.log(k + 1))
        eta = eta + term if k % 2 == 0 else eta - term
    denom = 1.0 - cmath.exp((1.0 - s) * math.log(2.0))
    return eta / denom


def riemann_zero_residual(index: int, terms: int = 64) -> tuple[float, complex, float]:
    """Return ``(gamma_k, zeta(1/2 + i gamma_k), abs_residual)`` for 1-based ``index`` 1..10."""
    if type(index) is not int or not 1 <= index <= len(RIEMANN_FIRST_TEN_ZEROS):
        raise ValueError(f"index must be an integer from 1 to {len(RIEMANN_FIRST_TEN_ZEROS)}")
    gamma = RIEMANN_FIRST_TEN_ZEROS[index - 1]
    value = riemann_zeta_critical_line(gamma, terms=terms)
    return (gamma, value, abs(value))


# ---------------------------------------------------------------------------
# 6. LISSAJOUS: parametric curves, closure, degeneracy, self-intersections
# ---------------------------------------------------------------------------


def lissajous_point(t: float, a: float, b: float, delta: float = 0.0) -> tuple[float, float]:
    """Return ``(sin(a t + delta), sin(b t))``."""
    param = _finite(t, "t")
    freq_a = _finite(a, "a", positive=True)
    freq_b = _finite(b, "b", positive=True)
    phase = _finite(delta, "delta")
    return (math.sin(freq_a * param + phase), math.sin(freq_b * param))


def _is_degenerate_lissajous(p: int, q: int, delta: float, *, tol: float = 1e-12) -> bool:
    """Return True when coprime ``(p, q)`` retraces a single open arc 2-to-1.

    Equivalently, ``2 q delta / pi`` is an integer congruent to ``p + q (mod 2)``.
    """
    scaled = (2.0 * q * delta) / math.pi
    nearest = round(scaled)
    return abs(scaled - nearest) <= tol and (nearest - (p + q)) % 2 == 0


def lissajous_self_intersections_count(p: int, q: int, delta: float = 0.0) -> int:
    """Return exact interior self-intersection count for coprime positive integers ``p, q``.

    - Non-degenerate closed curve: ``2 * p * q - p - q`` transverse double points.
    - Degenerate (2-to-1 retraced) open arc (``2 q delta / pi == p + q (mod 2)``):
      ``(p - 1) * (q - 1) // 2`` interior crossings of the retraced arc.
    """
    ip = _positive_int(p, "p", minimum=1)
    iq = _positive_int(q, "q", minimum=1)
    phase = _finite(delta, "delta")
    if math.gcd(ip, iq) != 1:
        raise ValueError("p and q must be coprime positive integers")
    if _is_degenerate_lissajous(ip, iq, phase):
        return (ip - 1) * (iq - 1) // 2
    return 2 * ip * iq - ip - iq


def lissajous_closed_curve_info(a: float, b: float, delta: float = 0.0) -> dict[str, Any]:
    """Return reduced ratio, closure, period, degeneracy, and crossing counts for ``(a, b, delta)``."""
    phase = _finite(delta, "delta")
    if type(a) is int and type(b) is int:
        freq_a = _positive_int(a, "a", minimum=1)
        freq_b = _positive_int(b, "b", minimum=1)
        divisor = math.gcd(freq_a, freq_b)
        p, q = freq_a // divisor, freq_b // divisor
        period = _TWO_PI / divisor
    else:
        fa = _finite(a, "a", positive=True)
        fb = _finite(b, "b", positive=True)
        frac_a = fractions.Fraction(fa).limit_denominator(10_000)
        frac_b = fractions.Fraction(fb).limit_denominator(10_000)
        if not (
            math.isclose(float(frac_a), fa, rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(float(frac_b), fb, rel_tol=1e-12, abs_tol=1e-12)
        ):
            return {
                "is_closed": False,
                "ratio": None,
                "period": None,
                "is_degenerate": False,
                "self_intersections": None,
                "x_zero_crossings": None,
                "y_zero_crossings": None,
            }
        ratio = frac_a / frac_b
        p, q = ratio.numerator, ratio.denominator
        period = _TWO_PI * q / fb
    degenerate = _is_degenerate_lissajous(p, q, phase)
    return {
        "is_closed": True,
        "ratio": (p, q),
        "period": period,
        "is_degenerate": degenerate,
        "self_intersections": lissajous_self_intersections_count(p, q, phase),
        "x_zero_crossings": 2 * p,
        "y_zero_crossings": 2 * q,
    }


# ---------------------------------------------------------------------------
# Unified topic catalog
# ---------------------------------------------------------------------------

MATH_TREE_TOPICS: dict[str, dict[str, Any]] = {
    "NEWTON": {
        "title": "Snell refraction and 6-band prism dispersion",
        "equation": "n1 sin(theta1) = n2 sin(theta2); delta = theta1 + theta4 - A",
        "functions": (
            "snell_refraction_angle",
            "critical_angle",
            "prism_deviation_angle",
            "prism_minimum_deviation",
            "prism_spectral_dispersion",
        ),
    },
    "EULER": {
        "title": "Complex unit phase and 3D conical helix",
        "equation": "e^(i theta) = cos(theta) + i sin(theta)",
        "functions": (
            "euler_unit_phase",
            "euler_helix_point",
            "euler_helix_metrics",
        ),
    },
    "GAUSS": {
        "title": "Gaussian bell curve, FWHM, and multi-tier superposition",
        "equation": "f(x) = exp(-(x - mu)^2 / (2 sigma^2))",
        "functions": (
            "gaussian_bell",
            "gaussian_pdf",
            "gaussian_fwhm",
            "gaussian_multitier_value",
        ),
    },
    "FOURIER": {
        "title": "Odd-harmonic epicycle synthesis",
        "equation": "f(t) = sum c_k e^(i k t), k = 1, 3, 5, 7, 9",
        "functions": (
            "fourier_odd_square_coefficients",
            "fourier_epicycle_chain",
            "fourier_epicycle_trajectory",
        ),
    },
    "RIEMANN": {
        "title": "Critical-line zeta function and first ten nontrivial zeros",
        "equation": "zeta(1/2 + i gamma_k) = 0 (k = 1..10)",
        "functions": (
            "riemann_zeta_critical_line",
            "riemann_zero_residual",
        ),
    },
    "LISSAJOUS": {
        "title": "Parametric Lissajous curves, closure, and crossings",
        "equation": "x = sin(a t + delta), y = sin(b t)",
        "functions": (
            "lissajous_point",
            "lissajous_closed_curve_info",
            "lissajous_self_intersections_count",
        ),
    },
}


def math_tree_entry(name: str) -> dict[str, Any]:
    """Return catalog metadata for a math-tree topic (case-insensitive)."""
    if type(name) is not str:
        raise ValueError("name must be a string")
    key = name.strip().upper()
    if key not in MATH_TREE_TOPICS:
        raise KeyError(f"unknown math tree topic: {name!r}")
    return dict(MATH_TREE_TOPICS[key])

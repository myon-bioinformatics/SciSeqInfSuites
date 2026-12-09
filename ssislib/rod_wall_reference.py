"""Independent two-mass rigid-rod wall-separation analytic reference (stdlib only).

Models the classic frictionless 2D system (2011 UTokyo Physics Q1): two point
masses A (mass ``m_a``) and B (mass ``m_b``) connected by a massless rigid rod
of length ``length``, starting from rest at angle ``theta0`` from the vertical
wall (A on the wall ``x = 0``, B on the floor ``y = 0``).

Coordinates are in metres, masses in kilograms, angles in radians, and ``g``
in metres per second squared. This module provides independent closed-form /
bisection analytic reference values from energy conservation and horizontal
momentum conservation; it does not run a time-stepping simulation engine.
"""

import math


def _finite(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"{name} is out of range")
    return value


def _validate_angle(theta0):
    theta0 = _finite(theta0, "theta0", nonnegative=True)
    if theta0 >= math.pi / 2:
        raise ValueError("theta0 must be in [0, pi/2)")
    return theta0


def separation_cos(m_a, m_b, theta0=0.0):
    """Return cos(theta_sep) where mass A separates from the vertical wall.

    Solving d(P_x^2)/dc = 0 gives (r - 1)*c^3 + 3*c - 2*c0 = 0 where
    r = m_b / m_a, c = cos(theta), and c0 = cos(theta0). For equal masses
    (r = 1), cos(theta_sep) = (2 / 3) * cos(theta0).
    """
    m_a = _finite(m_a, "m_a", positive=True)
    m_b = _finite(m_b, "m_b", positive=True)
    theta0 = _validate_angle(theta0)
    c0 = math.cos(theta0)
    ratio = m_b / m_a
    if math.isclose(ratio, 1.0, rel_tol=1e-12, abs_tol=1e-12):
        return (2.0 / 3.0) * c0

    # f(c) = (ratio - 1) * c**3 + 3 * c - 2 * c0 is strictly increasing on [0, c0]
    # with f(0) < 0 and f(c0) > 0.
    lo, hi = 0.0, c0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        val = (ratio - 1.0) * (mid ** 3) + 3.0 * mid - 2.0 * c0
        if val < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def separation_state(m_a, m_b, length, g=9.80665, theta0=0.0):
    """Return the exact analytic state at the instant A separates from the wall."""
    m_a = _finite(m_a, "m_a", positive=True)
    m_b = _finite(m_b, "m_b", positive=True)
    length = _finite(length, "length", positive=True)
    g = _finite(g, "g", positive=True)
    theta0 = _validate_angle(theta0)

    c0 = math.cos(theta0)
    c_sep = separation_cos(m_a, m_b, theta0)
    s_sep = math.sqrt(max(0.0, 1.0 - c_sep * c_sep))
    theta_sep = math.acos(c_sep)

    # Energy conservation:
    # 0.5 * L^2 * omega^2 * (m_a * sin^2 + m_b * cos^2) = m_a * g * L * (c0 - c_sep)
    denom = m_a * (s_sep * s_sep) + m_b * (c_sep * c_sep)
    omega = math.sqrt(2.0 * m_a * g * (c0 - c_sep) / (length * denom))

    v_ay = -length * s_sep * omega
    v_bx = length * c_sep * omega
    v_cm_x = (m_b * v_bx) / (m_a + m_b)
    energy = m_a * g * length * c0

    return {
        "theta_sep": theta_sep,
        "cos_theta_sep": c_sep,
        "x_a": 0.0,
        "y_a": length * c_sep,
        "x_b": length * s_sep,
        "y_b": 0.0,
        "v_ax": 0.0,
        "v_ay": v_ay,
        "v_bx": v_bx,
        "v_by": 0.0,
        "omega_sep": omega,
        "v_cm_x": v_cm_x,
        "total_energy": energy,
    }


def floor_impact_and_apex(m_a, m_b, length, g=9.80665, theta0=0.0):
    """Return exact velocities when A reaches y=0 and max COM height after elastic bounce."""
    sep = separation_state(m_a, m_b, length, g=g, theta0=theta0)
    m_a = float(m_a)
    m_b = float(m_b)
    v_cm_x = sep["v_cm_x"]
    energy = sep["total_energy"]

    # At y_a = 0 (horizontal rod), v_ax = v_bx = v_cm_x and v_by = 0.
    ke_cm = 0.5 * (m_a + m_b) * (v_cm_x ** 2)
    ke_ay = max(0.0, energy - ke_cm)
    v_ay_impact = -math.sqrt(2.0 * ke_ay / m_a)

    # After elastic floor collision, remaining vertical+rotational energy at apex
    # converts to gravitational potential energy (m_a + m_b) * g * y_cm_max.
    y_cm_max = (energy - ke_cm) / ((m_a + m_b) * g)
    return {
        "v_cm_x": v_cm_x,
        "v_ay_impact": v_ay_impact,
        "y_cm_max": y_cm_max,
        "total_energy": energy,
    }

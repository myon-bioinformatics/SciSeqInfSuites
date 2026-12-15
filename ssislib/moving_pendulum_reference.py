"""Analytic and numerical reference for a pendulum on a uniformly accelerated cart (stdlib only).

Formulates the system directly in polar generalized coordinate ``theta`` in the cart's
non-inertial frame, eliminating constraint tension via the Euler-Lagrange equations:
- apparent gravity and equilibrium tilt ``alpha = atan2(a, g)`` (arctan synthesis)
- exact large-amplitude period via complete elliptic integral K(k) (AGM)
- small-amplitude harmonic solution and inverse phase time via arccos / arcsin
- critical separatrix trajectory via tanh / sech
- cart driving force ``F`` and string tension ``T`` directly from (theta, omega)
"""

import math

from ssislib.vacuum_validation import _finite


def apparent_gravity(a=0.0, g=9.80665):
    """Return ``(g_eff, alpha)`` where ``g_eff = hypot(g, a)`` and ``alpha = atan2(a, g)``."""
    a = _finite(a, "a")
    g = _finite(g, "g", positive=True)
    return math.hypot(g, a), math.atan2(a, g)


def sub_pendulum_length(total_length, upper_length=0.0):
    """Effective length ``L - L0`` below an intermediate pivot point Q."""
    total_length = _finite(total_length, "total_length", positive=True)
    upper_length = _finite(upper_length, "upper_length", nonnegative=True)
    if upper_length >= total_length:
        raise ValueError("upper_length must be smaller than total_length")
    return total_length - upper_length


def small_angle_period(length, a=0.0, g=9.80665):
    """Small-amplitude period ``2 * pi * sqrt(length / g_eff)``."""
    length = _finite(length, "length", positive=True)
    g_eff, _ = apparent_gravity(a=a, g=g)
    return 2.0 * math.pi * math.sqrt(length / g_eff)


def complete_elliptic_k(k):
    """Complete elliptic integral of the first kind ``K(k)`` via arithmetic-geometric mean."""
    k = _finite(k, "k", nonnegative=True)
    if k >= 1.0:
        raise ValueError("k must be in [0, 1)")
    a = 1.0
    b = math.sqrt(1.0 - k * k)
    for _ in range(32):
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        if abs(a_next - b_next) <= 1e-15 * a_next:
            a = a_next
            break
        a, b = a_next, b_next
    return math.pi / (2.0 * a)


def exact_period(length, amplitude, a=0.0, g=9.80665):
    """Exact large-amplitude period ``4 * sqrt(length / g_eff) * K(sin(amplitude / 2))``."""
    length = _finite(length, "length", positive=True)
    amplitude = _finite(amplitude, "amplitude", nonnegative=True)
    if amplitude >= math.pi:
        raise ValueError("amplitude must be in [0, pi)")
    g_eff, _ = apparent_gravity(a=a, g=g)
    if amplitude == 0.0:
        return small_angle_period(length, a=a, g=g)
    k = math.sin(0.5 * amplitude)
    return 4.0 * math.sqrt(length / g_eff) * complete_elliptic_k(k)


def harmonic_angle(t, length, amplitude, a=0.0, g=9.80665, phase=0.0):
    """Small-angle harmonic position ``alpha + amplitude * cos(omega_eff * t + phase)``."""
    t = _finite(t, "t")
    length = _finite(length, "length", positive=True)
    amplitude = _finite(amplitude, "amplitude", nonnegative=True)
    phase = _finite(phase, "phase")
    g_eff, alpha = apparent_gravity(a=a, g=g)
    omega_eff = math.sqrt(g_eff / length)
    return alpha + amplitude * math.cos(omega_eff * t + phase)


def harmonic_time_to_angle(theta, length, amplitude, a=0.0, g=9.80665):
    """First non-negative time in ``[0, T/2]`` reaching ``theta`` from ``alpha + amplitude`` via arccos."""
    theta = _finite(theta, "theta")
    length = _finite(length, "length", positive=True)
    amplitude = _finite(amplitude, "amplitude", positive=True)
    g_eff, alpha = apparent_gravity(a=a, g=g)
    ratio = (theta - alpha) / amplitude
    if abs(ratio) > 1.0 + 1e-12:
        raise ValueError("theta lies outside [alpha - amplitude, alpha + amplitude]")
    ratio = max(-1.0, min(1.0, ratio))
    omega_eff = math.sqrt(g_eff / length)
    return math.acos(ratio) / omega_eff


def separatrix_state(t, length, a=0.0, g=9.80665):
    """Exact critical (separatrix) trajectory reaching ``alpha + pi`` as ``t -> +inf`` via ``tanh`` / ``arcsin``."""
    t = _finite(t, "t")
    length = _finite(length, "length", positive=True)
    g_eff, alpha = apparent_gravity(a=a, g=g)
    omega_eff = math.sqrt(g_eff / length)
    tau = omega_eff * t
    th = math.tanh(tau)
    sech = 1.0 / math.cosh(tau)
    theta = alpha + 2.0 * math.asin(th)
    omega = 2.0 * omega_eff * sech
    alpha_dd = -(omega_eff * omega_eff) * math.sin(theta - alpha)
    return {"theta": theta, "omega": omega, "alpha_dd": alpha_dd, "equilibrium": alpha}


def angular_acceleration(theta, length, a=0.0, g=9.80665):
    """Exact polar Euler-Lagrange equation ``-(g_eff / length) * sin(theta - alpha)``."""
    theta = _finite(theta, "theta")
    length = _finite(length, "length", positive=True)
    g_eff, alpha = apparent_gravity(a=a, g=g)
    return -(g_eff / length) * math.sin(theta - alpha)


def cart_forces(cart_mass, bob_mass, length, a, theta, omega=0.0, g=9.80665):
    """Cart driving force ``F`` and string tension ``T`` at state ``(theta, omega)``."""
    cart_mass = _finite(cart_mass, "cart_mass", positive=True)
    bob_mass = _finite(bob_mass, "bob_mass", positive=True)
    length = _finite(length, "length", positive=True)
    a = _finite(a, "a")
    theta = _finite(theta, "theta")
    omega = _finite(omega, "omega")
    g = _finite(g, "g", positive=True)
    theta_dd = angular_acceleration(theta, length, a=a, g=g)
    tension = bob_mass * (g * math.cos(theta) + a * math.sin(theta) + length * omega * omega)
    driving_force = (cart_mass + bob_mass) * a - bob_mass * length * (
        theta_dd * math.cos(theta) - omega * omega * math.sin(theta)
    )
    return {
        "driving_force": driving_force,
        "tension": tension,
        "theta_dd": theta_dd,
    }


def simulate_rk4(length, theta0, omega0=0.0, a=0.0, g=9.80665, dt=1e-3, steps=1000):
    """Integrate the exact polar equation of motion with fixed-step RK4."""
    length = _finite(length, "length", positive=True)
    theta = _finite(theta0, "theta0")
    omega = _finite(omega0, "omega0")
    dt = _finite(dt, "dt", positive=True)
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    g_eff, alpha = apparent_gravity(a=a, g=g)
    history = [(0.0, theta, omega)]
    for step in range(1, steps + 1):
        k1_t = omega
        k1_w = -(g_eff / length) * math.sin(theta - alpha)
        k2_t = omega + 0.5 * dt * k1_w
        k2_w = -(g_eff / length) * math.sin(theta + 0.5 * dt * k1_t - alpha)
        k3_t = omega + 0.5 * dt * k2_w
        k3_w = -(g_eff / length) * math.sin(theta + 0.5 * dt * k2_t - alpha)
        k4_t = omega + dt * k3_w
        k4_w = -(g_eff / length) * math.sin(theta + dt * k3_t - alpha)
        theta += (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        omega += (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        history.append((step * dt, theta, omega))
    return history

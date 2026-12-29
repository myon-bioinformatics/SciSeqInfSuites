"""Independent inverted-pendulum simultaneous-stop reference (stdlib only).

Models the linearized small-angle inverted pendulum on a cart (2019 UTokyo
Physics Q1 Part II): l * d^2(theta)/dt^2 = g * theta - a(t). Computes the
exact intermediate tilt theta_1 = theta_0 * T1 / (T1 + T2) and the two-phase
cosine trajectory that brings both rod and cart to rest simultaneously.
"""

import math

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2
from ssislib.math_primitives import harmonic_basis, hill_saturation
from ssislib.vacuum_validation import _finite


def stop_tilt_ratio(t1=1.0, t2=1.0):
    """Return theta_1 / theta_0 so the cart velocity returns to 0 at t = t1 + t2."""
    t1 = _finite(t1, "t1", positive=True)
    t2 = _finite(t2, "t2", positive=True)
    return hill_saturation(t1, t2)


def pendulum_stop_trajectory(theta0, length, *, g=STANDARD_GRAVITY_MPS2, half_period=0.5, steps_per_phase=20):
    """Return analytic (t, theta, cart_accel, cart_vel) for equal-phase T1 = T2 = half_period."""
    theta0 = _finite(theta0, "theta0", positive=True)
    length = _finite(length, "length", positive=True)
    g = _finite(g, "g", positive=True)
    half_period = _finite(half_period, "half_period", positive=True)
    if type(steps_per_phase) is not int or steps_per_phase < 2:
        raise ValueError("steps_per_phase must be an integer >= 2")

    theta1 = 0.5 * theta0
    omega = math.pi / half_period
    t_vals, th_vals, a_vals, v_vals = [], [], [], []

    # Each phase starts at rest in angle. Sample the shared boundary once.
    v_start = 0.0
    for phase, (start, end) in enumerate(((theta0, -theta1), (-theta1, 0.0))):
        center = 0.5 * (start + end)
        amplitude = 0.5 * (start - end)
        for i in range(1 if phase else 0, steps_per_phase + 1):
            dt = half_period * (i / steps_per_phase)
            cosine, sine, integral = harmonic_basis(omega, dt)
            if i == steps_per_phase:
                # sin(pi) is exactly zero at a prescribed half-period boundary.
                cosine, sine, integral = -1.0, 0.0, 0.0
            offset = amplitude * cosine
            theta = end if i == steps_per_phase else center + offset
            t_vals.append(phase * half_period + dt)
            th_vals.append(theta)
            a_vals.append(g * theta + length * omega**2 * offset)
            v_vals.append(v_start + g * center * dt
                          + amplitude * (g * integral + length * omega * sine))
        v_start = v_vals[-1]

    return {
        "theta1": theta1,
        "t": t_vals,
        "theta": th_vals,
        "cart_accel": a_vals,
        "cart_vel": v_vals,
        "final_theta": th_vals[-1],
        "final_cart_vel": v_vals[-1],
    }

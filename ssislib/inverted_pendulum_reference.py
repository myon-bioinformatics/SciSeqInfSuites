"""Independent inverted-pendulum simultaneous-stop reference (stdlib only).

Models the linearized small-angle inverted pendulum on a cart (2019 UTokyo
Physics Q1 Part II): l * d^2(theta)/dt^2 = g * theta - a(t). Computes the
exact intermediate tilt theta_1 = theta_0 * T1 / (T1 + T2) and the two-phase
cosine trajectory that brings both rod and cart to rest simultaneously.
"""

import math


def _finite(value, name, *, positive=False, nonnegative=False):
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if (positive and value <= 0) or (nonnegative and value < 0):
        raise ValueError(f"{name} is out of range")
    return value


def stop_tilt_ratio(t1=1.0, t2=1.0):
    """Return theta_1 / theta_0 so the cart velocity returns to 0 at t = t1 + t2."""
    t1 = _finite(t1, "t1", positive=True)
    t2 = _finite(t2, "t2", positive=True)
    return t1 / (t1 + t2)


def pendulum_stop_trajectory(theta0, length, *, g=9.80665, half_period=0.5, steps_per_phase=20):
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

    # Phase 1: theta0 -> -theta1
    c1 = 0.5 * (theta0 - theta1)
    amp1 = 0.5 * (theta0 + theta1)
    for i in range(steps_per_phase + 1):
        t = half_period * i / steps_per_phase
        th = c1 + amp1 * math.cos(omega * t)
        th_dd = -amp1 * (omega ** 2) * math.cos(omega * t)
        a = g * th - length * th_dd
        v = g * c1 * t + (g * amp1 / omega + length * amp1 * omega) * math.sin(omega * t)
        t_vals.append(t)
        th_vals.append(th)
        a_vals.append(a)
        v_vals.append(v)

    v_mid = g * c1 * half_period
    # Phase 2: -theta1 -> 0
    c2 = -0.5 * theta1
    amp2 = -0.5 * theta1
    for i in range(1, steps_per_phase + 1):
        dt = half_period * i / steps_per_phase
        t = half_period + dt
        th = c2 + amp2 * math.cos(omega * dt)
        th_dd = -amp2 * (omega ** 2) * math.cos(omega * dt)
        a = g * th - length * th_dd
        v = v_mid + g * c2 * dt + (g * amp2 / omega + length * amp2 * omega) * math.sin(omega * dt)
        t_vals.append(t)
        th_vals.append(th)
        a_vals.append(a)
        v_vals.append(v)

    return {
        "theta1": theta1,
        "t": t_vals,
        "theta": th_vals,
        "cart_accel": a_vals,
        "cart_vel": v_vals,
        "final_theta": th_vals[-1],
        "final_cart_vel": v_vals[-1],
    }

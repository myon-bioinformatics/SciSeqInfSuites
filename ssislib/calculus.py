"""General numerical calculus & ODE helpers (stdlib only).

Provides reusable central-difference derivatives, composite trapezoidal/Simpson
definite integrals, cumulative discrete integration, and RK4 ODE stepping so
physics and engineering consumers do not need to hand-roll calculus per problem.
"""

from __future__ import annotations

from itertools import islice

from ssislib.vacuum_validation import _finite


def derivative(fn, x, *, h=1e-6):
    """Return central-difference first derivative (f(x+h) - f(x-h)) / (2h)."""
    x0 = _finite(x, "x")
    step = _finite(h, "h", positive=True)
    return (_finite(fn(x0 + step), "f(x+h)") - _finite(fn(x0 - step), "f(x-h)")) / (2.0 * step)


def second_derivative(fn, x, *, h=1e-4):
    """Return central-difference second derivative (f(x+h) - 2f(x) + f(x-h)) / h^2."""
    x0 = _finite(x, "x")
    step = _finite(h, "h", positive=True)
    fp = _finite(fn(x0 + step), "f(x+h)")
    f0 = _finite(fn(x0), "f(x)")
    fm = _finite(fn(x0 - step), "f(x-h)")
    return (fp - 2.0 * f0 + fm) / (step * step)


def integrate_trapezoid(fn, a, b, *, steps=200):
    """Return composite trapezoidal integral of fn over [a, b]."""
    lo = _finite(a, "a")
    hi = _finite(b, "b")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if lo == hi:
        return 0.0
    h = (hi - lo) / steps
    total = 0.5 * (_finite(fn(lo), "f(a)") + _finite(fn(hi), "f(b)"))
    for i in range(1, steps):
        total += _finite(fn(lo + i * h), f"f(x[{i}])")
    return total * h


def integrate_simpson(fn, a, b, *, steps=200):
    """Return composite Simpson integral of fn over [a, b] (steps must be even)."""
    lo = _finite(a, "a")
    hi = _finite(b, "b")
    if type(steps) is not int or steps < 2 or steps % 2 != 0:
        raise ValueError("steps must be a positive even integer")
    if lo == hi:
        return 0.0
    h = (hi - lo) / steps
    total = _finite(fn(lo), "f(a)") + _finite(fn(hi), "f(b)")
    for i in range(1, steps):
        weight = 4.0 if i % 2 == 1 else 2.0
        total += weight * _finite(fn(lo + i * h), f"f(x[{i}])")
    return total * h / 3.0


def cumulative_integral(xs, ys):
    """Return cumulative trapezoidal integral at each sample point."""
    xs = [_finite(v, f"xs[{i}]") for i, v in enumerate(xs)]
    ys = [_finite(v, f"ys[{i}]") for i, v in enumerate(ys)]
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be non-empty and equal length")
    out = [0.0]
    for i in range(1, len(xs)):
        dx = xs[i] - xs[i - 1]
        out.append(out[-1] + 0.5 * (ys[i - 1] + ys[i]) * dx)
    return out


def solve_ode_rk4(rhs, t0, y0, t1, *, steps=100):
    """Integrate y' = rhs(t, y) from t0 to t1 using 4th-order Runge-Kutta with matching finite slopes."""
    t_start = _finite(t0, "t0")
    t_end = _finite(t1, "t1")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    y = [_finite(v, f"y0[{i}]") for i, v in enumerate(y0)]
    if not y:
        raise ValueError("y0 must be non-empty")

    dt = _finite((t_end - t_start) / steps, "RK4 time step")
    t = t_start
    times = [t]
    states = [list(y)]
    dim = len(y)

    def slope(stage, time, state):
        time = _finite(time, f"{stage} time")
        state = [_finite(v, f"{stage} state[{j}]") for j, v in enumerate(state)]
        result = list(islice(rhs(time, state), dim + 1))
        if len(result) != dim:
            raise ValueError(f"{stage}: rhs must return {dim} components")
        return [_finite(v, f"{stage}[{j}]") for j, v in enumerate(result)]

    for _ in range(steps):
        k1 = slope("k1", t, y)
        k2 = slope("k2", t + 0.5 * dt, [y[j] + 0.5 * dt * k1[j] for j in range(dim)])
        k3 = slope("k3", t + 0.5 * dt, [y[j] + 0.5 * dt * k2[j] for j in range(dim)])
        k4 = slope("k4", t + dt, [y[j] + dt * k3[j] for j in range(dim)])
        y = [
            _finite(y[j] + (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]),
                    f"RK4 result[{j}]")
            for j in range(dim)
        ]
        t += dt
        times.append(t)
        states.append(list(y))

    return {"t": times, "y": states}

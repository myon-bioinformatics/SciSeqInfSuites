"""Closed-form Fourier-mode reference for 1D heat diffusion with Dirichlet zero boundaries."""

import math

from ssislib.math_primitives import first_order_relaxation
from ssislib.vacuum_validation import _finite


def heat_diffusion_1d_mode(
    time_s: float,
    *,
    length_m: float = 1.0,
    diffusivity_m2_s: float = 1.0e-4,
    t_amp_k: float = 100.0,
    mode_n: int = 1,
) -> dict[str, float]:
    """Return exact peak temperature and decay time constant for mode n."""
    t = _finite(time_s, "time_s", nonnegative=True)
    length = _finite(length_m, "length_m", positive=True)
    alpha = _finite(diffusivity_m2_s, "diffusivity_m2_s", positive=True)
    amp = _finite(t_amp_k, "t_amp_k")
    if isinstance(mode_n, bool) or not isinstance(mode_n, int) or mode_n <= 0:
        raise ValueError("mode_n must be a positive integer")

    k_n = (mode_n * math.pi) / length
    decay_rate = alpha * k_n * k_n
    tau = 1.0 / decay_rate
    peak_t = first_order_relaxation(amp, 0.0, decay_rate, t)

    return {
        "time_s": t,
        "tau_s": tau,
        "peak_temperature_k": peak_t,
    }

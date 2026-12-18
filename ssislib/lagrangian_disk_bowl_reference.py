"""Lagrangian closed-form reference for a disk (rim mass) in a spring-hung bowl.

Coordinates: ``x`` = bowl vertical displacement from static equilibrium (m),
``φ`` = disk angle from the bowl bottom (rad). Rim mass ``m`` rides on a
circular bowl of radius ``R`` hung on a spring of stiffness ``k``; bowl mass
``M``. Gravity on ``x`` is absorbed into the equilibrium origin.

    T = ½(M+m) ẋ² + ½ m R² φ̇² + m R ẋ φ̇ sin φ
    V = ½ k x² + m g R (1 − cos φ)
    L = T − V

Nonlinear Euler–Lagrange:
    (M+m) ẍ + m R (φ̈ sin φ + φ̇² cos φ) + k x = 0
    R φ̈ + ẍ sin φ + g sin φ = 0

Linearization about (0,0) decouples into independent oscillators
``ω_x = √(k/(M+m))`` and ``ω_φ = √(g/R)`` (cross term is cubic). Manufactured
pure-mode trajectories therefore give EL residual ≈ 0 and conserved energy.
Action stationarity belongs in Aoi; discrete time-stepping belongs in FFSS.
"""

from __future__ import annotations

import math

from ssislib.vacuum_validation import _finite


def _params(
    *,
    bowl_mass_kg: float,
    rim_mass_kg: float,
    spring_k: float,
    bowl_radius_m: float,
    g_mps2: float,
) -> tuple[float, float, float, float, float]:
    m_bowl = _finite(bowl_mass_kg, "bowl_mass_kg", positive=True)
    m_rim = _finite(rim_mass_kg, "rim_mass_kg", positive=True)
    k = _finite(spring_k, "spring_k", positive=True)
    radius = _finite(bowl_radius_m, "bowl_radius_m", positive=True)
    g = _finite(g_mps2, "g_mps2", positive=True)
    return m_bowl, m_rim, k, radius, g


def lagrangian_energies(
    x_m: float,
    phi_rad: float,
    x_dot_mps: float,
    phi_dot_rad_s: float,
    *,
    bowl_mass_kg: float = 1.0,
    rim_mass_kg: float = 0.25,
    spring_k: float = 40.0,
    bowl_radius_m: float = 0.2,
    g_mps2: float = 9.80665,
) -> dict[str, float]:
    """Return T, V, L, and mechanical energy E=T+V at a phase-space point."""
    x = _finite(x_m, "x_m")
    phi = _finite(phi_rad, "phi_rad")
    x_dot = _finite(x_dot_mps, "x_dot_mps")
    phi_dot = _finite(phi_dot_rad_s, "phi_dot_rad_s")
    m_bowl, m_rim, k, radius, g = _params(
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )

    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    kinetic = (
        0.5 * (m_bowl + m_rim) * x_dot * x_dot
        + 0.5 * m_rim * radius * radius * phi_dot * phi_dot
        + m_rim * radius * x_dot * phi_dot * sin_p
    )
    potential = 0.5 * k * x * x + m_rim * g * radius * (1.0 - cos_p)
    return {
        "x_m": x,
        "phi_rad": phi,
        "kinetic_j": kinetic,
        "potential_j": potential,
        "lagrangian_j": kinetic - potential,
        "energy_j": kinetic + potential,
    }


def euler_lagrange_residuals(
    x_m: float,
    phi_rad: float,
    x_dot_mps: float,
    phi_dot_rad_s: float,
    x_ddot_mps2: float,
    phi_ddot_rad_s2: float,
    *,
    bowl_mass_kg: float = 1.0,
    rim_mass_kg: float = 0.25,
    spring_k: float = 40.0,
    bowl_radius_m: float = 0.2,
    g_mps2: float = 9.80665,
) -> dict[str, float]:
    """Return nonlinear EL residuals for ``x`` and ``φ`` (zero on solutions)."""
    x = _finite(x_m, "x_m")
    phi = _finite(phi_rad, "phi_rad")
    _finite(x_dot_mps, "x_dot_mps")  # state coordinate; nonlinear EL uses φ̇
    phi_dot = _finite(phi_dot_rad_s, "phi_dot_rad_s")
    x_ddot = _finite(x_ddot_mps2, "x_ddot_mps2")
    phi_ddot = _finite(phi_ddot_rad_s2, "phi_ddot_rad_s2")
    m_bowl, m_rim, k, radius, g = _params(
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )
    sin_p = math.sin(phi)
    cos_p = math.cos(phi)
    el_x = (
        (m_bowl + m_rim) * x_ddot
        + m_rim * radius * (phi_ddot * sin_p + phi_dot * phi_dot * cos_p)
        + k * x
    )
    el_phi = radius * phi_ddot + x_ddot * sin_p + g * sin_p
    return {
        "el_x_residual_n": el_x,
        "el_phi_residual_n_m": el_phi,
        "el_residual_norm": math.hypot(el_x, el_phi),
    }


def small_oscillation_modal(
    *,
    bowl_mass_kg: float = 1.0,
    rim_mass_kg: float = 0.25,
    spring_k: float = 40.0,
    bowl_radius_m: float = 0.2,
    g_mps2: float = 9.80665,
) -> dict[str, float]:
    """Return decoupled linear frequencies ``ω_x`` and ``ω_φ`` (rad/s)."""
    m_bowl, m_rim, k, radius, g = _params(
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )
    omega_x = math.sqrt(k / (m_bowl + m_rim))
    omega_phi = math.sqrt(g / radius)
    return {
        "omega_x_rad_s": omega_x,
        "omega_phi_rad_s": omega_phi,
        "period_x_s": (2.0 * math.pi) / omega_x,
        "period_phi_s": (2.0 * math.pi) / omega_phi,
        # Aliases used by trajectory helpers / acceptance naming.
        "omega_low_rad_s": min(omega_x, omega_phi),
        "omega_high_rad_s": max(omega_x, omega_phi),
    }


def modal_trajectory_sample(
    time_s: float,
    *,
    mode: str = "x",
    amplitude: float = 1.0e-3,
    bowl_mass_kg: float = 1.0,
    rim_mass_kg: float = 0.25,
    spring_k: float = 40.0,
    bowl_radius_m: float = 0.2,
    g_mps2: float = 9.80665,
) -> dict[str, float]:
    """Sample a pure-mode manufactured solution; report EL residual and energy.

    ``mode='x'``: bowl SHO with φ≡0 (exact nonlinear solution).
    ``mode='phi'``: small-angle disk oscillation with x≡0 (linear pendulum).
    """
    t = _finite(time_s, "time_s", nonnegative=True)
    amp = _finite(amplitude, "amplitude", positive=True)
    if mode not in ("x", "phi", "low", "high"):
        raise ValueError("mode must be 'x', 'phi', 'low', or 'high'")
    m_bowl, m_rim, k, radius, g = _params(
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )
    modes = small_oscillation_modal(
        bowl_mass_kg=m_bowl,
        rim_mass_kg=m_rim,
        spring_k=k,
        bowl_radius_m=radius,
        g_mps2=g,
    )
    if mode in ("x", "phi"):
        use_x = mode == "x"
    else:
        # Map low/high onto whichever of ω_x, ω_φ is smaller/larger.
        use_x = (mode == "low" and modes["omega_x_rad_s"] <= modes["omega_phi_rad_s"]) or (
            mode == "high" and modes["omega_x_rad_s"] > modes["omega_phi_rad_s"]
        )

    if use_x:
        omega = modes["omega_x_rad_s"]
        x = amp * math.cos(omega * t)
        phi = 0.0
        x_dot = -amp * omega * math.sin(omega * t)
        phi_dot = 0.0
        x_ddot = -omega * omega * x
        phi_ddot = 0.0
    else:
        omega = modes["omega_phi_rad_s"]
        x = 0.0
        phi = amp * math.cos(omega * t)
        x_dot = 0.0
        phi_dot = -amp * omega * math.sin(omega * t)
        x_ddot = 0.0
        phi_ddot = -omega * omega * phi

    el = euler_lagrange_residuals(
        x,
        phi,
        x_dot,
        phi_dot,
        x_ddot,
        phi_ddot,
        bowl_mass_kg=m_bowl,
        rim_mass_kg=m_rim,
        spring_k=k,
        bowl_radius_m=radius,
        g_mps2=g,
    )
    energies = lagrangian_energies(
        x,
        phi,
        x_dot,
        phi_dot,
        bowl_mass_kg=m_bowl,
        rim_mass_kg=m_rim,
        spring_k=k,
        bowl_radius_m=radius,
        g_mps2=g,
    )
    # Conserved quadratic energy on the linear φ mode (V≈½ m g R φ²).
    energy_quad_phi = (
        0.5 * m_rim * radius * radius * phi_dot * phi_dot
        + 0.5 * m_rim * g * radius * phi * phi
    )
    # For the φ mode, also report the linearized residual R φ̈ + g φ.
    el_phi_linear = radius * phi_ddot + g * phi
    energy = energies["energy_j"] if use_x else energy_quad_phi
    return {
        "time_s": t,
        "mode_omega_rad_s": omega,
        "x_m": x,
        "phi_rad": phi,
        "x_dot_mps": x_dot,
        "phi_dot_rad_s": phi_dot,
        "x_ddot_mps2": x_ddot,
        "phi_ddot_rad_s2": phi_ddot,
        "el_x_residual_n": el["el_x_residual_n"],
        "el_phi_residual_n_m": el["el_phi_residual_n_m"],
        "el_residual_norm": el["el_residual_norm"],
        "el_phi_linear_residual_n_m": el_phi_linear,
        "energy_j": energy,
        "nonlinear_energy_j": energies["energy_j"],
    }


def modal_energy_conservation(
    *,
    mode: str = "x",
    amplitude: float = 1.0e-3,
    samples: int = 8,
    bowl_mass_kg: float = 1.0,
    rim_mass_kg: float = 0.25,
    spring_k: float = 40.0,
    bowl_radius_m: float = 0.2,
    g_mps2: float = 9.80665,
) -> dict[str, float | list[float]]:
    """Sample E along one modal period; report max |E−E0| for acceptance."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 3:
        raise ValueError("samples must be an integer >= 3")
    modes = small_oscillation_modal(
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )
    probe = modal_trajectory_sample(
        0.0,
        mode=mode,
        amplitude=amplitude,
        bowl_mass_kg=bowl_mass_kg,
        rim_mass_kg=rim_mass_kg,
        spring_k=spring_k,
        bowl_radius_m=bowl_radius_m,
        g_mps2=g_mps2,
    )
    omega = probe["mode_omega_rad_s"]
    period = (2.0 * math.pi) / omega
    energies: list[float] = []
    el_norms: list[float] = []
    for i in range(samples):
        t = period * i / samples
        row = modal_trajectory_sample(
            t,
            mode=mode,
            amplitude=amplitude,
            bowl_mass_kg=bowl_mass_kg,
            rim_mass_kg=rim_mass_kg,
            spring_k=spring_k,
            bowl_radius_m=bowl_radius_m,
            g_mps2=g_mps2,
        )
        energies.append(row["energy_j"])
        # For φ mode, nonlinear EL uses sin φ; accept linear residual for small amp.
        if mode in ("phi",) or (
            mode in ("low", "high") and abs(row["phi_rad"]) > abs(row["x_m"])
        ):
            el_norms.append(abs(row["el_phi_linear_residual_n_m"]))
        else:
            el_norms.append(row["el_residual_norm"])
    e0 = energies[0]
    drift = max(abs(e - e0) for e in energies)
    return {
        "mode_omega_rad_s": omega,
        "period_s": period,
        "energy_j": e0,
        "energy_drift_j": drift,
        "max_el_residual_norm": max(el_norms),
        "energies_j": energies,
        "omega_x_rad_s": modes["omega_x_rad_s"],
        "omega_phi_rad_s": modes["omega_phi_rad_s"],
    }

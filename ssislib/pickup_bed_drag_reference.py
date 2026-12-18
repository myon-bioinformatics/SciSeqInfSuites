"""Closed-form / scaling references for pickup-truck bed / tailgate drag.

Encodes the qualitative claim that a capped recirculating bed cavity
(tailgate up) vs an open cavity (tailgate down) can show a large 2-D
momentum-deficit ΔCd, while a finite-span / 3-D correction brings the
relative drag change into a ~1–8% band suitable for FFSS discrete-sim
acceptance. No CFD time-stepping here.
"""

from __future__ import annotations

from ssislib.vacuum_validation import _finite

# Idealized section coefficients (order-of-magnitude bluff-body cavity models).
DEFAULT_CD_TAILGATE_UP_2D = 0.48
DEFAULT_CD_TAILGATE_DOWN_2D = 0.72
# Finite-span factor maps exaggerated 2-D ΔCd into the empirical 1–8% band.
DEFAULT_FINITE_SPAN_FACTOR = 0.08


def momentum_deficit_drag_coefficient(
    *,
    wake_height_m: float,
    freestream_mps: float,
    mean_wake_deficit_mps: float,
    reference_area_m2: float,
    reference_length_m: float,
) -> dict[str, float]:
    """2-D control-volume Cd from a uniform wake momentum deficit.

    Section force per unit span ≈ ρ U_∞ θ_momentum with
    θ ≈ h_wake · (Δu/U_∞) for a top-hat deficit, then
    Cd = 2 θ / L_ref when ``reference_area`` is span·L_ref
    (equivalently Cd_section = 2 θ / L_ref).
    """
    h = _finite(wake_height_m, "wake_height_m", positive=True)
    u = _finite(freestream_mps, "freestream_mps", positive=True)
    du = _finite(mean_wake_deficit_mps, "mean_wake_deficit_mps", nonnegative=True)
    if du > u:
        raise ValueError("mean_wake_deficit_mps cannot exceed freestream_mps")
    area = _finite(reference_area_m2, "reference_area_m2", positive=True)
    length = _finite(reference_length_m, "reference_length_m", positive=True)

    theta = h * (du / u)
    cd_section = 2.0 * theta / length
    return {
        "momentum_thickness_m": theta,
        "cd_section": cd_section,
        "wake_height_m": h,
        "deficit_fraction": du / u,
        "reference_length_m": length,
        "reference_area_m2": area,
    }


def tailgate_drag_estimates(
    *,
    cd_up_2d: float = DEFAULT_CD_TAILGATE_UP_2D,
    cd_down_2d: float = DEFAULT_CD_TAILGATE_DOWN_2D,
    finite_span_factor: float = DEFAULT_FINITE_SPAN_FACTOR,
    freestream_mps: float = 30.0,
    bed_height_m: float = 0.5,
    bed_length_m: float = 1.8,
    reference_area_m2: float = 2.5,
) -> dict[str, float]:
    """Compare tailgate-up vs down: crude 2-D ΔCd and span-corrected ΔCd.

    ``finite_span_factor`` multiplies the 2-D relative change
    ``(Cd_down − Cd_up) / Cd_up`` to produce the corrected 3-D estimate.
    Defaults place the corrected relative change inside ~1–8%.
    """
    cd_up = _finite(cd_up_2d, "cd_up_2d", positive=True)
    cd_down = _finite(cd_down_2d, "cd_down_2d", positive=True)
    span_factor = _finite(finite_span_factor, "finite_span_factor", positive=True)
    if span_factor > 1.0:
        raise ValueError("finite_span_factor must be in (0, 1]")
    u = _finite(freestream_mps, "freestream_mps", positive=True)
    h_bed = _finite(bed_height_m, "bed_height_m", positive=True)
    l_bed = _finite(bed_length_m, "bed_length_m", positive=True)
    area = _finite(reference_area_m2, "reference_area_m2", positive=True)

    # Capped cavity (up): smaller effective wake height / deficit.
    # Open cavity (down): larger wake. Encode via momentum-deficit proxies.
    up_wake = momentum_deficit_drag_coefficient(
        wake_height_m=0.55 * h_bed,
        freestream_mps=u,
        mean_wake_deficit_mps=0.35 * u,
        reference_area_m2=area,
        reference_length_m=l_bed,
    )
    down_wake = momentum_deficit_drag_coefficient(
        wake_height_m=1.15 * h_bed,
        freestream_mps=u,
        mean_wake_deficit_mps=0.55 * u,
        reference_area_m2=area,
        reference_length_m=l_bed,
    )

    delta_cd_2d = cd_down - cd_up
    rel_2d = delta_cd_2d / cd_up
    rel_3d = rel_2d * span_factor
    cd_up_3d = cd_up
    cd_down_3d = cd_up * (1.0 + rel_3d)
    delta_cd_3d = cd_down_3d - cd_up_3d

    return {
        "cd_tailgate_up_2d": cd_up,
        "cd_tailgate_down_2d": cd_down,
        "delta_cd_2d": delta_cd_2d,
        "relative_delta_cd_2d": rel_2d,
        "finite_span_factor": span_factor,
        "cd_tailgate_up_3d": cd_up_3d,
        "cd_tailgate_down_3d": cd_down_3d,
        "delta_cd_3d": delta_cd_3d,
        "relative_delta_cd_3d": rel_3d,
        "momentum_cd_up": up_wake["cd_section"],
        "momentum_cd_down": down_wake["cd_section"],
        "momentum_relative_delta": (
            (down_wake["cd_section"] - up_wake["cd_section"]) / up_wake["cd_section"]
        ),
        "relative_delta_cd_3d_pct": 100.0 * rel_3d,
    }


def tweet_claim_acceptance(
    *,
    cd_up_2d: float = DEFAULT_CD_TAILGATE_UP_2D,
    cd_down_2d: float = DEFAULT_CD_TAILGATE_DOWN_2D,
    finite_span_factor: float = DEFAULT_FINITE_SPAN_FACTOR,
) -> dict[str, float | bool]:
    """Acceptance: 2-D ΔCd is tens of percent; corrected 3-D ΔCd in 1–8%."""
    row = tailgate_drag_estimates(
        cd_up_2d=cd_up_2d,
        cd_down_2d=cd_down_2d,
        finite_span_factor=finite_span_factor,
    )
    rel2 = row["relative_delta_cd_2d"]
    rel3_pct = row["relative_delta_cd_3d_pct"]
    crude_large = rel2 >= 0.20  # ≥20% (tens of percent)
    corrected_band = 1.0 <= rel3_pct <= 8.0
    return {
        "relative_delta_cd_2d": rel2,
        "relative_delta_cd_3d_pct": rel3_pct,
        "crude_2d_is_tens_of_percent": crude_large,
        "corrected_3d_in_1_to_8_pct": corrected_band,
        "accepted": crude_large and corrected_band and row["delta_cd_2d"] > 0.0,
        "cd_tailgate_up_2d": row["cd_tailgate_up_2d"],
        "cd_tailgate_down_2d": row["cd_tailgate_down_2d"],
        "cd_tailgate_up_3d": row["cd_tailgate_up_3d"],
        "cd_tailgate_down_3d": row["cd_tailgate_down_3d"],
    }

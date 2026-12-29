"""Closed-form shoulder biomechanics and medical-imaging reference (stdlib only).

Source: the nabe_ai_dev_pt video "shoulder movement verification app"
(https://x.com/nabe_ai_dev_pt/status/2136456780381372462), which shows the
scapulohumeral rhythm (about 2.7:1 at 170 degrees of elevation with 62 degrees
of scapular upward rotation), CT and MRI T1/T2 sections with the
cross-sectional areas of six upper-arm muscles, a computed radiograph and
agonist EMG.

Provided closed forms:

1. Scapulohumeral rhythm: total humeral elevation = glenohumeral (GH)
   elevation + scapulothoracic (ST) upward rotation; total-to-ST and GH-to-ST
   ratios, and the decomposition of a total elevation into (GH, ST) for a
   given ratio. Ratio conventions are named explicitly in every function.
2. Static shoulder moment and reaction equilibrium: gravitational torque
   tau = m g r sin(theta), muscle force from moment equilibrium, optional
   moment shares for several muscles, and the humeral-head joint reaction
   split into compression and shear.
3. X-ray attenuation and CT: Beer-Lambert transmittance, Hounsfield units
   and linear window/level grayscale normalization with soft-tissue and bone
   window presets.
4. MRI spin-echo signal S = rho (1 - exp(-TR / T1)) exp(-TE / T2), a
   reference relaxation table and contrast helpers.
5. Maximum isometric force F_max = sigma PCSA with the six upper-arm muscle
   cross-sectional areas shown in the video.

All inputs must be finite real numbers (bool is rejected). Results are
deterministic. Angles are in degrees unless a name ends in _rad. The models
are planar, quasi-static textbook idealizations; they are not clinical
measurements and this module does not render images.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ssislib.exam_science_common import STANDARD_GRAVITY_MPS2

SOURCE_URL = "https://x.com/nabe_ai_dev_pt/status/2136456780381372462"

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _finite(value: object, name: str) -> float:
    """Return value as a finite float, rejecting bools and non-numbers."""
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)  # type: ignore[arg-type]
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _result(value: float, name: str) -> float:
    """Return a computed float, raising ValueError when it is not finite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} overflowed to a non-finite value")
    return value


def _non_negative(value: object, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _positive(value: object, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _product(name: str, *factors: float) -> float:
    """Multiply factors, raising ValueError on overflow."""
    result = 1.0
    for factor in factors:
        result *= factor
    return _result(result, name)


def _sequence(value: object, name: str) -> tuple:
    if type(value) not in (list, tuple):
        raise ValueError(f"{name} must be a list or tuple")
    return tuple(value)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 1. Scapulohumeral rhythm
# ---------------------------------------------------------------------------

VIDEO_PEAK_ELEVATION_DEG = 170.0
VIDEO_PEAK_SCAPULAR_UPWARD_ROTATION_DEG = 62.0

# Textbook 2:1 rhythm: GH : ST = 2 : 1, hence total : ST = 3 : 1.
TEXTBOOK_GH_TO_ST_RATIO = 2.0
TEXTBOOK_TOTAL_TO_ST_RATIO = 3.0


@dataclass(frozen=True)
class ScapulohumeralRhythm:
    """Rhythm ratios for one elevation posture.

    gh_to_st_ratio is GH / ST and total_to_st_ratio is total / ST; the two
    differ by exactly 1 because total = GH + ST.
    """

    total_elevation_deg: float
    gh_elevation_deg: float
    st_upward_rotation_deg: float
    total_to_st_ratio: float
    gh_to_st_ratio: float


@dataclass(frozen=True)
class ElevationDecomposition:
    """Total elevation split into glenohumeral and scapulothoracic parts."""

    total_elevation_deg: float
    gh_elevation_deg: float
    st_upward_rotation_deg: float


def _elevation_pair(
    total_elevation_deg: object, st_upward_rotation_deg: object
) -> tuple[float, float]:
    total = _non_negative(total_elevation_deg, "total_elevation_deg")
    st = _non_negative(st_upward_rotation_deg, "st_upward_rotation_deg")
    if st > total:
        raise ValueError("st_upward_rotation_deg must not exceed total_elevation_deg")
    return total, st


def glenohumeral_elevation_deg(
    total_elevation_deg: float, st_upward_rotation_deg: float
) -> float:
    """Return GH elevation = total elevation - ST upward rotation (degrees)."""
    total, st = _elevation_pair(total_elevation_deg, st_upward_rotation_deg)
    return total - st


def total_to_st_ratio(
    total_elevation_deg: float, st_upward_rotation_deg: float
) -> float:
    """Return total elevation / ST upward rotation (video: 170 / 62)."""
    total, st = _elevation_pair(total_elevation_deg, st_upward_rotation_deg)
    if st == 0.0:
        raise ValueError("st_upward_rotation_deg must be positive for a ratio")
    return _result(total / st, "total_to_st_ratio")


def gh_to_st_ratio(total_elevation_deg: float, st_upward_rotation_deg: float) -> float:
    """Return GH elevation / ST upward rotation (video: (170 - 62) / 62)."""
    total, st = _elevation_pair(total_elevation_deg, st_upward_rotation_deg)
    if st == 0.0:
        raise ValueError("st_upward_rotation_deg must be positive for a ratio")
    return _result((total - st) / st, "gh_to_st_ratio")


def scapulohumeral_rhythm(
    total_elevation_deg: float, st_upward_rotation_deg: float
) -> ScapulohumeralRhythm:
    """Return GH elevation and both rhythm ratios for one posture."""
    total, st = _elevation_pair(total_elevation_deg, st_upward_rotation_deg)
    return ScapulohumeralRhythm(
        total_elevation_deg=total,
        gh_elevation_deg=total - st,
        st_upward_rotation_deg=st,
        total_to_st_ratio=total_to_st_ratio(total, st),
        gh_to_st_ratio=gh_to_st_ratio(total, st),
    )


def video_peak_rhythm() -> ScapulohumeralRhythm:
    """Return the rhythm at the video peak: 170 degrees total, 62 degrees ST."""
    return scapulohumeral_rhythm(
        VIDEO_PEAK_ELEVATION_DEG, VIDEO_PEAK_SCAPULAR_UPWARD_ROTATION_DEG
    )


def decompose_elevation_by_gh_to_st_ratio(
    total_elevation_deg: float, gh_to_st_ratio_value: float
) -> ElevationDecomposition:
    """Split total elevation using a GH:ST ratio r = GH / ST (>= 0).

    ST = total / (1 + r) and GH = total - ST. The textbook 2:1 rhythm is
    r = 2, which gives ST = total / 3.
    """
    total = _non_negative(total_elevation_deg, "total_elevation_deg")
    r = _non_negative(gh_to_st_ratio_value, "gh_to_st_ratio_value")
    st = total / (1.0 + r)
    return ElevationDecomposition(total, total - st, st)


def decompose_elevation_by_total_to_st_ratio(
    total_elevation_deg: float, total_to_st_ratio_value: float
) -> ElevationDecomposition:
    """Split total elevation using a total:ST ratio q = total / ST (>= 1).

    ST = total / q and GH = total - ST. The textbook 2:1 GH:ST rhythm is
    q = 3. The video peak corresponds to q = 170 / 62.
    """
    total = _non_negative(total_elevation_deg, "total_elevation_deg")
    q = _finite(total_to_st_ratio_value, "total_to_st_ratio_value")
    if q < 1.0:
        raise ValueError("total_to_st_ratio_value must be at least 1")
    st = total / q
    return ElevationDecomposition(total, total - st, st)


# ---------------------------------------------------------------------------
# 2. Static shoulder moment and joint reaction equilibrium
# ---------------------------------------------------------------------------


def gravitational_torque_nm(
    mass_kg: float,
    lever_arm_m: float,
    elevation_from_vertical_deg: float,
    gravity_m_s2: float = STANDARD_GRAVITY_MPS2,
) -> float:
    """Return the gravity torque about the GH center, tau = m g r sin(theta).

    theta is the angle of the arm (joint center to the arm center of mass)
    from the downward vertical: 0 hanging at the side, 90 horizontal.
    """
    m = _non_negative(mass_kg, "mass_kg")
    r = _non_negative(lever_arm_m, "lever_arm_m")
    theta = _finite(elevation_from_vertical_deg, "elevation_from_vertical_deg")
    g = _positive(gravity_m_s2, "gravity_m_s2")
    return _product("gravitational torque", m, g, r, math.sin(math.radians(theta)))


def muscle_force_from_moment_n(torque_nm: float, moment_arm_m: float) -> float:
    """Return the muscle force F = tau / r_m balancing a joint torque."""
    tau = _finite(torque_nm, "torque_nm")
    arm = _positive(moment_arm_m, "moment_arm_m")
    return _result(tau / arm, "muscle force")


@dataclass(frozen=True)
class MuscleMomentShare:
    """One muscle balancing a share of the joint torque.

    moment_share is the fraction of the torque carried by this muscle. Shares
    of muscles acting together normally sum to 1; an antagonist is given a
    negative share and its co-contracting agonist a share above 1.
    """

    name: str
    moment_arm_m: float
    moment_share: float


@dataclass(frozen=True)
class MuscleForceShare:
    """Force of one muscle for its moment share."""

    name: str
    moment_arm_m: float
    moment_share: float
    force_n: float


def muscle_forces_by_moment_share(
    torque_nm: float,
    muscles: object,
    share_tolerance: float = 1e-9,
) -> tuple[MuscleForceShare, ...]:
    """Return F_i = share_i * tau / r_i for each MuscleMomentShare.

    The shares must sum to 1 within share_tolerance (absolute), so the
    muscles together balance the torque exactly.
    """
    tau = _finite(torque_nm, "torque_nm")
    tol = _non_negative(share_tolerance, "share_tolerance")
    items = _sequence(muscles, "muscles")
    if not items:
        raise ValueError("muscles must not be empty")
    checked = []
    for i, muscle in enumerate(items):
        if type(muscle) is not MuscleMomentShare:
            raise ValueError(f"muscles[{i}] must be a MuscleMomentShare")
        if type(muscle.name) is not str or not muscle.name:
            raise ValueError(f"muscles[{i}].name must be a non-empty string")
        arm = _positive(muscle.moment_arm_m, f"muscles[{i}].moment_arm_m")
        share = _finite(muscle.moment_share, f"muscles[{i}].moment_share")
        checked.append((muscle.name, arm, share))
    total_share = math.fsum(share for _, _, share in checked)
    if abs(total_share - 1.0) > tol:
        raise ValueError("moment shares must sum to 1")
    return tuple(
        MuscleForceShare(name, arm, share, _result(share * tau / arm, f"{name} force"))
        for name, arm, share in checked
    )


@dataclass(frozen=True)
class JointReaction:
    """Humeral-head joint reaction in glenoid-fixed axes.

    compression_n is positive when the head is pressed into the glenoid
    fossa; shear_n is positive when the head tends to slide superiorly along
    the glenoid plane. shear_to_compression_ratio is None when compression is
    zero.
    """

    reaction_x_n: float
    reaction_y_n: float
    compression_n: float
    shear_n: float
    magnitude_n: float
    shear_to_compression_ratio: float | None


def humeral_head_joint_reaction(
    muscle_force_n: float,
    muscle_pull_angle_deg: float,
    arm_weight_n: float,
    arm_weight_angle_deg: float,
) -> JointReaction:
    """Decompose the glenohumeral joint reaction into compression and shear.

    Glenoid-fixed axes: +x points laterally out of the glenoid fossa along
    the glenoid normal, +y points superiorly along the glenoid plane. Each
    angle is the direction of that force acting on the humerus, measured from
    +x toward +y. A vertical glenoid with gravity straight down has
    arm_weight_angle_deg = -90.

    Static balance gives the reaction of the glenoid on the humerus
    J = -(F_muscle + W). The force of the humerus on the glenoid is -J, so
    compression = -J_x = -(F_x + W_x) (positive into the fossa) and
    shear_n = -J_y = F_y + W_y (positive superior).
    """
    fm = _non_negative(muscle_force_n, "muscle_force_n")
    am = math.radians(_finite(muscle_pull_angle_deg, "muscle_pull_angle_deg"))
    w = _non_negative(arm_weight_n, "arm_weight_n")
    aw = math.radians(_finite(arm_weight_angle_deg, "arm_weight_angle_deg"))
    load_x = _result(fm * math.cos(am) + w * math.cos(aw), "joint load x")
    load_y = _result(fm * math.sin(am) + w * math.sin(aw), "joint load y")
    compression = -load_x if load_x != 0.0 else 0.0
    shear = load_y
    magnitude = _result(math.hypot(load_x, load_y), "joint reaction magnitude")
    ratio = None if compression == 0.0 else shear / compression
    return JointReaction(
        reaction_x_n=-load_x if load_x != 0.0 else 0.0,
        reaction_y_n=-load_y if load_y != 0.0 else 0.0,
        compression_n=compression,
        shear_n=shear,
        magnitude_n=magnitude,
        shear_to_compression_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# 3. X-ray attenuation and CT Hounsfield windowing
# ---------------------------------------------------------------------------


def _layers(layers: object) -> list[tuple[float, float]]:
    items = _sequence(layers, "layers")
    result = []
    for i, layer in enumerate(items):
        if type(layer) not in (list, tuple) or len(layer) != 2:  # type: ignore[arg-type]
            raise ValueError(f"layers[{i}] must be a (mu, thickness) pair")
        mu, thickness = layer  # type: ignore[misc]
        result.append(
            (
                _non_negative(mu, f"layers[{i}].mu"),
                _non_negative(thickness, f"layers[{i}].thickness"),
            )
        )
    return result


def optical_depth(layers: object) -> float:
    """Return sum(mu_i * L_i) over (mu, thickness) layers.

    mu and thickness must be non-negative and use reciprocal units.
    """
    total = 0.0
    for mu, thickness in _layers(layers):
        total += _product("optical depth term", mu, thickness)
    return _result(total, "optical depth")


def beer_lambert_transmittance(layers: object) -> float:
    """Return I / I_0 = exp(-sum(mu_i * L_i)); exactly 0.0 for huge depths."""
    total = 0.0
    for mu, thickness in _layers(layers):
        term = mu * thickness
        if math.isinf(term):
            return 0.0
        total += term
        if math.isinf(total):
            return 0.0
    return math.exp(-total)


def hounsfield_unit(mu: float, mu_water: float) -> float:
    """Return HU = 1000 (mu - mu_water) / mu_water."""
    m = _non_negative(mu, "mu")
    mw = _positive(mu_water, "mu_water")
    return _result(1000.0 * (m - mw) / mw, "Hounsfield unit")


def attenuation_from_hounsfield(hu: float, mu_water: float) -> float:
    """Return mu = mu_water (1 + HU / 1000); HU must be at least -1000."""
    h = _finite(hu, "hu")
    if h < -1000.0:
        raise ValueError("hu must be at least -1000")
    mw = _positive(mu_water, "mu_water")
    return _result(mw * (1.0 + h / 1000.0), "attenuation coefficient")


@dataclass(frozen=True)
class CtWindow:
    """A CT window/level preset in Hounsfield units."""

    name: str
    window_center_hu: float
    window_width_hu: float


SOFT_TISSUE_WINDOW = CtWindow("soft_tissue", 40.0, 400.0)
BONE_WINDOW = CtWindow("bone", 400.0, 1800.0)
WIDE_BONE_WINDOW = CtWindow("wide_bone", 500.0, 2000.0)
CT_WINDOW_PRESETS: tuple[CtWindow, ...] = (
    SOFT_TISSUE_WINDOW,
    BONE_WINDOW,
    WIDE_BONE_WINDOW,
)


def ct_window_preset(name: str) -> CtWindow:
    """Return the CT window preset with the given name."""
    for preset in CT_WINDOW_PRESETS:
        if preset.name == name:
            return preset
    raise ValueError(f"unknown CT window preset {name!r}")


def window_normalize(
    hu: float, window_center_hu: float, window_width_hu: float
) -> float:
    """Map HU linearly to [0, 1] over [WC - WW/2, WC + WW/2], clamped outside.

    The lower edge maps to 0 and the upper edge to 1.
    """
    h = _finite(hu, "hu")
    wc = _finite(window_center_hu, "window_center_hu")
    ww = _positive(window_width_hu, "window_width_hu")
    half = ww / 2.0
    lower = wc - half
    if h <= lower:
        return 0.0
    if h >= wc + half:
        return 1.0
    value = (h - wc) / ww + 0.5
    return min(1.0, max(0.0, value))


def apply_ct_window(hu: float, window: CtWindow) -> float:
    """Normalize HU with a CtWindow preset or instance."""
    if type(window) is not CtWindow:
        raise ValueError("window must be a CtWindow")
    return window_normalize(hu, window.window_center_hu, window.window_width_hu)


# ---------------------------------------------------------------------------
# 4. MRI spin-echo signal
# ---------------------------------------------------------------------------


def spin_echo_signal(
    proton_density: float,
    tr_ms: float,
    te_ms: float,
    t1_ms: float,
    t2_ms: float,
) -> float:
    """Return the spin-echo signal S = rho (1 - exp(-TR/T1)) exp(-TE/T2).

    TR, TE, T1 and T2 share one time unit (milliseconds by convention).
    1 - exp(-x) is evaluated as -expm1(-x) for accuracy at small TR / T1.
    """
    rho = _non_negative(proton_density, "proton_density")
    tr = _non_negative(tr_ms, "tr_ms")
    te = _non_negative(te_ms, "te_ms")
    t1 = _positive(t1_ms, "t1_ms")
    t2 = _positive(t2_ms, "t2_ms")
    recovery = -math.expm1(-tr / t1)
    decay = math.exp(-te / t2)
    # rho * recovery * decay <= rho, so the product cannot overflow.
    return rho * recovery * decay


@dataclass(frozen=True)
class TissueRelaxation:
    """Representative relaxation values of one tissue at one field strength.

    Values are typical literature values for illustration, not calibrated
    measurements. relative_proton_density is relative to joint fluid.
    """

    name: str
    field_strength_t: float
    t1_ms: float
    t2_ms: float
    relative_proton_density: float


# Muscle, subcutaneous fat and synovial fluid T1/T2 follow Gold et al.,
# ISMRM 2003 (musculoskeletal relaxation at 1.5 T and 3 T). Cortical bone has
# very short T2 and low mobile-proton density; its entries are representative
# order-of-magnitude values.
TISSUE_RELAXATION_TABLE: tuple[TissueRelaxation, ...] = (
    TissueRelaxation("cortical_bone", 1.5, 250.0, 0.5, 0.10),
    TissueRelaxation("skeletal_muscle", 1.5, 1130.0, 35.3, 0.75),
    TissueRelaxation("adipose_fat", 1.5, 288.0, 165.0, 0.90),
    TissueRelaxation("joint_fluid", 1.5, 2850.0, 1210.0, 1.00),
    TissueRelaxation("cortical_bone", 3.0, 300.0, 0.5, 0.10),
    TissueRelaxation("skeletal_muscle", 3.0, 1420.0, 31.7, 0.75),
    TissueRelaxation("adipose_fat", 3.0, 365.0, 133.0, 0.90),
    TissueRelaxation("joint_fluid", 3.0, 3620.0, 767.0, 1.00),
)


def tissue_relaxation(name: str, field_strength_t: float = 1.5) -> TissueRelaxation:
    """Return the table entry for a tissue name and field strength (1.5 or 3)."""
    field = _finite(field_strength_t, "field_strength_t")
    for tissue in TISSUE_RELAXATION_TABLE:
        if tissue.name == name and tissue.field_strength_t == field:
            return tissue
    raise ValueError(f"unknown tissue {name!r} at {field!r} T")


def tissue_spin_echo_signal(
    tissue: TissueRelaxation, tr_ms: float, te_ms: float
) -> float:
    """Return the spin-echo signal of a table entry for given TR and TE."""
    if type(tissue) is not TissueRelaxation:
        raise ValueError("tissue must be a TissueRelaxation")
    return spin_echo_signal(
        tissue.relative_proton_density, tr_ms, te_ms, tissue.t1_ms, tissue.t2_ms
    )


def signal_contrast(signal_a: float, signal_b: float) -> float:
    """Return the Michelson contrast (S_a - S_b) / (S_a + S_b)."""
    a = _non_negative(signal_a, "signal_a")
    b = _non_negative(signal_b, "signal_b")
    total = a + b
    if total == 0.0:
        raise ValueError("contrast is undefined when both signals are zero")
    return (a - b) / total


def signal_ratio(signal_a: float, signal_b: float) -> float:
    """Return the contrast ratio S_a / S_b (S_b must be positive)."""
    a = _non_negative(signal_a, "signal_a")
    b = _positive(signal_b, "signal_b")
    return _result(a / b, "signal ratio")


# ---------------------------------------------------------------------------
# 5. Muscle cross-sectional area and maximum isometric force
# ---------------------------------------------------------------------------

TYPICAL_SPECIFIC_TENSION_N_PER_CM2 = 30.0

COMPARTMENT_FLEXOR = "flexor"
COMPARTMENT_EXTENSOR = "extensor"


@dataclass(frozen=True)
class UpperArmMuscle:
    """One upper-arm muscle with the cross-sectional area shown in the video."""

    name: str
    japanese_name: str
    compartment: str
    cross_sectional_area_cm2: float


UPPER_ARM_MUSCLE_AREAS: tuple[UpperArmMuscle, ...] = (
    UpperArmMuscle(
        "biceps_brachii_long_head", "上腕二頭筋長頭", COMPARTMENT_FLEXOR, 3.9
    ),
    UpperArmMuscle(
        "biceps_brachii_short_head", "上腕二頭筋短頭", COMPARTMENT_FLEXOR, 2.1
    ),
    UpperArmMuscle("coracobrachialis", "烏口腕筋", COMPARTMENT_FLEXOR, 1.7),
    UpperArmMuscle(
        "triceps_brachii_long_head", "上腕三頭筋長頭", COMPARTMENT_EXTENSOR, 1.7
    ),
    UpperArmMuscle(
        "triceps_brachii_lateral_head", "上腕三頭筋外側頭", COMPARTMENT_EXTENSOR, 1.5
    ),
    UpperArmMuscle(
        "triceps_brachii_medial_head", "上腕三頭筋内側頭", COMPARTMENT_EXTENSOR, 0.9
    ),
)


def upper_arm_muscle(name: str) -> UpperArmMuscle:
    """Return the video muscle entry with the given name."""
    for muscle in UPPER_ARM_MUSCLE_AREAS:
        if muscle.name == name:
            return muscle
    raise ValueError(f"unknown upper-arm muscle {name!r}")


def max_isometric_force_n(
    pcsa_cm2: float,
    specific_tension_n_per_cm2: float = TYPICAL_SPECIFIC_TENSION_N_PER_CM2,
) -> float:
    """Return F_max = sigma * PCSA in newtons from cm^2 and N/cm^2."""
    area = _non_negative(pcsa_cm2, "pcsa_cm2")
    sigma = _non_negative(specific_tension_n_per_cm2, "specific_tension_n_per_cm2")
    return _product("maximum isometric force", sigma, area)


def max_isometric_force_si_n(pcsa_m2: float, specific_tension_pa: float) -> float:
    """Return F_max = sigma * PCSA in newtons from m^2 and Pa (N/m^2)."""
    area = _non_negative(pcsa_m2, "pcsa_m2")
    sigma = _non_negative(specific_tension_pa, "specific_tension_pa")
    return _product("maximum isometric force", sigma, area)


@dataclass(frozen=True)
class MuscleForceEstimate:
    """Maximum isometric force estimate of one video muscle."""

    name: str
    compartment: str
    cross_sectional_area_cm2: float
    specific_tension_n_per_cm2: float
    max_force_n: float


@dataclass(frozen=True)
class UpperArmForceSummary:
    """Per-muscle and compartment totals of maximum isometric force."""

    muscles: tuple[MuscleForceEstimate, ...]
    flexor_area_cm2: float
    extensor_area_cm2: float
    total_area_cm2: float
    flexor_force_n: float
    extensor_force_n: float
    total_force_n: float


def upper_arm_force_summary(
    specific_tension_n_per_cm2: float = TYPICAL_SPECIFIC_TENSION_N_PER_CM2,
) -> UpperArmForceSummary:
    """Return per-muscle forces and flexor/extensor/total sums for the video.

    The video reports cross-sectional areas; they are used as PCSA inputs.
    """
    sigma = _non_negative(specific_tension_n_per_cm2, "specific_tension_n_per_cm2")
    estimates = tuple(
        MuscleForceEstimate(
            m.name,
            m.compartment,
            m.cross_sectional_area_cm2,
            sigma,
            max_isometric_force_n(m.cross_sectional_area_cm2, sigma),
        )
        for m in UPPER_ARM_MUSCLE_AREAS
    )
    flex = [e for e in estimates if e.compartment == COMPARTMENT_FLEXOR]
    ext = [e for e in estimates if e.compartment == COMPARTMENT_EXTENSOR]
    return UpperArmForceSummary(
        muscles=estimates,
        flexor_area_cm2=math.fsum(e.cross_sectional_area_cm2 for e in flex),
        extensor_area_cm2=math.fsum(e.cross_sectional_area_cm2 for e in ext),
        total_area_cm2=math.fsum(e.cross_sectional_area_cm2 for e in estimates),
        flexor_force_n=math.fsum(e.max_force_n for e in flex),
        extensor_force_n=math.fsum(e.max_force_n for e in ext),
        total_force_n=math.fsum(e.max_force_n for e in estimates),
    )

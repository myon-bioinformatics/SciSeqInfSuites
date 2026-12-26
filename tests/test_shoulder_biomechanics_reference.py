"""Scientific acceptance of the shoulder biomechanics and imaging reference."""

import dataclasses
import math
import unittest

import ssislib.shoulder_biomechanics_reference as ref
from ssislib.shoulder_biomechanics_reference import (
    BONE_WINDOW,
    CT_WINDOW_PRESETS,
    SOFT_TISSUE_WINDOW,
    SOURCE_URL,
    TISSUE_RELAXATION_TABLE,
    UPPER_ARM_MUSCLE_AREAS,
    VIDEO_PEAK_ELEVATION_DEG,
    VIDEO_PEAK_SCAPULAR_UPWARD_ROTATION_DEG,
    WIDE_BONE_WINDOW,
    CtWindow,
    MuscleMomentShare,
    TissueRelaxation,
    apply_ct_window,
    attenuation_from_hounsfield,
    beer_lambert_transmittance,
    ct_window_preset,
    decompose_elevation_by_gh_to_st_ratio,
    decompose_elevation_by_total_to_st_ratio,
    gh_to_st_ratio,
    glenohumeral_elevation_deg,
    gravitational_torque_nm,
    hounsfield_unit,
    humeral_head_joint_reaction,
    max_isometric_force_n,
    max_isometric_force_si_n,
    muscle_force_from_moment_n,
    muscle_forces_by_moment_share,
    optical_depth,
    scapulohumeral_rhythm,
    signal_contrast,
    signal_ratio,
    spin_echo_signal,
    tissue_relaxation,
    tissue_spin_echo_signal,
    total_to_st_ratio,
    upper_arm_force_summary,
    upper_arm_muscle,
    video_peak_rhythm,
    window_normalize,
)

BAD_NUMBERS = (True, False, "1", None, math.nan, math.inf, -math.inf, 10**400)


class RhythmTests(unittest.TestCase):
    def test_source_url(self):
        self.assertEqual(
            SOURCE_URL, "https://x.com/nabe_ai_dev_pt/status/2136456780381372462"
        )

    def test_video_peak(self):
        r = video_peak_rhythm()
        self.assertEqual(r.total_elevation_deg, VIDEO_PEAK_ELEVATION_DEG)
        self.assertEqual(
            r.st_upward_rotation_deg, VIDEO_PEAK_SCAPULAR_UPWARD_ROTATION_DEG
        )
        self.assertEqual(r.gh_elevation_deg, 108.0)
        self.assertAlmostEqual(r.total_to_st_ratio, 170.0 / 62.0, places=15)
        self.assertAlmostEqual(r.total_to_st_ratio, 2.7419, places=4)
        self.assertAlmostEqual(r.gh_to_st_ratio, 108.0 / 62.0, places=15)
        self.assertAlmostEqual(r.gh_to_st_ratio, r.total_to_st_ratio - 1.0, places=14)

    def test_individual_functions(self):
        self.assertEqual(glenohumeral_elevation_deg(170.0, 62.0), 108.0)
        self.assertEqual(total_to_st_ratio(170.0, 62.0), 170.0 / 62.0)
        self.assertEqual(gh_to_st_ratio(170.0, 62.0), 108.0 / 62.0)
        self.assertEqual(glenohumeral_elevation_deg(0.0, 0.0), 0.0)

    def test_textbook_ratio(self):
        r = scapulohumeral_rhythm(120.0, 40.0)
        self.assertEqual(r.gh_to_st_ratio, ref.TEXTBOOK_GH_TO_ST_RATIO)
        self.assertEqual(r.total_to_st_ratio, ref.TEXTBOOK_TOTAL_TO_ST_RATIO)

    def test_decomposition_by_gh_to_st(self):
        d = decompose_elevation_by_gh_to_st_ratio(150.0, 2.0)
        self.assertEqual(d.st_upward_rotation_deg, 50.0)
        self.assertEqual(d.gh_elevation_deg, 100.0)
        v = video_peak_rhythm()
        d = decompose_elevation_by_gh_to_st_ratio(170.0, v.gh_to_st_ratio)
        self.assertAlmostEqual(d.st_upward_rotation_deg, 62.0, places=12)
        self.assertAlmostEqual(d.gh_elevation_deg, 108.0, places=12)
        d = decompose_elevation_by_gh_to_st_ratio(90.0, 0.0)
        self.assertEqual(d.st_upward_rotation_deg, 90.0)
        self.assertEqual(d.gh_elevation_deg, 0.0)

    def test_decomposition_by_total_to_st(self):
        d = decompose_elevation_by_total_to_st_ratio(150.0, 3.0)
        self.assertEqual(d.st_upward_rotation_deg, 50.0)
        self.assertEqual(d.gh_elevation_deg, 100.0)
        d = decompose_elevation_by_total_to_st_ratio(170.0, 170.0 / 62.0)
        self.assertAlmostEqual(d.st_upward_rotation_deg, 62.0, places=12)
        d = decompose_elevation_by_total_to_st_ratio(90.0, 1.0)
        self.assertEqual(d.gh_elevation_deg, 0.0)
        a = decompose_elevation_by_gh_to_st_ratio(123.0, 1.7)
        b = decompose_elevation_by_total_to_st_ratio(123.0, 2.7)
        self.assertEqual(a, b)

    def test_invalid(self):
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    scapulohumeral_rhythm(bad, 10.0)
                with self.assertRaises(ValueError):
                    decompose_elevation_by_gh_to_st_ratio(100.0, bad)
                with self.assertRaises(ValueError):
                    decompose_elevation_by_total_to_st_ratio(100.0, bad)
        for call in (
            lambda: scapulohumeral_rhythm(-1.0, 0.0),
            lambda: scapulohumeral_rhythm(10.0, -1.0),
            lambda: scapulohumeral_rhythm(10.0, 11.0),
            lambda: total_to_st_ratio(0.0, 0.0),
            lambda: gh_to_st_ratio(10.0, 0.0),
            lambda: scapulohumeral_rhythm(10.0, 0.0),
            lambda: decompose_elevation_by_gh_to_st_ratio(-1.0, 2.0),
            lambda: decompose_elevation_by_gh_to_st_ratio(10.0, -0.5),
            lambda: decompose_elevation_by_total_to_st_ratio(-1.0, 3.0),
            lambda: decompose_elevation_by_total_to_st_ratio(10.0, 0.9),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            video_peak_rhythm().gh_elevation_deg = 1.0


class MomentTests(unittest.TestCase):
    def test_gravity_torque(self):
        tau = gravitational_torque_nm(5.0, 0.3, 90.0)
        self.assertAlmostEqual(tau, 5.0 * 9.80665 * 0.3, places=12)
        self.assertEqual(gravitational_torque_nm(5.0, 0.3, 0.0), 0.0)
        self.assertAlmostEqual(
            gravitational_torque_nm(5.0, 0.3, 30.0), 5.0 * 9.80665 * 0.3 * 0.5
        )
        self.assertAlmostEqual(
            gravitational_torque_nm(2.0, 0.5, 90.0, gravity_m_s2=1.62), 1.62
        )

    def test_gravity_invalid(self):
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gravitational_torque_nm(bad, 0.3, 90.0)
        for args in ((-1.0, 0.3, 90.0), (1.0, -0.3, 90.0)):
            with self.assertRaises(ValueError):
                gravitational_torque_nm(*args)
        for g in (0.0, -9.8):
            with self.assertRaises(ValueError):
                gravitational_torque_nm(1.0, 0.3, 90.0, gravity_m_s2=g)
        with self.assertRaises(ValueError):
            gravitational_torque_nm(1e308, 1e308, 90.0)

    def test_muscle_force(self):
        self.assertEqual(muscle_force_from_moment_n(30.0, 0.05), 600.0)
        self.assertEqual(muscle_force_from_moment_n(-3.0, 0.05), -60.0)
        for arm in (0.0, -0.1):
            with self.assertRaises(ValueError):
                muscle_force_from_moment_n(1.0, arm)
        with self.assertRaises(ValueError):
            muscle_force_from_moment_n(math.nan, 0.1)
        with self.assertRaises(ValueError):
            muscle_force_from_moment_n(1e308, 5e-324)

    def test_moment_shares(self):
        muscles = (
            MuscleMomentShare("deltoid", 0.03, 0.6),
            MuscleMomentShare("supraspinatus", 0.02, 0.4),
        )
        forces = muscle_forces_by_moment_share(12.0, muscles)
        self.assertEqual([f.name for f in forces], ["deltoid", "supraspinatus"])
        self.assertAlmostEqual(forces[0].force_n, 0.6 * 12.0 / 0.03)
        self.assertAlmostEqual(forces[1].force_n, 0.4 * 12.0 / 0.02)
        moment = math.fsum(f.force_n * f.moment_arm_m for f in forces)
        self.assertAlmostEqual(moment, 12.0)
        # Co-contraction: agonist 1.25, antagonist -0.25.
        cc = muscle_forces_by_moment_share(
            12.0,
            [
                MuscleMomentShare("agonist", 0.03, 1.25),
                MuscleMomentShare("antagonist", 0.02, -0.25),
            ],
        )
        self.assertLess(cc[1].force_n, 0.0)
        self.assertAlmostEqual(math.fsum(f.force_n * f.moment_arm_m for f in cc), 12.0)

    def test_moment_shares_invalid(self):
        good = MuscleMomentShare("a", 0.03, 1.0)
        cases = (
            (),
            "abc",
            (object(),),
            (MuscleMomentShare("", 0.03, 1.0),),
            (MuscleMomentShare(3, 0.03, 1.0),),
            (MuscleMomentShare("a", 0.0, 1.0),),
            (MuscleMomentShare("a", 0.03, 0.5),),
            (MuscleMomentShare("a", 0.03, math.nan),),
        )
        for muscles in cases:
            with self.subTest(muscles=muscles), self.assertRaises(ValueError):
                muscle_forces_by_moment_share(1.0, muscles)
        with self.assertRaises(ValueError):
            muscle_forces_by_moment_share(1.0, (good,), share_tolerance=-1.0)
        with self.assertRaises(ValueError):
            muscle_forces_by_moment_share(math.inf, (good,))
        with self.assertRaises(ValueError):
            muscle_forces_by_moment_share(1e308, (MuscleMomentShare("a", 5e-324, 1.0),))

    def test_joint_reaction(self):
        # Muscle pulls medially and superiorly at 150 degrees; weight down.
        j = humeral_head_joint_reaction(500.0, 150.0, 50.0, -90.0)
        lx = 500.0 * math.cos(math.radians(150.0))
        ly = 500.0 * math.sin(math.radians(150.0)) - 50.0
        self.assertAlmostEqual(j.compression_n, -lx, places=12)
        self.assertAlmostEqual(j.shear_n, ly, places=12)
        self.assertAlmostEqual(j.reaction_x_n, -lx, places=12)
        self.assertAlmostEqual(j.reaction_y_n, -ly, places=12)
        self.assertAlmostEqual(j.magnitude_n, math.hypot(lx, ly), places=12)
        self.assertAlmostEqual(
            j.shear_to_compression_ratio, j.shear_n / j.compression_n, places=12
        )
        self.assertGreater(j.compression_n, 0.0)

    def test_joint_reaction_pure_compression_and_zero(self):
        j = humeral_head_joint_reaction(100.0, 180.0, 0.0, 0.0)
        self.assertAlmostEqual(j.compression_n, 100.0, places=12)
        self.assertAlmostEqual(j.shear_n, 0.0, places=12)
        self.assertAlmostEqual(j.shear_to_compression_ratio, 0.0, places=12)
        z = humeral_head_joint_reaction(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(z.magnitude_n, 0.0)
        self.assertIsNone(z.shear_to_compression_ratio)
        # Pure vertical load on a vertical glenoid: no compression.
        v = humeral_head_joint_reaction(0.0, 0.0, 40.0, -90.0)
        self.assertAlmostEqual(v.compression_n, 0.0, places=12)
        self.assertAlmostEqual(v.shear_n, -40.0, places=12)
        self.assertGreater(abs(v.shear_to_compression_ratio), 1e12)
        # Distraction: pull directed laterally gives negative compression.
        d = humeral_head_joint_reaction(10.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(d.compression_n, -10.0, places=12)

    def test_joint_reaction_invalid(self):
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    humeral_head_joint_reaction(bad, 0.0, 1.0, 0.0)
                with self.assertRaises(ValueError):
                    humeral_head_joint_reaction(1.0, bad, 1.0, 0.0)
        with self.assertRaises(ValueError):
            humeral_head_joint_reaction(-1.0, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            humeral_head_joint_reaction(1.0, 0.0, -1.0, 0.0)
        with self.assertRaises(ValueError):
            humeral_head_joint_reaction(1e308, 0.0, 1e308, 0.0)


class ImagingTests(unittest.TestCase):
    def test_beer_lambert(self):
        layers = [(0.2, 5.0), (0.5, 2.0)]
        self.assertAlmostEqual(optical_depth(layers), 2.0, places=15)
        self.assertAlmostEqual(
            beer_lambert_transmittance(layers), math.exp(-2.0), places=15
        )
        self.assertEqual(optical_depth([]), 0.0)
        self.assertEqual(beer_lambert_transmittance(()), 1.0)
        self.assertEqual(beer_lambert_transmittance([(1.0, 1000.0)]), 0.0)
        self.assertEqual(beer_lambert_transmittance([(1e308, 1e308)]), 0.0)
        self.assertEqual(beer_lambert_transmittance([(1e308, 1.0), (1e308, 1.0)]), 0.0)
        with self.assertRaises(ValueError):
            optical_depth([(1e308, 1e308)])

    def test_beer_lambert_invalid(self):
        for layers in (
            "ab",
            [(1.0,)],
            [(1.0, 2.0, 3.0)],
            [1.0],
            [(-0.1, 1.0)],
            [(0.1, -1.0)],
            [(math.nan, 1.0)],
        ):
            with self.subTest(layers=layers):
                with self.assertRaises(ValueError):
                    beer_lambert_transmittance(layers)
                with self.assertRaises(ValueError):
                    optical_depth(layers)
        with self.assertRaises(ValueError):
            optical_depth([(1e308, 2.0), (1e308, 2.0)])

    def test_hounsfield(self):
        self.assertEqual(hounsfield_unit(0.2, 0.2), 0.0)
        self.assertEqual(hounsfield_unit(0.0, 0.2), -1000.0)
        self.assertAlmostEqual(hounsfield_unit(0.4, 0.2), 1000.0)
        for hu in (-1000.0, -100.0, 0.0, 40.0, 1000.0):
            mu = attenuation_from_hounsfield(hu, 0.2)
            self.assertAlmostEqual(hounsfield_unit(mu, 0.2), hu, places=10)
        for args in ((-0.1, 0.2), (0.1, 0.0), (0.1, -1.0)):
            with self.assertRaises(ValueError):
                hounsfield_unit(*args)
        with self.assertRaises(ValueError):
            attenuation_from_hounsfield(-1000.1, 0.2)
        with self.assertRaises(ValueError):
            attenuation_from_hounsfield(0.0, 0.0)
        with self.assertRaises(ValueError):
            hounsfield_unit(1e308, 5e-324)
        with self.assertRaises(ValueError):
            attenuation_from_hounsfield(1e308, 1e308)

    def test_windowing(self):
        self.assertEqual(SOFT_TISSUE_WINDOW, CtWindow("soft_tissue", 40.0, 400.0))
        self.assertEqual(BONE_WINDOW.window_width_hu, 1800.0)
        self.assertEqual(WIDE_BONE_WINDOW.window_center_hu, 500.0)
        self.assertEqual(len(CT_WINDOW_PRESETS), 3)
        self.assertIs(ct_window_preset("bone"), BONE_WINDOW)
        with self.assertRaises(ValueError):
            ct_window_preset("lung")
        # Soft tissue: [-160, 240].
        self.assertEqual(window_normalize(-160.0, 40.0, 400.0), 0.0)
        self.assertEqual(window_normalize(-1000.0, 40.0, 400.0), 0.0)
        self.assertEqual(window_normalize(240.0, 40.0, 400.0), 1.0)
        self.assertEqual(window_normalize(3000.0, 40.0, 400.0), 1.0)
        self.assertEqual(window_normalize(40.0, 40.0, 400.0), 0.5)
        self.assertEqual(window_normalize(140.0, 40.0, 400.0), 0.75)
        self.assertEqual(apply_ct_window(40.0, SOFT_TISSUE_WINDOW), 0.5)
        # Bone: [-500, 1300].
        self.assertEqual(apply_ct_window(-500.0, BONE_WINDOW), 0.0)
        self.assertEqual(apply_ct_window(1300.0, BONE_WINDOW), 1.0)
        self.assertEqual(apply_ct_window(500.0, WIDE_BONE_WINDOW), 0.5)
        # Extreme finite values stay within [0, 1].
        for hu in (-1e308, 1e308):
            v = window_normalize(hu, 0.0, 5e-324)
            self.assertTrue(0.0 <= v <= 1.0)
        v = window_normalize(1e308, -1e308, 1e-300)
        self.assertTrue(0.0 <= v <= 1.0)

    def test_windowing_invalid(self):
        for ww in (0.0, -400.0):
            with self.assertRaises(ValueError):
                window_normalize(0.0, 40.0, ww)
        with self.assertRaises(ValueError):
            window_normalize(math.nan, 40.0, 400.0)
        with self.assertRaises(ValueError):
            apply_ct_window(0.0, "soft_tissue")


class MriTests(unittest.TestCase):
    def test_spin_echo(self):
        s = spin_echo_signal(1.0, 500.0, 15.0, 1000.0, 50.0)
        expected = (1.0 - math.exp(-0.5)) * math.exp(-0.3)
        self.assertAlmostEqual(s, expected, places=15)
        self.assertEqual(spin_echo_signal(1.0, 0.0, 15.0, 1000.0, 50.0), 0.0)
        self.assertEqual(spin_echo_signal(1.0, 500.0, 1e6, 1000.0, 50.0), 0.0)
        small = spin_echo_signal(1.0, 1e-12, 0.0, 1000.0, 50.0)
        self.assertAlmostEqual(small / 1e-15, 1.0, places=12)
        self.assertAlmostEqual(
            spin_echo_signal(1.0, 1e9, 0.0, 1.0, 50.0), 1.0, places=15
        )

    def test_spin_echo_invalid(self):
        for bad in BAD_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spin_echo_signal(bad, 1.0, 1.0, 1.0, 1.0)
        for args in (
            (-1.0, 1.0, 1.0, 1.0, 1.0),
            (1.0, -1.0, 1.0, 1.0, 1.0),
            (1.0, 1.0, -1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0, 1.0, 0.0),
        ):
            with self.assertRaises(ValueError):
                spin_echo_signal(*args)

    def test_tissue_table(self):
        self.assertEqual(len(TISSUE_RELAXATION_TABLE), 8)
        m = tissue_relaxation("skeletal_muscle")
        self.assertEqual((m.t1_ms, m.t2_ms), (1130.0, 35.3))
        self.assertEqual(tissue_relaxation("skeletal_muscle", 3.0).t1_ms, 1420.0)
        self.assertEqual(tissue_relaxation("joint_fluid").t2_ms, 1210.0)
        self.assertEqual(tissue_relaxation("adipose_fat", 3).t2_ms, 133.0)
        self.assertEqual(
            tissue_relaxation("cortical_bone").relative_proton_density, 0.1
        )
        for bad in ("bone", "water"):
            with self.assertRaises(ValueError):
                tissue_relaxation(bad)
        with self.assertRaises(ValueError):
            tissue_relaxation("skeletal_muscle", 7.0)

    def test_tissue_contrast(self):
        # T1-weighted spin echo: short TR, short TE; fat brighter than fluid.
        fat = tissue_spin_echo_signal(tissue_relaxation("adipose_fat"), 500.0, 15.0)
        fluid = tissue_spin_echo_signal(tissue_relaxation("joint_fluid"), 500.0, 15.0)
        muscle = tissue_spin_echo_signal(
            tissue_relaxation("skeletal_muscle"), 500.0, 15.0
        )
        bone = tissue_spin_echo_signal(tissue_relaxation("cortical_bone"), 500.0, 15.0)
        self.assertGreater(fat, muscle)
        self.assertGreater(muscle, fluid)
        self.assertLess(bone, 1e-6)
        # T2-weighted: long TR, long TE; fluid bright.
        fluid2 = tissue_spin_echo_signal(
            tissue_relaxation("joint_fluid"), 4000.0, 100.0
        )
        muscle2 = tissue_spin_echo_signal(
            tissue_relaxation("skeletal_muscle"), 4000.0, 100.0
        )
        self.assertGreater(fluid2, muscle2)
        self.assertGreater(signal_contrast(fat, fluid), 0.0)
        self.assertGreater(signal_ratio(fat, fluid), 1.0)
        with self.assertRaises(ValueError):
            tissue_spin_echo_signal("fat", 500.0, 15.0)
        self.assertIsInstance(tissue_relaxation("adipose_fat"), TissueRelaxation)

    def test_contrast_helpers(self):
        self.assertEqual(signal_contrast(3.0, 1.0), 0.5)
        self.assertEqual(signal_contrast(1.0, 3.0), -0.5)
        self.assertEqual(signal_contrast(0.0, 2.0), -1.0)
        self.assertEqual(signal_ratio(3.0, 1.5), 2.0)
        with self.assertRaises(ValueError):
            signal_contrast(0.0, 0.0)
        with self.assertRaises(ValueError):
            signal_contrast(-1.0, 1.0)
        with self.assertRaises(ValueError):
            signal_ratio(1.0, 0.0)
        with self.assertRaises(ValueError):
            signal_ratio(1.0, -1.0)
        with self.assertRaises(ValueError):
            signal_ratio(-1.0, 1.0)
        with self.assertRaises(ValueError):
            signal_ratio(1e308, 5e-324)


class MuscleTests(unittest.TestCase):
    def test_video_table(self):
        expected = {
            "biceps_brachii_long_head": 3.9,
            "biceps_brachii_short_head": 2.1,
            "coracobrachialis": 1.7,
            "triceps_brachii_long_head": 1.7,
            "triceps_brachii_lateral_head": 1.5,
            "triceps_brachii_medial_head": 0.9,
        }
        self.assertEqual(
            {m.name: m.cross_sectional_area_cm2 for m in UPPER_ARM_MUSCLE_AREAS},
            expected,
        )
        self.assertEqual(upper_arm_muscle("coracobrachialis").japanese_name, "烏口腕筋")
        with self.assertRaises(ValueError):
            upper_arm_muscle("deltoid")

    def test_force_units(self):
        self.assertAlmostEqual(max_isometric_force_n(3.9), 117.0)
        self.assertEqual(max_isometric_force_n(2.0, 25.0), 50.0)
        self.assertAlmostEqual(max_isometric_force_si_n(3.9e-4, 3.0e5), 117.0)
        self.assertEqual(max_isometric_force_n(0.0), 0.0)
        for call in (
            lambda: max_isometric_force_n(-1.0),
            lambda: max_isometric_force_n(1.0, -30.0),
            lambda: max_isometric_force_si_n(-1.0, 1.0),
            lambda: max_isometric_force_si_n(1.0, -1.0),
            lambda: max_isometric_force_n(1e308, 1e308),
            lambda: max_isometric_force_si_n(1e308, 1e308),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_summary(self):
        s = upper_arm_force_summary()
        self.assertEqual(len(s.muscles), 6)
        self.assertAlmostEqual(s.flexor_area_cm2, 7.7)
        self.assertAlmostEqual(s.extensor_area_cm2, 4.1)
        self.assertAlmostEqual(s.total_area_cm2, 11.8)
        self.assertAlmostEqual(s.flexor_force_n, 231.0)
        self.assertAlmostEqual(s.extensor_force_n, 123.0)
        self.assertAlmostEqual(s.total_force_n, 354.0)
        self.assertEqual(s.muscles[0].max_force_n, 117.0)
        s2 = upper_arm_force_summary(20.0)
        self.assertAlmostEqual(s2.total_force_n, 236.0)
        with self.assertRaises(ValueError):
            upper_arm_force_summary(-1.0)

    def test_determinism(self):
        self.assertEqual(upper_arm_force_summary(), upper_arm_force_summary())
        self.assertEqual(video_peak_rhythm(), video_peak_rhythm())


class HelperTests(unittest.TestCase):
    def test_sequence_type(self):
        with self.assertRaises(ValueError):
            optical_depth({"a": 1})


if __name__ == "__main__":
    unittest.main()

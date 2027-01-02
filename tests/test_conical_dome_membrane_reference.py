"""Unit tests for ssislib.conical_dome_membrane_reference."""

import math
import unittest

from ssislib.conical_dome_membrane_reference import (
    conical_dome_membrane_from_surface_load,
    conical_dome_membrane_state,
)

Q = 2000.0 * 9.80665 * 0.05  # default surface load


class ConicalDomeMembraneTests(unittest.TestCase):
    def test_closed_cone_self_weight_closed_form(self) -> None:
        alpha = math.radians(30.0)
        s = conical_dome_membrane_state(2.0, half_angle_rad=alpha)
        self.assertAlmostEqual(s["parallel_radius_m"], 1.0, places=12)
        self.assertAlmostEqual(
            s["n_s_n_per_m"], -Q * 2.0 / (2.0 * math.cos(alpha)), places=9
        )
        self.assertAlmostEqual(
            s["n_theta_n_per_m"],
            -Q * 2.0 * math.sin(alpha) ** 2 / math.cos(alpha),
            places=9,
        )
        self.assertEqual(s["hoop_regime"], "compressive")

    def test_self_weight_hoop_is_compressive_everywhere(self) -> None:
        # Contrast with the spherical shell, whose hoop force turns tensile
        # below ~51.83 deg: a pointed (conical) profile has no such zone.
        for degrees in (5.0, 20.0, 40.0, 60.0, 80.0):
            for slant in (0.1, 1.0, 10.0):
                with self.subTest(degrees=degrees, slant=slant):
                    s = conical_dome_membrane_state(
                        slant, half_angle_rad=math.radians(degrees)
                    )
                    self.assertLess(s["n_s_n_per_m"], 0.0)
                    self.assertLess(s["n_theta_n_per_m"], 0.0)
                    self.assertEqual(s["hoop_regime"], "compressive")
                    self.assertGreater(s["ring_tension_n"], 0.0)

    def test_vertical_equilibrium_of_frustum(self) -> None:
        # Vertical component of N_s around a parallel balances frustum weight:
        # 2*pi*r * |N_s| * cos(alpha) == q * pi * sin(alpha) * (s^2 - s0^2).
        for degrees, slant, top in ((20.0, 3.0, 0.0), (35.0, 5.0, 1.0), (60.0, 2.0, 0.5)):
            alpha = math.radians(degrees)
            s = conical_dome_membrane_state(
                slant, half_angle_rad=alpha, top_slant_distance_m=top
            )
            lhs = 2 * math.pi * s["parallel_radius_m"] * abs(s["n_s_n_per_m"]) * math.cos(alpha)
            self.assertAlmostEqual(lhs, s["frustum_weight_n"], places=6)
            self.assertAlmostEqual(
                s["frustum_weight_n"],
                Q * math.pi * math.sin(alpha) * (slant**2 - top**2),
                places=6,
            )

    def test_free_oculus_edge_has_no_meridional_force(self) -> None:
        s = conical_dome_membrane_state(
            1.5, half_angle_rad=math.radians(40.0), top_slant_distance_m=1.5
        )
        self.assertAlmostEqual(s["n_s_n_per_m"], 0.0, places=12)
        self.assertAlmostEqual(s["ring_tension_n"], 0.0, places=12)
        self.assertAlmostEqual(s["frustum_weight_n"], 0.0, places=12)

    def test_pressure_only_closed_form(self) -> None:
        alpha = math.radians(30.0)
        s = conical_dome_membrane_state(
            2.0, half_angle_rad=alpha, density_kg_m3=0.0, pressure_pa=1000.0
        )
        self.assertAlmostEqual(
            s["n_theta_n_per_m"], 1000.0 * 2.0 * math.tan(alpha), places=9
        )
        self.assertAlmostEqual(s["n_s_n_per_m"], s["n_theta_n_per_m"] / 2.0, places=9)
        self.assertEqual(s["hoop_regime"], "tensile")
        self.assertLess(s["ring_tension_n"], 0.0)  # inward pull, ring compression

    def test_ring_tension_is_thrust_times_radius(self) -> None:
        alpha = math.radians(45.0)
        s = conical_dome_membrane_state(4.0, half_angle_rad=alpha)
        self.assertAlmostEqual(
            s["horizontal_thrust_n_per_m"], -s["n_s_n_per_m"] * math.sin(alpha), places=9
        )
        self.assertAlmostEqual(
            s["ring_tension_n"],
            s["horizontal_thrust_n_per_m"] * s["parallel_radius_m"],
            places=9,
        )
        # T = q s^2 sin^2(alpha) / (2 cos(alpha)) for the closed cone.
        self.assertAlmostEqual(
            s["ring_tension_n"],
            Q * 16.0 * 0.5 / (2.0 * math.cos(alpha)),
            places=6,
        )

    def test_stress_is_force_over_thickness_and_scaling(self) -> None:
        alpha = math.radians(30.0)
        s = conical_dome_membrane_state(10.0, half_angle_rad=alpha, thickness_m=0.1)
        self.assertAlmostEqual(s["sigma_s_pa"], s["n_s_n_per_m"] / 0.1, places=6)
        # Self-weight stress is independent of t (q ~ t cancels).
        thin = conical_dome_membrane_state(10.0, half_angle_rad=alpha, thickness_m=0.01)
        self.assertAlmostEqual(s["sigma_theta_pa"], thin["sigma_theta_pa"], places=6)

    def test_direct_surface_load_matches_material_state_without_inferred_stresses(self) -> None:
        for degrees in (10.0, 30.0, 55.0, 80.0):
            for slant, top in ((1.0, 0.0), (5.0, 1.0), (20.0, 2.0)):
                for thickness in (0.02, 0.1):
                    for pressure in (-500.0, 0.0, 1000.0):
                        with self.subTest(degrees=degrees, slant=slant, top=top,
                                          thickness=thickness, pressure=pressure):
                            old = conical_dome_membrane_state(
                                slant, half_angle_rad=math.radians(degrees),
                                top_slant_distance_m=top, thickness_m=thickness,
                                pressure_pa=pressure)
                            direct = conical_dome_membrane_from_surface_load(
                                slant, half_angle_rad=math.radians(degrees),
                                surface_load_newtons_per_square_meter=old["surface_load_n_m2"],
                                pressure_pa=pressure, top_slant_distance_m=top)
                            self.assertEqual(direct, {
                                key: value for key, value in old.items()
                                if not key.startswith("sigma_")})
                            self.assertNotIn("sigma_s_pa", direct)
                            self.assertNotIn("sigma_theta_pa", direct)

    def test_invalid_inputs(self) -> None:
        for kwargs in (
            {"slant_distance_m": 0.0},
            {"slant_distance_m": -1.0},
            {"half_angle_rad": 0.0},
            {"half_angle_rad": math.pi / 2.0},
            {"half_angle_rad": math.pi},
            {"top_slant_distance_m": -0.1},
            {"top_slant_distance_m": 2.0},
            {"thickness_m": -1.0},
            {"density_kg_m3": float("nan")},
            {"pressure_pa": float("inf")},
        ):
            slant = kwargs.pop("slant_distance_m", 1.0)
            with self.subTest(kwargs=kwargs, slant=slant), self.assertRaises(ValueError):
                conical_dome_membrane_state(slant, **kwargs)
        with self.assertRaises(ValueError):
            conical_dome_membrane_from_surface_load(
                1.0, half_angle_rad=0.5,
                surface_load_newtons_per_square_meter=-1.0)
        with self.assertRaises(ValueError):
            conical_dome_membrane_from_surface_load(
                1.0, half_angle_rad=0.5,
                surface_load_newtons_per_square_meter=True)


if __name__ == "__main__":
    unittest.main()

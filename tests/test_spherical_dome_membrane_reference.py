"""Unit tests for ssislib.spherical_dome_membrane_reference."""

import math
import unittest

from ssislib.spherical_dome_membrane_reference import (
    hoop_zero_angle_rad,
    spherical_dome_membrane_state,
    spherical_dome_membrane_from_surface_load,
)

Q = 2000.0 * 9.80665 * 0.05  # default surface load, R = 1


class SphericalDomeMembraneTests(unittest.TestCase):
    def test_crown_is_equal_biaxial_compression(self) -> None:
        s = spherical_dome_membrane_state(0.0)
        self.assertAlmostEqual(s["n_phi_n_per_m"], -Q / 2.0, places=9)
        self.assertAlmostEqual(s["n_theta_n_per_m"], -Q / 2.0, places=9)
        self.assertEqual(s["hoop_regime"], "compressive")
        self.assertAlmostEqual(s["ring_tension_n"], 0.0, places=9)

    def test_hoop_zero_crossing(self) -> None:
        phi0 = hoop_zero_angle_rad()
        self.assertAlmostEqual(math.cos(phi0), (math.sqrt(5.0) - 1.0) / 2.0, places=12)
        self.assertAlmostEqual(math.degrees(phi0), 51.827, places=3)
        self.assertAlmostEqual(
            spherical_dome_membrane_state(phi0)["n_theta_n_per_m"], 0.0, places=7
        )
        self.assertLess(spherical_dome_membrane_state(phi0 - 0.1)["n_theta_n_per_m"], 0.0)
        below = spherical_dome_membrane_state(phi0 + 0.1)
        self.assertGreater(below["n_theta_n_per_m"], 0.0)
        self.assertEqual(below["hoop_regime"], "tensile")

    def test_hemisphere_base_and_ring_tension(self) -> None:
        s = spherical_dome_membrane_state(math.pi / 2.0)
        self.assertAlmostEqual(s["n_phi_n_per_m"], -Q, places=9)
        self.assertAlmostEqual(s["n_theta_n_per_m"], Q, places=9)
        # Meridian is vertical at the equator: no horizontal thrust.
        self.assertAlmostEqual(s["ring_tension_n"], 0.0, places=7)
        # At 60 deg the compressive meridian thrusts outward: T > 0, and
        # T = |N_phi| cos(phi) * r_parallel exactly.
        s60 = spherical_dome_membrane_state(math.radians(60.0))
        self.assertAlmostEqual(s60["n_phi_n_per_m"], -Q / 1.5, places=9)
        self.assertAlmostEqual(
            s60["ring_tension_n"],
            (Q / 1.5) * 0.5 * math.sin(math.radians(60.0)),
            places=7,
        )
        self.assertGreater(s60["ring_tension_n"], 0.0)

    def test_vertical_equilibrium_of_cap(self) -> None:
        # Vertical component of N_phi around a parallel balances cap weight:
        # 2*pi*r * |N_phi| * sin(phi) == q * 2*pi*R^2*(1-cos phi).
        for deg in (10.0, 40.0, 51.827, 80.0):
            phi = math.radians(deg)
            s = spherical_dome_membrane_state(phi, radius_m=3.0)
            lhs = 2 * math.pi * s["parallel_radius_m"] * abs(s["n_phi_n_per_m"]) * math.sin(phi)
            rhs = s["surface_load_n_m2"] * 2 * math.pi * 9.0 * (1 - math.cos(phi))
            self.assertAlmostEqual(lhs, rhs, places=6)

    def test_pressure_only_is_equal_biaxial_tension(self) -> None:
        s = spherical_dome_membrane_state(
            0.7, radius_m=2.0, density_kg_m3=0.0, pressure_pa=1000.0
        )
        self.assertAlmostEqual(s["n_phi_n_per_m"], 1000.0, places=9)
        self.assertAlmostEqual(s["n_theta_n_per_m"], 1000.0, places=9)
        self.assertLess(s["ring_tension_n"], 0.0)  # inward pull, ring compression

    def test_stress_is_force_over_thickness_and_scaling(self) -> None:
        s = spherical_dome_membrane_state(1.0, radius_m=10.0, thickness_m=0.1)
        self.assertAlmostEqual(s["sigma_phi_pa"], s["n_phi_n_per_m"] / 0.1, places=6)
        # Self-weight stress scales with R, independent of t (q ~ t cancels).
        thin = spherical_dome_membrane_state(1.0, radius_m=10.0, thickness_m=0.01)
        self.assertAlmostEqual(s["sigma_theta_pa"], thin["sigma_theta_pa"], places=6)

    def test_direct_surface_load_matches_material_state_without_inferred_stresses(self) -> None:
        for degrees in (0, 10, 40, 51.827, 60, 90, 120):
            phi = math.radians(degrees)
            for radius in (0.5, 5.0, 21.0, 40.0):
                for thickness in (0.02, 0.1, 1.0):
                    for density in (0.0, 1000.0, 2000.0):
                        for pressure in (-2000.0, 0.0, 1000.0):
                            with self.subTest(degrees=degrees, radius=radius,
                                              thickness=thickness, density=density, pressure=pressure):
                                old = spherical_dome_membrane_state(
                                    phi, radius_m=radius, thickness_m=thickness,
                                    density_kg_m3=density, pressure_pa=pressure)
                                direct = spherical_dome_membrane_from_surface_load(
                                    phi, radius_m=radius,
                                    surface_load_newtons_per_square_meter=old["surface_load_n_m2"],
                                    pressure_pa=pressure)
                                self.assertEqual(direct, {
                                    key: value for key, value in old.items()
                                    if not key.startswith("sigma_")})
                                self.assertNotIn("sigma_phi_pa", direct)
                                self.assertNotIn("sigma_theta_pa", direct)

    def test_direct_surface_load_ring_equilibrium_and_limiting_cases(self) -> None:
        for radius in (5.0, 21.0, 40.0):
            for q in (0.0, 1000.0, 8000.0, 20000.0):
                for degrees in (0, 30, 51.827, 60, 90):
                    phi = math.radians(degrees)
                    got = spherical_dome_membrane_from_surface_load(
                        phi, radius_m=radius,
                        surface_load_newtons_per_square_meter=q)
                    expected = q * radius**2 * math.sin(phi) * math.cos(phi) / (1.0 + math.cos(phi))
                    self.assertAlmostEqual(got["ring_tension_n"], expected, delta=1e-7)
                    self.assertGreaterEqual(got["ring_tension_n"], 0.0)
                    if degrees in (0, 90) or q == 0:
                        self.assertAlmostEqual(got["ring_tension_n"], 0.0, delta=1e-7)
                    self.assertAlmostEqual(
                        2 * math.pi * got["parallel_radius_m"] * (-got["n_phi_n_per_m"]) * math.sin(phi),
                        q * 2 * math.pi * radius**2 * (1.0 - math.cos(phi)),
                        delta=1e-6)

    def test_direct_surface_load_invalid_inputs(self) -> None:
        for invalid in (
            {"phi_rad": -0.1}, {"phi_rad": math.pi}, {"phi_rad": math.inf},
            {"radius_m": 0.0}, {"radius_m": True},
            {"surface_load_newtons_per_square_meter": -1.0},
            {"surface_load_newtons_per_square_meter": float("nan")},
            {"surface_load_newtons_per_square_meter": math.inf},
            {"surface_load_newtons_per_square_meter": True},
            {"pressure_pa": float("nan")},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                spherical_dome_membrane_from_surface_load(**{
                    "phi_rad": 0.5, "radius_m": 10.0,
                    "surface_load_newtons_per_square_meter": 8000.0, **invalid})

    def test_invalid_inputs(self) -> None:
        for kwargs in (
            {"phi_rad": -0.1},
            {"phi_rad": math.pi},
            {"radius_m": 0.0},
            {"thickness_m": -1.0},
            {"density_kg_m3": float("nan")},
        ):
            phi = kwargs.pop("phi_rad", 0.5)
            with self.assertRaises(ValueError):
                spherical_dome_membrane_state(phi, **kwargs)


if __name__ == "__main__":
    unittest.main()

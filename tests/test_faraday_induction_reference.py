"""Scientific acceptance of Faraday electromagnetic-induction closed-form references."""

import math
import unittest

from ssislib.ac_transmission_reference import ideal_transformer
from ssislib.circuit_law_reference import ohm_current
from ssislib.faraday_induction_reference import (
    INDUCTION_RELATIONS,
    VIDEO_B_TESLA,
    VIDEO_LENGTH_M,
    VIDEO_N_TURNS,
    ac_generator_emf,
    eddy_circulating_current,
    eddy_current_drag_force,
    faraday_emf,
    generator_flux,
    induced_current,
    induction_relation_function,
    inductive_reactance,
    inductor_emf,
    inductor_stored_energy,
    lenz_emf_sign,
    motional_emf,
    mutual_induction_emf,
    mutual_inductor_energy,
    rotating_rod_emf,
    solenoid_inductance,
    uniform_flux,
)
from ssislib.maxwell_vacuum_reference import MU_0


class FaradayInductionReferenceTests(unittest.TestCase):
    def test_uniform_flux_thumbnail_theta_40_deg(self):
        # Infographic: θ = 40°, Φ = 0.76 B A (cos 40° ≈ 0.766).
        theta = math.radians(40.0)
        flux = uniform_flux(1.0, 1.0, theta)
        self.assertAlmostEqual(math.cos(theta), 0.766044443118978, places=12)
        self.assertAlmostEqual(flux, math.cos(theta), places=15)
        self.assertAlmostEqual(flux, 0.766, places=3)
        self.assertEqual(round(flux, 2), 0.77)

    def test_faraday_emf_n_equals_eight(self):
        self.assertEqual(VIDEO_N_TURNS, 8)
        self.assertAlmostEqual(faraday_emf(VIDEO_N_TURNS, 0.25), -2.0, places=15)

    def test_still_magnet_zero_flux_rate_gives_zero_emf(self):
        self.assertEqual(faraday_emf(VIDEO_N_TURNS, 0.0), 0.0)
        self.assertEqual(lenz_emf_sign(0.0), 0)

    def test_lenz_sign_rule(self):
        self.assertEqual(lenz_emf_sign(1.5), -1)
        self.assertEqual(lenz_emf_sign(-0.4), 1)
        self.assertLess(faraday_emf(VIDEO_N_TURNS, 0.3), 0.0)
        self.assertGreater(faraday_emf(VIDEO_N_TURNS, -0.3), 0.0)

    def test_motional_emf_video_signed_speeds(self):
        self.assertEqual(VIDEO_B_TESLA, 0.5)
        self.assertEqual(VIDEO_LENGTH_M, 0.2)
        # 0.5 × 0.2 × 2.20 m/s = 0.22 V
        self.assertAlmostEqual(
            motional_emf(VIDEO_B_TESLA, VIDEO_LENGTH_M, 2.20),
            0.22,
            places=15,
        )
        # 0.5 × 0.2 × (−1.54 m/s) = −0.154 V, displayed as −0.15 V
        signed = motional_emf(VIDEO_B_TESLA, VIDEO_LENGTH_M, -1.54)
        self.assertAlmostEqual(signed, -0.154, places=15)
        self.assertAlmostEqual(signed, -0.15, places=2)

    def test_solenoid_inductance_reuses_maxwell_mu0(self):
        n, area, length = 8.0, 0.01, 0.2
        expected = MU_0 * n * n * area / length
        self.assertAlmostEqual(
            solenoid_inductance(n, area, length),
            expected,
            places=18,
        )
        self.assertAlmostEqual(
            solenoid_inductance(n, area, length, mu0=MU_0),
            expected,
            places=18,
        )

    def test_inductor_emf_opposes_current_change(self):
        self.assertAlmostEqual(inductor_emf(0.5, 2.0), -1.0, places=15)
        self.assertEqual(inductor_emf(0.5, 0.0), 0.0)

    def test_ac_generator_thumbnail_and_peak_identity(self):
        n = float(VIDEO_N_TURNS)
        b = VIDEO_B_TESLA
        area = 0.04
        omega = 10.0
        # Thumbnail: ωt = 72°, ε = 0.95 ε_max (sin 72° ≈ 0.951).
        phase = math.radians(72.0)
        time_s = phase / omega
        emf_max = n * b * area * omega
        emf = ac_generator_emf(n, b, area, omega, time_s)
        self.assertAlmostEqual(math.sin(phase), 0.9510565162951535, places=12)
        self.assertAlmostEqual(emf / emf_max, math.sin(phase), places=15)
        self.assertAlmostEqual(emf / emf_max, 0.95, places=2)
        peak_time = (math.pi / 2.0) / omega
        self.assertAlmostEqual(
            ac_generator_emf(n, b, area, omega, peak_time),
            emf_max,
            places=12,
        )

    def test_generator_faraday_identity(self):
        n, b, area, omega = 8.0, 0.5, 0.04, 6.0
        for time_s in (0.0, 0.05, 0.2, 0.4):
            flux = generator_flux(b, area, omega, time_s)
            self.assertAlmostEqual(flux, b * area * math.cos(omega * time_s), places=15)
            dphi_dt = -b * area * omega * math.sin(omega * time_s)
            self.assertAlmostEqual(
                ac_generator_emf(n, b, area, omega, time_s),
                faraday_emf(n, dphi_dt),
                places=12,
            )

    def test_inductor_energy_and_passive_mutual_bound(self):
        self.assertAlmostEqual(inductor_stored_energy(2.0, 3.0), 9.0, places=15)
        self.assertAlmostEqual(inductor_stored_energy(2.0, -3.0), 9.0, places=15)
        energy = mutual_inductor_energy(2.0, 2.0, 1.0, 1.0, -1.0)
        self.assertAlmostEqual(energy, 1.0, places=15)
        self.assertGreaterEqual(mutual_inductor_energy(1.0, 1.0, 1.0, 2.0, -2.0), 0.0)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            uniform_flux(1.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            uniform_flux(float("nan"), 1.0, 0.0)
        with self.assertRaises(ValueError):
            faraday_emf(0.0, 1.0)
        with self.assertRaises(ValueError):
            faraday_emf(VIDEO_N_TURNS, float("inf"))
        with self.assertRaises(ValueError):
            faraday_emf(True, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lenz_emf_sign(float("-inf"))
        with self.assertRaises(ValueError):
            motional_emf(0.5, -0.2, 1.0)
        with self.assertRaises(ValueError):
            solenoid_inductance(8.0, 0.01, 0.0)
        with self.assertRaises(ValueError):
            solenoid_inductance(8.0, 0.01, 0.2, mu0=0.0)
        with self.assertRaises(ValueError):
            inductor_emf(-1.0, 1.0)
        with self.assertRaises(ValueError):
            inductor_stored_energy(0.0, 1.0)
        with self.assertRaises(ValueError):
            mutual_inductor_energy(1.0, 1.0, 1.1, 1.0, 1.0)
        with self.assertRaises(ValueError):
            generator_flux(0.5, 0.04, float("nan"), 0.0)
        with self.assertRaises(ValueError):
            ac_generator_emf(8.0, 0.5, 0.0, 1.0, 0.0)
        with self.assertRaises(ValueError):
            ac_generator_emf(8.0, 1e308, 1e308, 1e308, math.pi / 2.0)



class ElectromagneticInductionCompletionTests(unittest.TestCase):
    """Missing closed forms of the fifteen electromagnetic-induction relationships."""

    def test_rotating_rod_emf_values_and_signs(self):
        # (1/2) × 0.5 T × 10 rad/s × (0.2 m)² = 0.1 V
        self.assertAlmostEqual(rotating_rod_emf(0.5, 0.2, 10.0), 0.1, places=15)
        self.assertEqual(rotating_rod_emf(0.5, 0.2, 0.0), 0.0)
        self.assertAlmostEqual(rotating_rod_emf(0.5, 0.2, -10.0), -0.1, places=15)
        self.assertAlmostEqual(rotating_rod_emf(-0.5, 0.2, 10.0), -0.1, places=15)
        # Tip speed ω ℓ: the rod emf is half the motional emf of a rod translating at the tip speed.
        self.assertAlmostEqual(
            rotating_rod_emf(0.5, 0.2, 10.0),
            0.5 * motional_emf(0.5, 0.2, 0.2 * 10.0),
            places=15,
        )

    def test_mutual_induction_emf_opposes_primary_change(self):
        self.assertAlmostEqual(mutual_induction_emf(0.3, 2.0), -0.6, places=15)
        self.assertAlmostEqual(mutual_induction_emf(0.3, -2.0), 0.6, places=15)
        self.assertAlmostEqual(mutual_induction_emf(-0.3, 2.0), 0.6, places=15)
        self.assertEqual(mutual_induction_emf(0.0, 2.0), 0.0)
        self.assertEqual(mutual_induction_emf(0.3, 0.0), 0.0)
        # M = L reduces mutual induction to self-induction.
        self.assertEqual(mutual_induction_emf(0.5, 2.0), inductor_emf(0.5, 2.0))

    def test_induced_current_reuses_ohm_current(self):
        self.assertAlmostEqual(induced_current(2.0, 4.0), 0.5, places=15)
        self.assertAlmostEqual(induced_current(-2.0, 4.0), -0.5, places=15)
        self.assertEqual(induced_current(0.0, 4.0), 0.0)
        emf = faraday_emf(VIDEO_N_TURNS, 0.25)
        self.assertEqual(induced_current(emf, 4.0), ohm_current(emf, 4.0))
        self.assertAlmostEqual(induced_current(emf, 4.0), -0.5, places=15)

    def test_eddy_circulating_current_and_lenz_drag(self):
        # 0.5 T × 0.2 m × 2 m/s / 2 Ω = 0.1 A
        self.assertAlmostEqual(eddy_circulating_current(0.5, 0.2, 2.0, 2.0), 0.1, places=15)
        self.assertAlmostEqual(eddy_circulating_current(0.5, 0.2, -2.0, 2.0), -0.1, places=15)
        self.assertEqual(eddy_circulating_current(0.5, 0.2, 0.0, 2.0), 0.0)
        self.assertEqual(eddy_circulating_current(0.0, 0.2, 2.0, 2.0), 0.0)
        drag = eddy_current_drag_force(0.5, 0.2, 2.0, 2.0)
        self.assertAlmostEqual(drag, -0.01, places=15)
        self.assertGreater(eddy_current_drag_force(0.5, 0.2, -2.0, 2.0), 0.0)
        self.assertEqual(eddy_current_drag_force(0.5, 0.2, 0.0, 2.0), 0.0)
        # Drag power balances Joule heat of the circulating current.
        current = eddy_circulating_current(0.5, 0.2, 2.0, 2.0)
        self.assertAlmostEqual(-drag * 2.0, current * current * 2.0, places=15)

    def test_eddy_drag_matches_brake_reference_deceleration(self):
        from ssislib.eddy_brake_reference import eddy_brake_entry

        m, r, b, w, length, v0 = 0.1, 0.5, 1.0, 0.2, 0.3, 2.0
        brake = eddy_brake_entry(
            mass_kg=m, resistance_ohm=r, b_tesla=b, width_m=w, loop_length_m=length, v0_mps=v0
        )
        # dv/dt = −k v with k = B² w² / (m R); critical speed k × loop length.
        k = -eddy_current_drag_force(b, w, v0, r) / (m * v0)
        self.assertAlmostEqual(brake["v_crit_mps"], k * length, places=15)

    def test_inductive_reactance_values(self):
        self.assertEqual(inductive_reactance(0.0, 0.2), 0.0)
        self.assertAlmostEqual(inductive_reactance(50.0, 0.2), 2.0 * math.pi * 50.0 * 0.2, places=12)
        self.assertAlmostEqual(inductive_reactance(60.0, 1.0), 376.99111843077515, places=12)
        # X_L / (ω L) = 1 with ω = 2 π f.
        self.assertAlmostEqual(inductive_reactance(50.0, 0.2) / (2.0 * math.pi * 50.0 * 0.2), 1.0, places=15)

    def test_existing_boundaries_of_covered_relations(self):
        self.assertAlmostEqual(uniform_flux(0.5, 0.04, 0.0), 0.02, places=15)
        self.assertAlmostEqual(uniform_flux(0.5, 0.04, math.pi / 2.0), 0.0, places=15)
        self.assertAlmostEqual(uniform_flux(0.5, 0.04, math.pi), -0.02, places=15)
        self.assertAlmostEqual(uniform_flux(-0.5, 0.04, 0.0), -0.02, places=15)
        quarter = (math.pi / 2.0) / 6.0
        self.assertAlmostEqual(generator_flux(0.5, 0.04, 6.0, 0.0), 0.02, places=15)
        self.assertAlmostEqual(generator_flux(0.5, 0.04, 6.0, quarter), 0.0, places=15)
        self.assertEqual(ac_generator_emf(8.0, 0.5, 0.04, 6.0, 0.0), 0.0)
        self.assertAlmostEqual(ac_generator_emf(8.0, 0.5, 0.04, -6.0, quarter), 8.0 * 0.5 * 0.04 * 6.0, places=12)
        self.assertEqual(inductor_stored_energy(2.0, 0.0), 0.0)
        transformer = ideal_transformer(100.0, 200.0, 50.0)
        self.assertAlmostEqual(transformer["turns_ratio"], 0.25, places=15)
        self.assertAlmostEqual(transformer["v_secondary"] / 100.0, 50.0 / 200.0, places=15)

    def test_relation_index_covers_fifteen_owners(self):
        self.assertEqual(len(INDUCTION_RELATIONS), 15)
        self.assertEqual([row[0] for row in INDUCTION_RELATIONS], list(range(1, 16)))
        self.assertEqual(len({row[1] for row in INDUCTION_RELATIONS}), 15)
        for number, _, _, module, function in INDUCTION_RELATIONS:
            owner = induction_relation_function(number)
            self.assertTrue(callable(owner))
            self.assertEqual(owner.__module__, "ssislib." + module)
            self.assertEqual(owner.__name__, function)
        self.assertIs(induction_relation_function(13), ideal_transformer)
        for bad in (0, 16, -1, True, 1.0, "1", None):
            with self.assertRaises(ValueError):
                induction_relation_function(bad)

    def test_invalid_inputs_of_new_relations_rejected(self):
        nan, inf = float("nan"), float("inf")
        bad_calls = (
            lambda: rotating_rod_emf(0.5, 0.0, 1.0),
            lambda: rotating_rod_emf(0.5, -0.2, 1.0),
            lambda: rotating_rod_emf(nan, 0.2, 1.0),
            lambda: rotating_rod_emf(0.5, 0.2, inf),
            lambda: rotating_rod_emf(0.5, 0.2, True),
            lambda: rotating_rod_emf(1e308, 1e308, 1.0),
            lambda: mutual_induction_emf(nan, 1.0),
            lambda: mutual_induction_emf(0.3, -inf),
            lambda: mutual_induction_emf(True, 1.0),
            lambda: mutual_induction_emf(0.3, "1"),
            lambda: induced_current(1.0, 0.0),
            lambda: induced_current(1.0, -4.0),
            lambda: induced_current(nan, 4.0),
            lambda: induced_current(1.0, inf),
            lambda: induced_current(1.0, True),
            lambda: induced_current(True, 4.0),
            lambda: eddy_circulating_current(0.5, 0.0, 2.0, 2.0),
            lambda: eddy_circulating_current(0.5, 0.2, 2.0, 0.0),
            lambda: eddy_circulating_current(0.5, 0.2, nan, 2.0),
            lambda: eddy_circulating_current(0.5, 0.2, 2.0, -2.0),
            lambda: eddy_current_drag_force(0.5, -0.2, 2.0, 2.0),
            lambda: eddy_current_drag_force(0.5, 0.2, inf, 2.0),
            lambda: eddy_current_drag_force(nan, 0.2, 2.0, 2.0),
            lambda: eddy_current_drag_force(0.5, 0.2, 2.0, 0.0),
            lambda: eddy_current_drag_force(0.5, 0.2, 2.0, True),
            lambda: eddy_current_drag_force(1e200, 1e200, 2.0, 2.0),
            lambda: inductive_reactance(-1.0, 0.2),
            lambda: inductive_reactance(50.0, 0.0),
            lambda: inductive_reactance(50.0, -0.2),
            lambda: inductive_reactance(nan, 0.2),
            lambda: inductive_reactance(50.0, inf),
            lambda: inductive_reactance(True, 0.2),
            lambda: inductive_reactance(1e308, 1e308),
        )
        for index, call in enumerate(bad_calls):
            with self.subTest(index=index), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()

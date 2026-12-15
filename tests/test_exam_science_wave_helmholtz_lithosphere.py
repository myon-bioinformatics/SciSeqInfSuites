"""Tests for the Helmholtz-to-lithosphere exam-science wave (24 models).

Each wave keeps its exact-count and per-model assertions in its own test
file so parallel waves never edit the shared catalog test.
"""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ssislib import exam_science_catalog as catalog
from ssislib.exam_science_catalog import EXAM_REFERENCE_CATALOG, solve_exam_reference
from ssislib.exam_science_wave_helmholtz_lithosphere import MODELS


class HelmholtzLithosphereWaveTests(unittest.TestCase):
    def test_wave_registration(self) -> None:
        self.assertEqual(len(MODELS), 24)
        self.assertGreaterEqual(len(EXAM_REFERENCE_CATALOG), 104)
        for system_id, model in MODELS.items():
            with self.subTest(system_id=system_id):
                self.assertIs(EXAM_REFERENCE_CATALOG[system_id], model)
                out = solve_exam_reference(system_id)
                self.assertTrue(all(math.isfinite(float(v)) for v in out.values()))

    def test_duplicate_reference_id_fails_loudly(self) -> None:
        system_id = next(iter(MODELS))
        with patch.dict(catalog.EXAM_REFERENCE_CATALOG,
                        {**catalog.EXAM_REFERENCE_BASE_CATALOG,
                         system_id: MODELS[system_id]}, clear=True):
            with self.assertRaisesRegex(ValueError, "duplicate exam reference system_id"):
                catalog._register_wave_models()
        with patch.dict(catalog.EXAM_REFERENCE_CATALOG,
                        catalog.EXAM_REFERENCE_BASE_CATALOG, clear=True):
            fake_names = [SimpleNamespace(name=f"exam_science_wave_{slug}")
                          for slug in ("a", "b")]
            with patch.object(catalog.pkgutil, "iter_modules", return_value=fake_names), \
                 patch.object(catalog.importlib, "import_module",
                              return_value=SimpleNamespace(MODELS={system_id: MODELS[system_id]})):
                with self.assertRaisesRegex(ValueError, "duplicate exam reference system_id"):
                    catalog._register_wave_models()
        # Discovery is not allowed to shadow the base or leave a stray mapping.
        self.assertIs(EXAM_REFERENCE_CATALOG[system_id], MODELS[system_id])

    def test_wave_models(self) -> None:
        helm = solve_exam_reference("helmholtz_coil_field")
        self.assertGreater(float(helm["center_field_t"]), 1.0e-3)
        self.assertAlmostEqual(float(helm["relative_uniformity"]), 1.0, places=12)
        fouc = solve_exam_reference("foucault_coriolis_precession")
        self.assertGreater(float(fouc["east_deflection_m"]), 0.0)
        self.assertGreater(float(fouc["foucault_period_h"]), 24.0)
        auto = solve_exam_reference("autocatalytic_reaction_kinetics")
        self.assertAlmostEqual(float(auto["conc_a_m"]) + float(auto["conc_b_m"]), 1.0, places=12)
        self.assertGreater(float(auto["conc_b_m"]), 0.5)
        luria = solve_exam_reference("luria_delbruck_poisson")
        self.assertAlmostEqual(float(luria["zero_mutant_fraction_p0"]) + float(luria["mutant_culture_fraction"]), 1.0, places=12)
        self.assertGreater(float(luria["expected_mutation_events"]), 0.5)
        wind = solve_exam_reference("windkessel_arterial_pressure")
        self.assertLess(float(wind["diastolic_pressure_mmhg"]), 120.0)
        self.assertAlmostEqual(float(wind["mean_arterial_pressure_mmhg"]), 85.0, places=9)
        wave = solve_exam_reference("water_wave_dispersion")
        self.assertGreater(float(wave["phase_velocity_mps"]), float(wave["group_velocity_mps"]))
        visc = solve_exam_reference("viscoelastic_maxwell_relaxation")
        self.assertAlmostEqual(float(visc["elastic_energy_j_m3"]) + float(visc["dissipated_energy_j_m3"]), 50.0, places=9)
        self.assertLess(float(visc["stress_pa"]), 1.0e4)
        diel = solve_exam_reference("dielectric_capacitor_energy")
        self.assertGreater(float(diel["pull_force_n"]), 0.0)
        self.assertGreater(float(diel["stored_energy_j"]), 0.0)
        beer = solve_exam_reference("beer_lambert_photochemistry")
        self.assertAlmostEqual(float(beer["absorbance"]), 1.5, places=9)
        self.assertAlmostEqual(float(beer["transmittance"]) + float(beer["absorbed_flux_w_m2"]) / 100.0, 1.0, places=12)
        berg = solve_exam_reference("bergman_glucose_insulin")
        self.assertLess(float(berg["steady_glucose_mg_dl"]), 90.0)
        self.assertGreater(float(berg["insulin_sensitivity_si"]), 0.0)
        seir = solve_exam_reference("seir_epidemic_threshold")
        self.assertAlmostEqual(float(seir["r0"]), 5.0, places=9)
        self.assertAlmostEqual(float(seir["herd_immunity_threshold"]), 0.8, places=9)
        self.assertGreater(float(seir["initial_growth_rate_per_day"]), 0.0)
        edd = solve_exam_reference("eddington_luminosity_limit")
        self.assertGreater(float(edd["eddington_luminosity_w"]), 1.0e30)
        self.assertLess(float(edd["eddington_ratio"]), 1.0e-4)
        gauss = solve_exam_reference("gauss_charged_sphere")
        self.assertGreater(float(gauss["electric_field_v_m"]), 0.0)
        self.assertGreater(float(gauss["self_energy_j"]), 0.0)
        beats = solve_exam_reference("coupled_pendulum_beats")
        self.assertGreater(float(beats["omega_anti_phase_rad_s"]), float(beats["omega_in_phase_rad_s"]))
        self.assertGreater(float(beats["energy_transfer_time_s"]), 0.0)
        marc = solve_exam_reference("marcus_electron_transfer")
        self.assertAlmostEqual(float(marc["activation_energy_ev"]), 0.0, places=12)
        self.assertAlmostEqual(float(marc["rate_constant_per_s"]), 1.0e12, places=3)
        fold = solve_exam_reference("two_state_protein_folding")
        self.assertGreater(float(fold["midpoint_denaturant_m"]), 3.5)
        self.assertGreater(float(fold["folded_fraction"]), 0.9)
        renal = solve_exam_reference("renal_clearance_gfr")
        self.assertAlmostEqual(float(renal["clearance_ml_min"]), 90.0, places=9)
        self.assertAlmostEqual(float(renal["fractional_excretion"]), 0.75, places=9)
        mantle = solve_exam_reference("mantle_rayleigh_convection")
        self.assertEqual(float(mantle["is_convecting"]), 1.0)
        self.assertGreater(float(mantle["nusselt_number"]), 10.0)
        eb = solve_exam_reference("crossed_eb_cycloid_drift")
        self.assertAlmostEqual(float(eb["drift_speed_mps"]), 1.0e5, places=6)
        self.assertGreater(float(eb["x_m"]), 0.0)
        rdop = solve_exam_reference("relativistic_doppler_optics")
        self.assertGreater(float(rdop["observed_freq_hz"]), 5.0e14)
        self.assertLess(float(rdop["redshift_z"]), 0.0)
        dh = solve_exam_reference("debye_huckel_activity")
        self.assertAlmostEqual(float(dh["ionic_strength_mol_kg"]), 0.01, places=12)
        self.assertLess(float(dh["mean_activity_coeff"]), 1.0)
        chan = solve_exam_reference("boltzmann_ion_channel")
        self.assertGreater(float(chan["open_probability"]), 0.5)
        self.assertLess(float(chan["channel_current_pa"]), 0.0)
        dav = solve_exam_reference("davenport_acid_base")
        self.assertAlmostEqual(float(dav["ph"]), 7.4, delta=0.05)
        lith = solve_exam_reference("oceanic_lithosphere_cooling")
        self.assertGreater(float(lith["seafloor_depth_m"]), 2500.0)
        self.assertGreater(float(lith["heat_flow_w_m2"]), 0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("foucault_coriolis_precession", latitude_deg=95.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("luria_delbruck_poisson", n_final_cells=100.0, n0_cells=1000.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("dielectric_capacitor_energy", insertion_x_m=0.2)
        with self.assertRaises(ValueError):
            solve_exam_reference("gauss_charged_sphere", sphere_radius_m=0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("renal_clearance_gfr", gfr_ml_min=0.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("relativistic_doppler_optics", beta=1.0)
        with self.assertRaises(ValueError):
            solve_exam_reference("oceanic_lithosphere_cooling", mantle_temp_k=200.0)


if __name__ == "__main__":
    unittest.main()

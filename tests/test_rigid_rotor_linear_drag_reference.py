"""Scientific acceptance of rigid-rotor linear-drag closed forms."""

import math
import unittest

from ssislib.damped_driven_oscillator_reference import damped_driven_oscillator_steady
from ssislib.math_primitives import relaxation_weights
from ssislib.pickup_bed_drag_reference import bed_drag_coefficients
from ssislib.rigid_rotor_linear_drag_reference import (
    rigid_rotor_linear_drag_facts,
    rigid_rotor_linear_drag_state,
    rigid_rotor_vacuum_limit,
)
from ssislib.rotation_line_mechanisms_reference import oldham_coupling_state
from ssislib.spin_precession_reference import spin_precession_state


class RigidRotorLinearDragReferenceTests(unittest.TestCase):
    def test_closed_form_matches_exponential_decay(self):
        t = 1.25
        inertia = 0.4
        drag = 0.2
        omega0 = 8.0
        state = rigid_rotor_linear_drag_state(
            t, inertia_kg_m2=inertia, drag_b=drag, omega0_rad_s=omega0
        )
        tau = inertia / drag
        decay, _rise = relaxation_weights(t / tau)
        self.assertAlmostEqual(state["tau_s"], tau, places=15)
        self.assertAlmostEqual(state["omega_rad_s"], omega0 * math.exp(-(drag / inertia) * t), places=15)
        self.assertAlmostEqual(state["omega_rad_s"], omega0 * decay, places=15)
        energy0 = 0.5 * inertia * omega0 * omega0
        self.assertAlmostEqual(state["energy0_j"], energy0, places=15)
        self.assertAlmostEqual(
            state["kinetic_energy_j"],
            energy0 * math.exp(-2.0 * (drag / inertia) * t),
            places=15,
        )
        self.assertAlmostEqual(
            state["kinetic_energy_j"],
            0.5 * inertia * state["omega_rad_s"] ** 2,
            places=15,
        )
        self.assertTrue(state["decays"])
        self.assertFalse(state["vacuum_limit"])

    def test_zero_drag_keeps_omega_and_energy_constant(self):
        omega0 = -6.0
        inertia = 2.0
        start = rigid_rotor_linear_drag_state(
            0.0, inertia_kg_m2=inertia, drag_b=0.0, omega0_rad_s=omega0
        )
        later = rigid_rotor_vacuum_limit(4.0, inertia_kg_m2=inertia, omega0_rad_s=omega0)
        self.assertEqual(start["omega_rad_s"], omega0)
        self.assertEqual(later["omega_rad_s"], omega0)
        self.assertEqual(later["kinetic_energy_j"], start["kinetic_energy_j"])
        self.assertTrue(later["vacuum_limit"])
        self.assertFalse(later["decays"])
        self.assertTrue(math.isinf(later["tau_s"]))

    def test_positive_drag_decays_and_near_zero_drag_approaches_vacuum(self):
        damped = rigid_rotor_linear_drag_state(2.0, drag_b=0.5, omega0_rad_s=5.0)
        self.assertLess(abs(damped["omega_rad_s"]), 5.0)
        self.assertLess(damped["kinetic_energy_j"], damped["energy0_j"])
        vacuum = rigid_rotor_vacuum_limit(2.0, omega0_rad_s=5.0)
        nearly = rigid_rotor_linear_drag_state(2.0, drag_b=1.0e-12, omega0_rad_s=5.0)
        self.assertAlmostEqual(nearly["omega_rad_s"], vacuum["omega_rad_s"], places=9)
        self.assertAlmostEqual(nearly["kinetic_energy_j"], vacuum["kinetic_energy_j"], places=9)

    def test_strong_wind_and_golden_ratio_are_not_this_law(self):
        facts = rigid_rotor_linear_drag_facts()
        self.assertFalse(facts["strong_wind_is_vacuum_limit"])
        self.assertFalse(facts["set_b_near_zero_because_wind_is_strong"])
        self.assertFalse(facts["golden_ratio_in_drag_law"])
        self.assertFalse(facts["golden_spin_conserves_energy"])
        self.assertTrue(facts["is_dissipation_law"])
        self.assertFalse(facts["is_geometry"])
        self.assertFalse(facts["animation"])
        # Linear drag with a positive b still decays; geometry is not invoked.
        state = rigid_rotor_linear_drag_state(1.0, drag_b=0.3, omega0_rad_s=4.0)
        self.assertFalse(state["golden_ratio_in_drag_law"])
        self.assertFalse(state["golden_spin_conserves_energy"])
        self.assertFalse(state["strong_wind_is_vacuum_limit"])
        self.assertLess(state["kinetic_energy_j"], state["energy0_j"])

    def test_does_not_overload_existing_drag_or_spin_apis(self):
        oscillator = damped_driven_oscillator_steady(4.0)
        self.assertIn("amplitude_m", oscillator)
        spin = spin_precession_state(0.0)
        self.assertIn("mz", spin)
        bed = bed_drag_coefficients()
        self.assertIn("drag_up_n", bed)
        coupling = oldham_coupling_state(0.0)
        self.assertIn("theta_out_rad", coupling)

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            rigid_rotor_linear_drag_state(-0.1)
        with self.assertRaises(ValueError):
            rigid_rotor_linear_drag_state(1.0, inertia_kg_m2=0.0)
        with self.assertRaises(ValueError):
            rigid_rotor_linear_drag_state(1.0, drag_b=-0.1)
        with self.assertRaises(ValueError):
            rigid_rotor_linear_drag_state(1.0, omega0_rad_s=math.nan)


if __name__ == "__main__":
    unittest.main()

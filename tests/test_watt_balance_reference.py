"""Tests for ssislib.watt_balance_reference."""

import math
import unittest

from ssislib.watt_balance_reference import (
    laser_interferometer_velocity,
    watt_balance_mass,
    watt_balance_reference,
)


class WattBalanceReferenceTests(unittest.TestCase):
    def test_mass_is_independent_of_magnetic_field_scale(self) -> None:
        # True mass 1.0 kg; scale B*L by two different values -> V and 1/I cancel out
        m_true = 1.0
        g = 9.80665
        v_coil = 0.002  # 2 mm/s
        for bl in (5.0, 25.0):
            voltage = bl * v_coil
            current = (m_true * g) / bl
            m_est = watt_balance_mass(voltage, current, v_coil, gravity=g)
            self.assertAlmostEqual(m_est, m_true, places=12)

    def test_laser_interferometer_watt_balance_reference(self) -> None:
        # He-Ne laser 632.8 nm, 10000 fringes in 1.582 s -> v = 0.002 m/s
        lam = 632.8e-9
        n_fringes = 10000.0
        dur = 1.582
        vel = laser_interferometer_velocity(n_fringes, lam, dur)
        self.assertAlmostEqual(vel, 0.002, places=9)

        res = watt_balance_reference(0.04, 0.4903325, n_fringes, lam, dur, gravity=9.80665)
        self.assertAlmostEqual(res["mass_kg"], 1.0, places=9)
        self.assertAlmostEqual(res["electrical_power_w"], res["mechanical_power_w"], places=12)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            watt_balance_mass(0.0, 1.0, 0.1)
        with self.assertRaises(ValueError):
            watt_balance_mass(1.0, True, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            laser_interferometer_velocity(100.0, 632.8e-9, math.nan)


if __name__ == "__main__":
    unittest.main()

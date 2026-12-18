"""Scientific acceptance of Wheatstone bridge closed-form reference."""

import unittest

from ssislib.wheatstone_bridge_reference import (
    wheatstone_bridge_state,
    wheatstone_loaded_voltage,
)


class WheatstoneBridgeReferenceTests(unittest.TestCase):
    def test_balanced_zero_bridge_voltage(self) -> None:
        res = wheatstone_bridge_state(
            r1_ohm=100.0, r2_ohm=200.0, r3_ohm=150.0, r4_ohm=300.0, v_supply_v=10.0
        )
        self.assertEqual(res["is_balanced"], 1.0)
        self.assertAlmostEqual(res["v_bridge_v"], 0.0, places=12)

    def test_unbalanced_closed_form(self) -> None:
        res = wheatstone_bridge_state(
            r1_ohm=100.0, r2_ohm=100.0, r3_ohm=100.0, r4_ohm=200.0, v_supply_v=12.0
        )
        self.assertEqual(res["is_balanced"], 0.0)
        # V_B = 6 V, V_D = 8 V → V_BD = -2 V
        self.assertAlmostEqual(res["v_b_v"], 6.0, places=12)
        self.assertAlmostEqual(res["v_d_v"], 8.0, places=12)
        self.assertAlmostEqual(res["v_bridge_v"], -2.0, places=12)
        self.assertAlmostEqual(res["r_thevenin_ohm"], 50.0 + 200.0 / 3.0, places=12)

    def test_loaded_thevenin_divider(self) -> None:
        open_state = wheatstone_bridge_state(
            r1_ohm=100.0, r2_ohm=100.0, r3_ohm=100.0, r4_ohm=200.0, v_supply_v=12.0
        )
        loaded = wheatstone_loaded_voltage(
            r1_ohm=100.0,
            r2_ohm=100.0,
            r3_ohm=100.0,
            r4_ohm=200.0,
            v_supply_v=12.0,
            r_load_ohm=open_state["r_thevenin_ohm"],
        )
        self.assertAlmostEqual(loaded["v_load_v"], 0.5 * open_state["v_bridge_v"], places=12)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            wheatstone_bridge_state(r1_ohm=0.0)
        with self.assertRaises(ValueError):
            wheatstone_loaded_voltage(r_load_ohm=-1.0)


if __name__ == "__main__":
    unittest.main()

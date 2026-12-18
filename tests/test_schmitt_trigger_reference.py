"""Scientific acceptance of Schmitt-trigger threshold closed forms."""

import unittest

from ssislib.schmitt_trigger_reference import (
    schmitt_inverting_thresholds,
    schmitt_noninverting_thresholds,
)


class SchmittTriggerReferenceTests(unittest.TestCase):
    def test_inverting_symmetric_thresholds(self) -> None:
        res = schmitt_inverting_thresholds(r1_ohm=1.0e3, r2_ohm=9.0e3, v_sat_v=10.0)
        self.assertAlmostEqual(res["beta"], 0.1, places=15)
        self.assertAlmostEqual(res["v_th_high_v"], 1.0, places=15)
        self.assertAlmostEqual(res["v_th_low_v"], -1.0, places=15)
        self.assertAlmostEqual(res["hysteresis_v"], 2.0, places=15)

    def test_noninverting_with_reference(self) -> None:
        res = schmitt_noninverting_thresholds(
            r1_ohm=1.0e3, r2_ohm=1.0e3, v_sat_v=10.0, v_ref_v=2.0
        )
        self.assertAlmostEqual(res["alpha"], 0.5, places=15)
        self.assertAlmostEqual(res["v_th_high_v"], 6.0, places=15)
        self.assertAlmostEqual(res["v_th_low_v"], -4.0, places=15)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            schmitt_inverting_thresholds(r1_ohm=0.0)
        with self.assertRaises(ValueError):
            schmitt_noninverting_thresholds(v_sat_v=-1.0)


if __name__ == "__main__":
    unittest.main()

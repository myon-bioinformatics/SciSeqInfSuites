import unittest

from ssislib.tactile_transducer import transduce_touch


class TactileTransducerTests(unittest.TestCase):
    def test_smooth_cold_vs_sharp_hot_transduction(self):
        smooth_cold = transduce_touch(roughness=0.0, temperature_c=5.0)
        self.assertEqual(smooth_cold["thermal_sensation"], "cold")
        self.assertEqual(len(smooth_cold["wave"]["components"]), 1)
        self.assertEqual(smooth_cold["wave"]["schema"], "ssis-wave/1")

        sharp_hot = transduce_touch(roughness=1.0, temperature_c=48.0)
        self.assertEqual(sharp_hot["thermal_sensation"], "hot")
        self.assertGreater(len(sharp_hot["wave"]["components"]), 1)

    def test_rejects_invalid_inputs(self):
        for bad in (-0.1, 1.1, float("nan"), True):
            with self.assertRaises(ValueError):
                transduce_touch(roughness=bad)
        with self.assertRaises(ValueError):
            transduce_touch(temperature_c=-300.0)


if __name__ == "__main__":
    unittest.main()

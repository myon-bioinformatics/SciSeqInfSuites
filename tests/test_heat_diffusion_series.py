"""Scientific acceptance of the finite sine series for 1D heat diffusion."""
import math
import unittest

from ssislib.heat_diffusion_1d_reference import heat_diffusion_1d_mode, heat_diffusion_1d_series


class HeatDiffusionSeriesTests(unittest.TestCase):
    def test_single_mode_matches_the_existing_peak(self):
        peak = heat_diffusion_1d_mode(50.0, t_amp_k=100.0, mode_n=1)
        series = heat_diffusion_1d_series(50.0, 0.5, ((1, 100.0),))
        self.assertAlmostEqual(series, peak["peak_temperature_k"], places=9)

    def test_second_mode_decays_four_times_faster_in_the_exponent(self):
        slow = heat_diffusion_1d_series(20.0, 0.5, ((1, 1.0),))
        fast = heat_diffusion_1d_series(20.0, 0.25, ((2, 1.0),))
        ratio = math.log(fast) / math.log(slow)
        self.assertAlmostEqual(ratio, 4.0, places=9)

    def test_series_adds_independent_modes(self):
        combined = heat_diffusion_1d_series(10.0, 0.25, ((1, 2.0), (2, -0.5)))
        separate = (
            heat_diffusion_1d_series(10.0, 0.25, ((1, 2.0),))
            + heat_diffusion_1d_series(10.0, 0.25, ((2, -0.5),))
        )
        self.assertAlmostEqual(combined, separate, places=12)

    def test_rejects_bad_modes_and_position(self):
        with self.assertRaises(ValueError):
            heat_diffusion_1d_series(1.0, 0.5, ())
        with self.assertRaises(ValueError):
            heat_diffusion_1d_series(1.0, 1.5, ((1, 1.0),))
        with self.assertRaises(ValueError):
            heat_diffusion_1d_series(1.0, 0.5, ((1, 1.0), (1, 2.0)))


if __name__ == "__main__":
    unittest.main()

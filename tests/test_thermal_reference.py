import math, unittest

from ssislib.thermal_reference import (
    carnot_efficiency, carnot_heating_cop, curzon_ahlborn_efficiency,
)


class ThermalReferenceTests(unittest.TestCase):
    def test_known_absolute_temperature_ratio(self):
        # 100 K and 400 K: exact symbolic values 3/4, 1/2 and 4/3.
        cold, hot = 100 - 273.15, 400 - 273.15
        self.assertAlmostEqual(carnot_efficiency(cold, hot), 0.75)
        self.assertAlmostEqual(curzon_ahlborn_efficiency(cold, hot), 0.5)
        self.assertAlmostEqual(carnot_heating_cop(cold, hot), 4 / 3)

    def test_openstax_heating_example(self):
        self.assertAlmostEqual(carnot_heating_cop(-15, 45), 318.15 / 60)
        self.assertAlmostEqual(carnot_heating_cop(0, 20), 293.15 / 20)

    def test_bounds_and_scaling(self):
        for cold_k in (1, 100, 300):
            for hot_k in (400, 800):
                cold, hot = cold_k - 273.15, hot_k - 273.15
                eta = carnot_efficiency(cold, hot)
                ca = curzon_ahlborn_efficiency(cold, hot)
                self.assertTrue(0 < ca < eta < 1)
                self.assertAlmostEqual(carnot_heating_cop(cold, hot) * eta, 1)
                self.assertAlmostEqual(eta, carnot_efficiency(2*cold_k-273.15, 2*hot_k-273.15))
                self.assertAlmostEqual(ca, curzon_ahlborn_efficiency(2*cold_k-273.15, 2*hot_k-273.15))

    def test_equal_reservoirs_and_monotonicity(self):
        self.assertEqual(carnot_efficiency(20, 20), 0)
        self.assertEqual(curzon_ahlborn_efficiency(20, 20), 0)
        with self.assertRaises(ValueError):
            carnot_heating_cop(20, 20)
        for function in (carnot_efficiency, curzon_ahlborn_efficiency):
            self.assertLess(function(20, 40), function(20, 80))
        self.assertGreater(carnot_heating_cop(20, 40), carnot_heating_cop(20, 80))

    def test_near_equal_reservoirs(self):
        hot = math.nextafter(20.0, math.inf)
        expected = (hot - 20.0) / (hot + 273.15)
        eta = carnot_efficiency(20, hot)
        self.assertEqual(eta, expected)
        self.assertGreater(curzon_ahlborn_efficiency(20, hot), 0)
        self.assertAlmostEqual(carnot_heating_cop(20, hot) * eta, 1)

    def test_invalid_domain(self):
        for function in (carnot_efficiency, curzon_ahlborn_efficiency, carnot_heating_cop):
            for cold, hot in ((-273.15, 20), (-274, 20), (40, 20), (True, 30),
                              (0, math.inf), (math.nan, 30), (0, "30"), (0, 10**1000)):
                with self.subTest(function=function.__name__, cold=cold, hot=hot):
                    with self.assertRaises(ValueError):
                        function(cold, hot)
            with self.assertRaises(ValueError):
                function(0.0, math.ulp(0.0))

    def test_finite_extreme_temperatures(self):
        for function in (carnot_efficiency, curzon_ahlborn_efficiency, carnot_heating_cop):
            self.assertTrue(math.isfinite(function(0, 1e308)))

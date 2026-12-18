"""Scientific acceptance of LIF closed-form membrane trajectory and spike time."""

import math
import unittest

from ssislib.calculus import derivative
from ssislib.leaky_integrate_fire_reference import (
    lif_firing_rate,
    membrane_asymptote_v,
    membrane_voltage_v,
    next_spike_time_s,
)


class LeakyIntegrateFireReferenceTests(unittest.TestCase):
    def test_exact_exponential_solution(self) -> None:
        tau = 0.02
        r = 20.0e6
        v_r = -0.07
        i_ext = 1.0e-9
        v0 = -0.07
        v_inf = membrane_asymptote_v(
            v_rest_v=v_r, membrane_resistance_ohm=r, i_ext_a=i_ext
        )
        self.assertAlmostEqual(v_inf, v_r + r * i_ext, places=15)

        for t in (0.0, 0.005, 0.01, 0.05):
            v = membrane_voltage_v(
                t,
                v0_v=v0,
                v_rest_v=v_r,
                tau_m_s=tau,
                membrane_resistance_ohm=r,
                i_ext_a=i_ext,
            )
            expected = v_inf + (v0 - v_inf) * math.exp(-t / tau)
            self.assertAlmostEqual(v, expected, places=12)

    def test_ode_matches_numerical_derivative(self) -> None:
        tau = 0.02
        r = 20.0e6
        v_r = -0.07
        i_ext = 1.5e-9
        v0 = -0.07

        def v_of_t(t: float) -> float:
            return membrane_voltage_v(
                t,
                v0_v=v0,
                v_rest_v=v_r,
                tau_m_s=tau,
                membrane_resistance_ohm=r,
                i_ext_a=i_ext,
            )

        t = 0.008
        dv_dt = derivative(v_of_t, t, h=1e-7)
        v = v_of_t(t)
        rhs = (-(v - v_r) + r * i_ext) / tau
        self.assertAlmostEqual(dv_dt, rhs, places=6)

    def test_threshold_crossing_time(self) -> None:
        tau = 0.02
        r = 20.0e6
        v_r = -0.07
        v_th = -0.055
        v0 = -0.07
        i_ext = 2.0e-9
        t_spike = next_spike_time_s(
            v0_v=v0,
            v_rest_v=v_r,
            v_th_v=v_th,
            tau_m_s=tau,
            membrane_resistance_ohm=r,
            i_ext_a=i_ext,
        )
        self.assertTrue(math.isfinite(t_spike))
        self.assertGreater(t_spike, 0.0)
        v_at = membrane_voltage_v(
            t_spike,
            v0_v=v0,
            v_rest_v=v_r,
            tau_m_s=tau,
            membrane_resistance_ohm=r,
            i_ext_a=i_ext,
        )
        self.assertAlmostEqual(v_at, v_th, places=10)

    def test_subthreshold_no_spike(self) -> None:
        t_spike = next_spike_time_s(i_ext_a=0.0)
        self.assertTrue(math.isinf(t_spike))

    def test_lif_firing_rate_matches_isi(self) -> None:
        res = lif_firing_rate()
        self.assertGreater(res["firing_rate_hz"], 0.0)
        self.assertAlmostEqual(res["firing_rate_hz"], 1.0 / res["isi_s"], places=12)
        sub = lif_firing_rate(i_ext_a=0.5e-9)
        self.assertEqual(sub["firing_rate_hz"], 0.0)

    def test_invalid_domains(self) -> None:
        with self.assertRaises(ValueError):
            membrane_voltage_v(-1.0)
        with self.assertRaises(ValueError):
            next_spike_time_s(v0_v=-0.04, v_th_v=-0.055)
        with self.assertRaises(ValueError):
            lif_firing_rate(v_th_v=-0.08, v_reset_v=-0.07)


if __name__ == "__main__":
    unittest.main()

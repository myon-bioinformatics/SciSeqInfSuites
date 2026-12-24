"""Scientific acceptance of the typewriter tile feed closed forms."""

from __future__ import annotations

import math, unittest

from ssislib.hooke_law_reference import hooke_elastic_energy, hooke_force
from ssislib.kinematics_reference import rest_drop_time
from ssislib.typewriter_feed_reference import typewriter_feed_reference


class TypewriterFeedReferenceTests(unittest.TestCase):
    def test_feed_reuses_drop_time_and_hooke(self) -> None:
        row = typewriter_feed_reference(
            drop_m=0.08,
            stretch_m=0.02,
            stiffness_n_per_m=40.0,
            gravity_mps2=9.80665,
        )
        self.assertAlmostEqual(row["drop_time_s"], rest_drop_time(0.08, 9.80665), places=12)
        self.assertAlmostEqual(
            row["landing_speed_mps"],
            math.sqrt(2.0 * 9.80665 * 0.08),
            places=12,
        )
        self.assertAlmostEqual(row["rubber_force_n"], hooke_force(40.0, 0.02), places=12)
        self.assertAlmostEqual(row["rubber_energy_j"], hooke_elastic_energy(40.0, 0.02), places=12)
        self.assertLess(row["rubber_force_n"], 0.0)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            typewriter_feed_reference(drop_m=0.0)
        with self.assertRaises(ValueError):
            typewriter_feed_reference(stiffness_n_per_m=0.0)
        with self.assertRaises(ValueError):
            rest_drop_time(-0.01)


if __name__ == "__main__":
    unittest.main()

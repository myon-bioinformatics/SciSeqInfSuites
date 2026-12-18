"""Unit tests for ssislib.etch_sketch_powder_reference."""

import math
import unittest

from ssislib import etch_sketch_powder_reference as ref


class EtchSketchPowderReferenceTests(unittest.TestCase):
    def test_matches_geometric_decay_and_conserves_total(self) -> None:
        res = ref.etch_powder_decay_state(3, erase_fraction=0.2, initial_visibility=1.0)
        self.assertAlmostEqual(res["trace_visibility"], 0.8 ** 3, places=12)
        self.assertAlmostEqual(res["powder_coverage"], 1.0 - 0.8 ** 3, places=12)
        self.assertAlmostEqual(res["conservation_sum"], 1.0, places=12)
        self.assertAlmostEqual(res["half_life_steps"], -math.log(2.0) / math.log(0.8), places=12)

    def test_residual_floor_bounds_long_term_visibility(self) -> None:
        res = ref.etch_powder_decay_state(
            50,
            erase_fraction=0.5,
            initial_visibility=1.0,
            residual_floor=0.05,
        )
        self.assertAlmostEqual(res["trace_visibility"], 0.05, places=12)
        self.assertAlmostEqual(res["conservation_sum"], 1.0, places=12)

    def test_degenerate_erase_fractions(self) -> None:
        none_erased = ref.etch_powder_decay_state(5, erase_fraction=0.0, initial_visibility=0.7)
        self.assertAlmostEqual(none_erased["trace_visibility"], 0.7, places=12)
        self.assertTrue(math.isinf(none_erased["half_life_steps"]))

        fully_erased = ref.etch_powder_decay_state(1, erase_fraction=1.0, initial_visibility=0.9)
        self.assertAlmostEqual(fully_erased["trace_visibility"], 0.0, places=12)
        self.assertEqual(fully_erased["half_life_steps"], 0.0)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            ref.etch_powder_decay_state(-1)
        with self.assertRaises(ValueError):
            ref.etch_powder_decay_state(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ref.etch_powder_decay_state(1, erase_fraction=1.2)
        with self.assertRaises(ValueError):
            ref.etch_powder_decay_state(1, erase_fraction=float("nan"))
        with self.assertRaises(ValueError):
            ref.etch_powder_decay_state(1, initial_visibility=0.3, residual_floor=0.5)


if __name__ == "__main__":
    unittest.main()

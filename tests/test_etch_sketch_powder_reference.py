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

    def test_field_wall_and_interior_cells_follow_the_same_law(self) -> None:
        field = ref.etch_powder_field_state(
            [(0, 1, 0), (2, 1, 0), (4, 1, 0)], columns=5, rows=3, shake_steps=2, erase_fraction=0.2,
        )
        row = field["visibility"][1]
        self.assertAlmostEqual(row[0], 0.64, places=12)  # 🧱 wall cell
        self.assertEqual(row[0], row[2])                 # interior cell
        self.assertEqual(row[0], row[4])                 # other wall
        self.assertEqual((field["carved_cells"], field["wall_cells"]), (3, 2))
        self.assertAlmostEqual(field["residual_ratio"], 0.64, places=12)
        self.assertEqual(field["visibility"][0], [0.0] * 5)
        self.assertAlmostEqual(field["powder_mass"], 15 - 3 * 0.64, places=12)
        self.assertAlmostEqual(field["conservation_sum"], 15.0, places=12)

    def test_field_carve_times_and_recarving(self) -> None:
        field = ref.etch_powder_field_state(
            [(0, 0, 0), (1, 0, 1), (1, 0, 0), (2, 0, 2)],
            columns=3, rows=1, shake_steps=2, erase_fraction=0.5, residual_floor=0.1,
        )
        scalar = [ref.etch_powder_decay_state(n, erase_fraction=0.5, residual_floor=0.1)["trace_visibility"]
                  for n in (2, 1, 0)]
        self.assertEqual(field["visibility"][0], scalar)  # 📉 latest carve wins
        self.assertAlmostEqual(field["residual_ratio"], sum(scalar) / 3, places=12)
        self.assertEqual(field["powder_coverage"][0], [1.0 - v for v in scalar])

    def test_empty_field_is_all_powder(self) -> None:
        field = ref.etch_powder_field_state([], columns=2, rows=2, shake_steps=3)
        self.assertEqual(field["powder_coverage"], [[1.0, 1.0], [1.0, 1.0]])
        self.assertEqual((field["residual_ratio"], field["wall_cells"]), (1.0, 0))

    def test_field_rejects_cells_outside_the_glass(self) -> None:
        for bad in ((3, 0, 0), (0, -1, 0), (0, 0, 2), (0, 0), (True, 0, 0)):
            with self.assertRaises(ValueError):
                ref.etch_powder_field_state([bad], columns=3, rows=1, shake_steps=1)
        with self.assertRaises(ValueError):
            ref.etch_powder_field_state([], columns=0, rows=1, shake_steps=1)
        with self.assertRaises(ValueError):
            ref.etch_powder_field_state([], columns=1, rows=1, shake_steps=-1)


if __name__ == "__main__":
    unittest.main()

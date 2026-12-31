"""Unit tests for ssislib.frame_queue_reference (github.io #1119, SSIS layer)."""

import unittest

from ssislib.frame_queue_reference import (
    bound_sandwich_state,
    frame_arithmetic_state,
    queue_overflow_state,
)

NTSC_FPS = 60.0988  # caller-supplied timing definition, not a module constant


class FrameArithmeticTests(unittest.TestCase):
    def test_achieved_run_seconds_and_saving(self) -> None:
        s = frame_arithmetic_state(
            3416, frames_per_second=NTSC_FPS, reference_frames=17826
        )
        self.assertAlmostEqual(s["seconds"], 56.839, places=2)
        self.assertEqual(s["saved_frames"], 17826 - 3416)
        self.assertAlmostEqual(
            s["saved_seconds"], (17826 - 3416) / NTSC_FPS, places=9
        )
        self.assertAlmostEqual(s["frame_ratio"], 3416 / 17826, places=12)

    def test_without_reference_and_zero_frames(self) -> None:
        s = frame_arithmetic_state(0, frames_per_second=60.0)
        self.assertEqual(s["seconds"], 0.0)
        self.assertIsNone(s["saved_frames"])


class QueueOverflowTests(unittest.TestCase):
    def test_overflow_spill_range(self) -> None:
        # Reported shape of the #1119 overflow: 86 bytes into a 63-byte list.
        s = queue_overflow_state(63, queued_bytes=86)
        self.assertFalse(s["fits"])
        self.assertEqual(s["overflow_bytes"], 23)
        self.assertEqual((s["spill_start"], s["spill_end"]), (63, 86))
        self.assertEqual(s["headroom_bytes"], -23)

    def test_exact_fit_and_first_crossing_item(self) -> None:
        self.assertTrue(queue_overflow_state(63, queued_bytes=63)["fits"])
        s = queue_overflow_state(10, item_sizes_bytes=[4, 4, 4, 4])
        self.assertEqual(s["queued_bytes"], 16)
        self.assertEqual(s["first_crossing_item"], 2)  # 4+4+4 = 12 > 10
        fits = queue_overflow_state(16, item_sizes_bytes=[4, 4, 4, 4])
        self.assertTrue(fits["fits"])
        self.assertIsNone(fits["first_crossing_item"])
        self.assertIsNone(fits["spill_start"])


class BoundSandwichTests(unittest.TestCase):
    def test_gap_and_proved_optimum(self) -> None:
        s = bound_sandwich_state(3389, 3416)
        self.assertEqual(s["gap"], 27.0)
        self.assertFalse(s["optimality_proved"])
        closed = bound_sandwich_state(3416, 3416)
        self.assertTrue(closed["optimality_proved"])
        self.assertEqual(closed["gap_ratio"], 0.0)


class InvalidInputTests(unittest.TestCase):
    def test_invalid(self) -> None:
        for call in (
            lambda: frame_arithmetic_state(-1, frames_per_second=60.0),
            lambda: frame_arithmetic_state(10, frames_per_second=0.0),
            lambda: frame_arithmetic_state(10.5, frames_per_second=60.0),
            lambda: queue_overflow_state(0, queued_bytes=1),
            lambda: queue_overflow_state(10, item_sizes_bytes=[1], queued_bytes=1),
            lambda: queue_overflow_state(10, item_sizes_bytes=[-1]),
            lambda: bound_sandwich_state(3417, 3416),
        ):
            with self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()

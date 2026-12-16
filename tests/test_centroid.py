import math
import unittest

from ssislib.centroid import centroid


class CentroidTests(unittest.TestCase):
    def test_geometry_and_mass(self):
        self.assertEqual(centroid([(1, 0, 3), (3, -2, 5)]), [2, -1, 4])
        for weights in ([1, 3, 0], [2, 6, 0]):
            self.assertEqual(centroid(iter([(0, 2), (4, -2), (90, 90)]), iter(weights)), [3, -1])

    def test_invalid(self):
        for points, weights in [
            ([], None), ([()], None), ([(1,), (2, 3)], None), ([(math.inf,)], None),
            ([(1,)], []), ([(1,)], [1, 2]), ([(1,)], [0]), ([(1,)], [-1]),
            ([(1,)], [True]), ([(1,)], [math.nan]),
        ]:
            with self.subTest(points=points, weights=weights), self.assertRaises(ValueError):
                centroid(points, weights)

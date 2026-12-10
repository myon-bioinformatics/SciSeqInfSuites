"""Independent four-gamete site incompatibility regressions."""
import itertools
import random
import unittest

from ssislib.phylogeny import four_gamete_test


class FourGameteTests(unittest.TestCase):
    def test_incompatibility_and_site_filtering(self):
        result = four_gamete_test({"A": "AAANA", "B": "AGCAA", "C": "GAG-A", "D": "GGAAA"})
        self.assertEqual((result["aligned_sites"], result["complete_sites"], result["missing_sites"],
                          result["multiallelic_sites"], result["biallelic_sites"], result["tested_pairs"]),
                         (5, 4, 1, 1, 2, 1))
        self.assertEqual(result["incompatible_pairs"], [{"positions": [1, 2], "alleles": [["A", "G"], ["A", "G"]]}])
        self.assertEqual(four_gamete_test({"A": "AA", "B": "AA", "C": "GG", "D": "GG"})["incompatible_pairs"], [])

    def test_generated_independent_gamete_set_oracle(self):
        rng = random.Random(41)
        for _ in range(30):
            records = {str(i): "".join(rng.choice("AGTN-") for _ in range(12)) for i in range(8)}
            expected = []
            for a, b in itertools.combinations(range(12), 2):
                gametes = {(seq[a], seq[b]) for seq in records.values()}
                left, right = {x for x, y in gametes}, {y for x, y in gametes}
                if len(left) == len(right) == 2 and left | right <= set("ACGT") and len(gametes) == 4:
                    expected.append([a + 1, b + 1])
            if any(set(column) <= set("ACGT") for column in zip(*records.values())):
                self.assertEqual([p["positions"] for p in four_gamete_test(records)["incompatible_pairs"]], expected)
            else:
                with self.assertRaises(ValueError):
                    four_gamete_test(records)

    def test_invalid_inputs_and_budget(self):
        for records in ({"A": "AA", "B": "GG"}, dict.fromkeys("ABCD", "NN"),
                        {"A": "AA", "B": "GG", "C": "AG", "D": "GZ"},
                        {"A": "A" * 709, "B": "G" * 709, "C": "A" * 709, "D": "G" * 709}):
            with self.subTest(length=len(next(iter(records.values())))), self.assertRaises(ValueError):
                four_gamete_test(records)


if __name__ == "__main__":
    unittest.main()

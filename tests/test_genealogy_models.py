"""Independent substitution and population-statistic reference values."""
import math
import unittest

from ssislib.phylogeny import distance_matrix, neighbor_joining, population_diversity, upgma

RECORDS = {"A": "TAAAAAAA", "B": "ATAAAAAA", "C": "AATAGGAA", "D": "AAATGGAA"}


class GenealogyModelTests(unittest.TestCase):
    def test_jc69_k80_preserve_observation_and_units(self):
        cases = (("jukes-cantor-69", -.75 * math.log(2/3), -.75 * math.log(1/3)),
                 ("kimura-2-parameter", -.5 * math.log(.75) - .25 * math.log(.5),
                  -.5 * math.log(.25) - .25 * math.log(.5)))
        observed = distance_matrix(RECORDS, aligned=True)
        for model, within, between in cases:
            with self.subTest(model=model):
                matrix = distance_matrix(RECORDS, aligned=True, model=model)
                self.assertEqual(matrix["observed_p_distances"], observed["distances"])
                self.assertEqual(matrix["evidence"], "model-estimate")
                self.assertEqual(matrix["metric"], model)
                for i in range(4):
                    for j in range(4):
                        expected = 0 if i == j else within if i//2 == j//2 else between
                        self.assertAlmostEqual(matrix["distances"][i][j], expected)
                for method in (upgma, neighbor_joining):
                    tree = method(matrix)
                    self.assertTrue(tree["method"].endswith(":" + model))
                    self.assertEqual(tree["branch_length_unit"], "substitutions/site")
                    terminal = [e["length"] for e in tree["edges"] if e["source"] in ("n0", "n1", "n2", "n3")]
                    self.assertEqual(len(terminal), 4)
                    for length in terminal:
                        self.assertAlmostEqual(length, within/2)

    def test_corrected_distances_above_one_and_rna(self):
        for model, other, expected in (
            ("jukes-cantor-69", "CCCCCAAA", -.75*math.log(1/6)),
            ("kimura-2-parameter", "GGGCAAAA", -.5*math.log(1/8)-.25*math.log(3/4)),
        ):
            matrix = distance_matrix({"A": "AAAAAAAA", "B": other}, aligned=True, model=model)
            self.assertGreater(expected, 1)
            self.assertAlmostEqual(matrix["distances"][0][1], expected)
            for method in (upgma, neighbor_joining):
                self.assertAlmostEqual(method(matrix)["edges"][0]["length"], expected/2)
        dna = {"A": "CCCCAAAA", "B": "TCCCAAAA"}
        rna = {k: v.replace("T", "U") for k, v in dna.items()}
        self.assertEqual(distance_matrix(dna, aligned=True, model="kimura-2-parameter")["distances"],
                         distance_matrix(rna, aligned=True, alphabet="rna", model="kimura-2-parameter")["distances"])

    def test_saturation_and_invalid_models_are_rejected(self):
        for model, other in (("jukes-cantor-69", "GGGA"), ("jukes-cantor-69", "GGGG"),
                             ("kimura-2-parameter", "GGAA"), ("kimura-2-parameter", "CCAA")):
            with self.subTest(model=model, other=other), self.assertRaises(ValueError):
                distance_matrix({"A": "AAAA", "B": other}, aligned=True, model=model)
        for kwargs in ({"model": "unknown"}, {"model": "jukes-cantor-69", "alphabet": "protein"},
                       {"model": "kimura-2-parameter", "gap_policy": "mismatch"},
                       {"model": "jukes-cantor-69", "ambiguity_policy": "strict"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                distance_matrix(RECORDS, aligned=True, **kwargs)
        with self.assertRaises(ValueError):
            distance_matrix({"A": "A-", "B": "-C"}, aligned=True, model="jukes-cantor-69")
        with self.assertRaises(ValueError):
            upgma({"labels": ["A", "B"], "distances": [[0, 1.1], [1.1, 0]]})

    def test_population_independent_landmarks(self):
        result = population_diversity(RECORDS)
        self.assertEqual(result["compared_sites"], 8)
        self.assertEqual(result["segregating_sites"], 6)
        self.assertAlmostEqual(result["mean_pairwise_differences"], 10/3)
        self.assertAlmostEqual(result["nucleotide_diversity"], 5/12)
        self.assertAlmostEqual(result["watterson_theta_per_site"], 9/22)
        self.assertAlmostEqual(result["tajimas_d"], (2/33)/math.sqrt(234/2057))
        self.assertEqual(result["haplotype_diversity"], 1)
        self.assertEqual(len(result["haplotypes"]), 4)

    def test_population_shared_missing_mask_and_duplicate_haplotypes(self):
        result = population_diversity({"A": "AN-G", "B": "GTCA", "C": "GT-G", "D": "ATCA"})
        self.assertEqual((result["compared_sites"], result["excluded_sites"], result["segregating_sites"]), (2, 2, 2))
        self.assertAlmostEqual(result["nucleotide_diversity"], 2/3)
        self.assertEqual(result["haplotype_diversity"], 1)
        fixed = population_diversity({"A": "AA", "B": "AA", "C": "AA", "D": "AA"})
        self.assertEqual(fixed["haplotypes"], [{"sequence": "AA", "samples": list("ABCD"), "count": 4}])
        self.assertEqual(fixed["nucleotide_diversity"], 0)
        self.assertEqual(fixed["haplotype_diversity"], 0)
        self.assertIsNone(fixed["tajimas_d"])
        self.assertIsNone(population_diversity({"A": "AA", "B": "AT"})["tajimas_d"])
        for rows in ({"A": "AN", "B": "NA"}, {"A": "AA", "B": "A"}, {"A": "AA", "B": "AZ"}):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                population_diversity(rows)


if __name__ == "__main__":
    unittest.main()

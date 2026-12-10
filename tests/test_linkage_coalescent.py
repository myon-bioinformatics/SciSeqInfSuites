"""Independent LD and Kingman coalescent reference tests."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import math
import random
import statistics
import unittest

from ssislib.coalescent import kingman_expectations, simulate_kingman
from ssislib.phylogeny import four_gamete_test, linkage_disequilibrium


class LinkageTests(unittest.TestCase):
    def test_independent_coupling_repulsion_and_partial_association(self):
        fixtures = [
            (["AA", "AG", "GA", "GG"], [1, 1, 1, 1], 0, 0, 0),
            (["AA"]*2 + ["GG"]*2, [2, 0, 0, 2], .25, 1, 1),
            (["AG"]*2 + ["GA"]*2, [0, 2, 2, 0], -.25, -1, 1),
            (["AA"]*3 + ["AG"] + ["GA"]*2 + ["GG"]*2, [3, 1, 2, 2], 1/16, 1/3, 1/15),
            (["AA"] + ["AG"]*3 + ["GA"]*2 + ["GG"]*2, [1, 3, 2, 2], -1/16, -1/3, 1/15),
        ]
        for rows, counts, d, prime, r2 in fixtures:
            records = {str(i): seq for i, seq in enumerate(rows)}
            with self.subTest(rows=rows):
                result = linkage_disequilibrium(records)
                row, = result["pairs"]
                self.assertEqual(row["gamete_counts"], counts)
                self.assertEqual(row["positions"], [1, 2])
                self.assertEqual(row["D"], d)
                self.assertAlmostEqual(row["D_prime"], prime)
                self.assertAlmostEqual(row["r_squared"], r2)
                self.assertEqual(bool(four_gamete_test(records)["incompatible_pairs"]), all(counts))

    def test_generated_fraction_oracle_and_shared_missing_policy(self):
        rng = random.Random(71)
        tested = 0
        for _ in range(30):
            records = {str(i): "".join(rng.choice("AAAAGGGGTN") for _ in range(10)) for i in range(8)}
            complete = [i for i in range(10) if {s[i] for s in records.values()} <= set("ACGT")]
            if not complete:
                with self.assertRaises(ValueError):
                    linkage_disequilibrium(records)
                continue
            sites = [i for i in complete if len({s[i] for s in records.values()}) == 2]
            result = linkage_disequilibrium(records)
            four = four_gamete_test(records)
            expected = []
            self.assertEqual(result["tested_pairs"], len(sites)*(len(sites)-1)//2)
            for i, j in combinations(sites, 2):
                a, b = sorted({s[i] for s in records.values()}), sorted({s[j] for s in records.values()})
                counts = Counter((s[i], s[j]) for s in records.values())
                p = Fraction(sum(counts[a[0], y] for y in b), 8)
                q = Fraction(sum(counts[x, b[0]] for x in a), 8)
                d = Fraction(counts[a[0], b[0]], 8) - p*q
                limit = min(p*(1-q), (1-p)*q) if d >= 0 else min(p*q, (1-p)*(1-q))
                expected.append(([i+1, j+1], [counts[x, y] for x in a for y in b], d,
                                 d/limit, d*d/(p*(1-p)*q*(1-q))))
            self.assertEqual(len(result["pairs"]), len(expected))
            for actual, (positions, counts, d, prime, r2) in zip(result["pairs"], expected, strict=True):
                self.assertEqual(actual["positions"], positions)
                self.assertEqual(actual["gamete_counts"], counts)
                self.assertAlmostEqual(actual["D"], float(d))
                self.assertAlmostEqual(actual["D_prime"], float(prime))
                self.assertAlmostEqual(actual["r_squared"], float(r2))
                tested += 1
            self.assertEqual([p["positions"] for p in four["incompatible_pairs"]],
                             [p[0] for p in expected if all(p[1])])
        self.assertGreater(tested, 0)

    def test_missing_multiallelic_and_empty_pairs(self):
        records = {"A": "AAANA", "B": "AGCAA", "C": "GAG-A", "D": "GGAAA"}
        result = linkage_disequilibrium(records)
        self.assertEqual((result["missing_sites"], result["multiallelic_sites"], result["tested_pairs"]), (1, 1, 1))
        self.assertEqual(result["pairs"][0]["gamete_counts"], [1, 1, 1, 1])
        self.assertEqual(linkage_disequilibrium({"A": "AA", "B": "AG"})["pairs"], [])
        self.assertEqual(linkage_disequilibrium({"A": "AA", "B": "GG"})["pairs"][0]["r_squared"], 1)
        for bad in ({"A": "AA"}, {"A": "NN", "B": "NN"}, {"A": "AZ", "B": "AG"},
                    {"A": "A"*709, "B": "G"*709}):
            with self.subTest(records=bad), self.assertRaises(ValueError):
                linkage_disequilibrium(bad)


class KingmanTests(unittest.TestCase):
    def test_analytic_moments_and_ploidy(self):
        result = kingman_expectations(4, 100)
        self.assertEqual([r["lineages"] for r in result["waiting_times"]], [4, 3, 2])
        for row, wait in zip(result["waiting_times"], (100/3, 200/3, 200), strict=True):
            self.assertAlmostEqual(row["mean_generations"], wait)
        self.assertAlmostEqual(result["expected_tmrca_generations"], 300)
        self.assertAlmostEqual(result["expected_total_branch_generations"], 2200/3)
        self.assertAlmostEqual(result["variance_tmrca_generations2"], 410000/9)
        self.assertAlmostEqual(result["variance_total_branch_generations2"], 1960000/9)
        haploid = kingman_expectations(4, 100, ploidy=1)
        self.assertAlmostEqual(haploid["expected_tmrca_generations"], 150)
        self.assertAlmostEqual(haploid["expected_total_branch_generations"], 1100/3)
        self.assertAlmostEqual(kingman_expectations(2, 100)["expected_tmrca_generations"], 200)

    def test_seeded_genealogy_and_lineage_conservation(self):
        result = simulate_kingman(list("ABCD"), effective_size=100, seed=7)
        self.assertEqual(result, simulate_kingman(list("DCBA"), effective_size=100, seed=7))
        haploid = simulate_kingman(list("ABCD"), effective_size=100, seed=7, ploidy=1)
        self.assertAlmostEqual(result["tmrca_generations"], 2*haploid["tmrca_generations"])
        self.assertAlmostEqual(result["total_branch_generations"], 2*haploid["total_branch_generations"])
        active = {f"n{i}" for i in range(4)}
        ages = dict.fromkeys(active, 0.0)
        for event in result["events"]:
            self.assertEqual(event["lineages"], len(active))
            self.assertEqual(len(set(event["children"])), 2)
            self.assertTrue(set(event["children"]) <= active)
            self.assertNotIn(event["ancestor"], ages)
            active.difference_update(event["children"])
            active.add(event["ancestor"])
            ages[event["ancestor"]] = event["age_generations"]
        tree = result["tree"]
        self.assertEqual(active, {tree["representation_root"]})
        self.assertEqual((len(tree["nodes"]), len(tree["edges"])), (7, 6))
        self.assertEqual(tree["evidence"], "simulated")
        self.assertEqual(tree["branch_length_unit"], "generations")
        for edge in tree["edges"]:
            self.assertEqual(edge["predicate"], "simulated_parent")
            self.assertAlmostEqual(edge["length"], ages[edge["target"]] - ages[edge["source"]])
        self.assertAlmostEqual(result["total_branch_generations"],
                               sum(e["lineages"]*e["waiting_generations"] for e in result["events"]))

    def test_fixed_ensemble_agrees_with_analytic_expectation(self):
        expected = kingman_expectations(4, 100)
        runs = [simulate_kingman(list("ABCD"), effective_size=100, seed=i) for i in range(512)]
        for key, mean, variance in (
            ("tmrca_generations", "expected_tmrca_generations", "variance_tmrca_generations2"),
            ("total_branch_generations", "expected_total_branch_generations", "variance_total_branch_generations2"),
        ):
            self.assertLess(abs(statistics.mean(r[key] for r in runs)-expected[mean]),
                            5*math.sqrt(expected[variance]/len(runs)))
        counts = Counter(tuple(r["events"][0]["children"]) for r in runs)
        self.assertEqual(len(counts), 6)
        self.assertTrue(all(abs(n-512/6) < 5*math.sqrt(512*(1/6)*(5/6)) for n in counts.values()))

    def test_invalid_inputs(self):
        for n, size, ploidy in ((True, 100, 2), (1, 100, 2), (257, 100, 2), (4, 0, 2),
                               (4, True, 2), (4, 1.5, 2), (4, 10**12+1, 2), (4, 100, True), (4, 100, 3)):
            with self.subTest(n=n, size=size, ploidy=ploidy), self.assertRaises(ValueError):
                kingman_expectations(n, size, ploidy=ploidy)
        for labels, seed in ((["A"], 0), (["A", "A"], 0), ("AB", 0), (["A", "B"], True)):
            with self.subTest(labels=labels, seed=seed), self.assertRaises(ValueError):
                simulate_kingman(labels, effective_size=100, seed=seed)


if __name__ == "__main__":
    unittest.main()

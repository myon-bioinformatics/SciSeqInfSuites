"""Independent distance/branch landmarks and actual staged ONTO verification."""
import importlib
import itertools
import math
import json
import os
import random
from collections import Counter
from pathlib import Path
import sys
import unittest

from ssislib.alignment import align_records
from ssislib.ancestral import ancestral_parsimony
from ssislib.coalescent import kingman_expectations, simulate_kingman
from ssislib.gene_reconciliation import reconcile_gene_tree
from ssislib.recombination import local_genealogies, simulate_linked_loci
from ssislib.mutation import simulate_jc69_mutations
from ssislib.phylogeny import distance_matrix, neighbor_joining, site_bootstrap, to_newick, upgma

RECORDS = {"A": "TAAAAAAA", "B": "ATAAAAAA", "C": "AATAGGAA", "D": "AAATGGAA"}
EXPECTED = [
    [0, .25, .5, .5],
    [.25, 0, .5, .5],
    [.5, .5, 0, .25],
    [.5, .5, .25, 0],
]


class PhylogenyTests(unittest.TestCase):
    def test_independent_aligned_and_raw_landmarks(self):
        for aligned in (True, False):
            with self.subTest(aligned=aligned):
                result = distance_matrix(RECORDS, aligned=aligned)
                self.assertEqual(result["labels"], list(RECORDS))
                self.assertEqual(result["aligned_records"], RECORDS)
                self.assertEqual(result["distances"], EXPECTED)
                self.assertEqual(result["compared_positions"], [[8] * 4 for _ in range(4)])
                self.assertEqual(result["alignment"], "provided" if aligned else "estimated")
                self.assertEqual(result["evidence"], "aligned-comparison")
                for i, a in enumerate(RECORDS.values()):
                    for j, b in enumerate(RECORDS.values()):
                        self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)) / 8,
                                         result["distances"][i][j])

    def test_upgma_and_nj_landmarks_and_ties(self):
        for order in itertools.permutations(RECORDS.items()):
            matrix = distance_matrix(order, aligned=True)
            for reconstruct, rooted, newick in (
                (upgma, True, "((A:0.125,B:0.125):0.125,(C:0.125,D:0.125):0.125);"),
                (neighbor_joining, False, "(C:0.125,D:0.125,(A:0.125,B:0.125):0.25);"),
            ):
                tree = reconstruct(matrix)
                self.assertIs(tree["rooted"], rooted)
                self.assertEqual(tree["evidence"], "inferred")
                self.assertEqual(tree["negative_branch_lengths"], 0)
                self.assertEqual(to_newick(tree), newick)
                self.assertEqual(len(tree["edges"]), 6 if rooted else 5)
                self.assertEqual(len(tree["nodes"]), len(tree["edges"]) + 1)
                self.assertEqual({edge["predicate"] for edge in tree["edges"]},
                                 {"inferred_parent" if rooted else "inferred_branch"})
                json.dumps(tree, allow_nan=False)

    def test_unequal_cluster_sizes_use_weighted_average(self):
        matrix = {"labels": list("ABCD"), "distances": [
            [0, .1, .3, .8], [.1, 0, .3, .8], [.3, .3, 0, .5], [.8, .8, .5, 0]]}
        tree = upgma(matrix)
        lengths = {(edge["source"], edge["target"]): edge["length"] for edge in tree["edges"]}
        # (A,B) height=.05; ((A,B),C) height=.15; final height=(.8+.8+.5)/6=.35.
        self.assertAlmostEqual(lengths["n0", "n4"], .05)
        self.assertAlmostEqual(lengths["n4", "n5"], .1)
        self.assertAlmostEqual(lengths["n5", "n6"], .2)
        self.assertAlmostEqual(lengths["n3", "n6"], .35)

    def test_nj_preserves_negative_limbs_and_two_taxa(self):
        tree = neighbor_joining({"labels": list("ABC"),
                                "distances": [[0, .1, .1], [.1, 0, .5], [.1, .5, 0]]})
        self.assertFalse(tree["rooted"])
        self.assertEqual(tree["negative_branch_lengths"], 1)
        self.assertAlmostEqual(tree["edges"][0]["length"], -.15)
        self.assertAlmostEqual(tree["edges"][1]["length"], .25)
        self.assertAlmostEqual(tree["edges"][2]["length"], .25)
        matrix = distance_matrix({"A": "AA", "B": "AT"}, aligned=True)
        for method in (upgma, neighbor_joining):
            self.assertEqual(to_newick(method(matrix)), "(A:0.25,B:0.25);")

    def test_gap_ambiguity_and_real_alignment(self):
        rows = {"A": "AC-G", "B": "ATCG"}
        excluded = distance_matrix(rows, aligned=True)
        self.assertAlmostEqual(excluded["distances"][0][1], 1 / 3)
        self.assertEqual(excluded["compared_positions"][0][1], 3)
        self.assertEqual(distance_matrix(rows, aligned=True, gap_policy="mismatch")["distances"][0][1], .5)
        for policy, expected in (("exclude", 0), ("strict", .5), ("compatible", .5)):
            self.assertEqual(distance_matrix({"A": "AN", "B": "AT"}, aligned=True,
                                             ambiguity_policy=policy)["distances"][0][1], expected)
        raw = {"A": "ACGT", "B": "ACGGT"}
        result = distance_matrix(raw, aligned=False)
        self.assertEqual(result["aligned_records"], align_records(raw.items()))
        self.assertIn("-", result["aligned_records"]["A"])
        self.assertEqual(result["distances"][0][1], 0)

    def test_invalid_inputs(self):
        for rows in ([], [("A", "AT")], [("A", "AT"), ("A", "AT")],
                     [("A", "A-"), ("B", "-C")], [("A", "AT"), ("B", "N")],
                     [("A", "AT"), ("B", "AZ")], [("", "AA"), ("B", "AA")],
                     [("A", "AA"), ("B", "NN")], [("A", "AA"), ("B", 1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                distance_matrix(rows, aligned=True)
        with self.assertRaises(ValueError):
            distance_matrix(RECORDS, aligned=1)
        with self.assertRaises(ValueError):
            distance_matrix({"A": "AC", "B": "AC"}, aligned=False, alphabet="protein")
        for rows in ([[0, .1], [.2, 0]], [[1, .1], [.1, 0]], [[0]],
                     [[0, float("nan")], [float("nan"), 0]],
                     [[0, float("inf")], [float("inf"), 0]],
                     [[0, -.1], [-.1, 0]], [[0, True], [True, 0]]):
            for method in (upgma, neighbor_joining):
                with self.subTest(rows=rows, method=method), self.assertRaises(ValueError):
                    method({"labels": ["A", "B"], "distances": rows})

    def test_newick_quoting_and_zero_distance(self):
        matrix = distance_matrix({"A_B": "AA", "O'Neil (x)": "AA"}, aligned=True)
        for method in (upgma, neighbor_joining):
            self.assertEqual(to_newick(method(matrix)), "('A_B':0.0,'O''Neil (x)':0.0);")


class ONTOPhylogenyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get("SSIS_STRUCTURE_PROVIDER_ROOT")
        if not root:
            raise unittest.SkipTest("sibling providers not staged")
        checkout = (Path(root) / "ONTO").resolve(strict=True)
        from ssislib import load_vendored
        cli = load_vendored("ssis_phylogeny_cli_args", "vendor/cli_args.py")
        result = cli.run_command(cli.Command(["git", "-C", str(checkout), "rev-parse", "HEAD"]),
                                 check=True, timeout=10, max_output_bytes=4096)
        print(f"ONTO {result.stdout.strip()}")
        sys.path.insert(0, str(checkout))
        try:
            typed = importlib.import_module("onto")
            algorithms = importlib.import_module("ontolib.graph_algorithms")
        finally:
            sys.path.pop(0)
        for module in (typed, algorithms):
            if not Path(module.__file__).resolve().is_relative_to(checkout):
                raise ValueError("ONTO must be imported from the explicitly staged checkout")
        cls.onto = algorithms
        cls.Graph = typed.Graph
        ironmate = (Path(root) / "Ironmate").resolve(strict=True)
        sys.path.insert(0, str(ironmate))
        try:
            phylo_xml = importlib.import_module("ironlib.phylo_xml")
            xml_structure = importlib.import_module("ironlib.xml_structure")
        finally:
            sys.path.pop(0)
        for module in (phylo_xml, xml_structure):
            if not Path(module.__file__).resolve().is_relative_to(ironmate):
                raise ValueError("Ironmate must be imported from the explicitly staged checkout")
        cls.iron = phylo_xml
        event_provider = cli.load_vendored("ssis_test_ffss_jump_events",
            Path(root) / "FluidFullSpeedSimulation/fluidlib/stochastic_events.py")
        cls.jump_events = staticmethod(event_provider.jump_events)

    def _roundtrip(self, tree):
        raw = self.iron.write_phylogeny(tree)
        restored = self.iron.read_phylogeny(raw)
        self.assertEqual(restored, dict(
            tree, nodes=sorted(tree["nodes"], key=lambda n: n["id"]),
            edges=sorted(tree["edges"], key=lambda e: (e["source"], e["target"]))))
        self.assertEqual(self.iron.write_phylogeny(restored), raw)
        return restored

    def _bootstrap(self, records, **kwargs):
        return site_bootstrap(records, graph_factory=self.Graph,
                              tree_partitions=self.onto.tree_partitions, **kwargs)

    def test_bootstrap_rooted_unrooted_complete_case(self):
        records = {"A": "AAA-N", "B": "AAAAN", "C": "GGGGN", "D": "GGGGN"}
        for method, partitions in (("upgma", [["A", "B"], ["C", "D"]]),
                                   ("neighbor-joining", [["A", "B"]])):
            result = self._bootstrap(records, method=method, replicates=20, seed=17)
            self.assertEqual((result["resampled_sites"], result["excluded_sites"]), (3, 2))
            self.assertEqual(result["reference_tree"]["rooted"], method == "upgma")
            self.assertEqual(result["support"], [{"partition": p, "replicates_present": 20, "fraction": 1.0} for p in partitions])
            self._roundtrip(result["reference_tree"])

    def test_bootstrap_independent_three_split_oracle(self):
        records = {"A": "AAA", "B": "AGG", "C": "GAG", "D": "GGA"}
        rng = random.Random(5)
        counts = Counter()
        for _ in range(60):
            sampled = Counter(rng.randrange(3) for _ in range(3))
            counts[min(range(3), key=lambda i: (-sampled[i], i))] += 1
        result = self._bootstrap(records, method="neighbor-joining", replicates=60, seed=5)
        self.assertEqual(counts, Counter({0: 28, 1: 21, 2: 11}))
        self.assertEqual(result["support"], [{"partition": ["A", "B"], "replicates_present": counts[0], "fraction": counts[0] / 60}])
        self.assertEqual(result, self._bootstrap(dict(reversed(list(records.items()))), method="neighbor-joining", replicates=60, seed=5))

    def test_bootstrap_invalid_and_budget(self):
        for opts in ({"replicates": 0}, {"replicates": True}, {"seed": "5"}, {"method": "unknown"}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self._bootstrap(dict.fromkeys("ABCD", "AA"), **opts)
        with self.assertRaises(ValueError):
            self._bootstrap(dict.fromkeys("ABCD", "NN"))
        with self.assertRaises(ValueError):
            self._bootstrap(dict.fromkeys(map(str, range(32)), "AA"), replicates=1000)

    def _simulate_kingman(self, labels, **kwargs):
        return simulate_kingman(labels, jump_events=self.jump_events, **kwargs)

    def test_seeded_genealogy_and_lineage_conservation(self):
        result = self._simulate_kingman(list("ABCD"), effective_size=100, seed=7)
        self.assertEqual(result, self._simulate_kingman(list("DCBA"), effective_size=100, seed=7))
        # Fixed independent previous-stream landmarks: transfer must not change them.
        self.assertEqual([event["children"] for event in result["events"]],
                         [["n1", "n3"], ["n0", "n4"], ["n2", "n5"]])
        self.assertAlmostEqual(result["tmrca_generations"], 174.25335818971325)
        self.assertAlmostEqual(result["total_branch_generations"], 444.7607471998086)
        haploid = self._simulate_kingman(list("ABCD"), effective_size=100, seed=7, ploidy=1)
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
        runs = [self._simulate_kingman(list("ABCD"), effective_size=100, seed=i) for i in range(512)]
        from ssislib import load_vendored
        sak = load_vendored("ssis_saka_metrics", "vendor/saka_metrics.py")
        conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
        facts, bounds = {}, {}
        for key, mean, variance in (
            ("tmrca_generations", "expected_tmrca_generations", "variance_tmrca_generations2"),
            ("total_branch_generations", "expected_total_branch_generations", "variance_total_branch_generations2"),
        ):
            summary = sak.describe([r[key] for r in runs])
            self.assertEqual(summary["count"], len(runs))
            facts[key] = abs(summary["mean"] - expected[mean])
            bounds[key] = {"col": key, "op": "<", "value": 5*math.sqrt(expected[variance]/len(runs))}
        verdicts = conditions.compare_conditions(facts, bounds)
        self.assertTrue(all(v is True for v in verdicts.values()), (facts, bounds, verdicts))
        counts = Counter(tuple(r["events"][0]["children"]) for r in runs)
        self.assertEqual(len(counts), 6)
        self.assertTrue(all(abs(n-512/6) < 5*math.sqrt(512*(1/6)*(5/6)) for n in counts.values()))

    def _interval_fixture(self):
        nodes = [{"id": n, "label": n if n in "ABC" else None, "age_generations": age}
                 for n, age in (("A", 0), ("B", 0), ("C", 0), ("x", 2), ("y", 3), ("rL", 5), ("rR", 6))]
        edges = [{"source": s, "target": t, "left": l, "right": r}
                 for s, t, l, r in (("A", "x", 0, 4), ("B", "x", 0, 4), ("x", "rL", 0, 4), ("C", "rL", 0, 4),
                                     ("A", "y", 4, 10), ("C", "y", 4, 10), ("y", "rR", 4, 10), ("B", "rR", 4, 10))]
        return {"schema": "interval-ancestry/1", "evidence": "provided", "genome_length": 10,
                "nodes": nodes, "edges": edges}

    def _mutations(self, arg=None, root_sequence="A"*10, **kwargs):
        opts = {"graph_factory": self.Graph, "rooted_tree": self.onto.rooted_tree,
                "jump_events": self.jump_events, "mutation_rate": .02}
        opts.update(kwargs)
        return simulate_jc69_mutations(self._interval_fixture() if arg is None else arg,
                                        root_sequence, **opts)

    def test_mutation_zero_and_invalid_input(self):
        result = self._mutations(mutation_rate=0,
                                 jump_events=lambda *a, **k: self.fail("zero must not sample"))
        self.assertEqual(result["mutation_count"], 0)
        self.assertEqual(result["sample_sequences"], dict.fromkeys("ABC", "A"*10))
        self.assertEqual(result["branch_site_generations"], 138)
        for rate in (-1, True, math.nan, math.inf, 1.1):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                self._mutations(mutation_rate=rate)
        for seq in ("A"*9, "A"*9+"N", "a"*10, "", None):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                self._mutations(root_sequence=seq)
        for limit in (-1, True, 2049):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self._mutations(max_mutations=limit)
        with self.assertRaises(ValueError):
            self._mutations(seed=True)
        with self.assertRaises(ValueError):
            self._mutations(mutation_rate=1, max_mutations=0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self._mutations(jump_events=lambda *a, **k: iter(()))

    def test_mutation_scripted_recurrence_and_inheritance(self):
        choices = iter((1, 0, 1, 2, 1, 0, 5, 1))

        class Picks:
            def randrange(self, *args):
                value = next(choices)
                if value not in range(*args):
                    raise AssertionError("scripted choice out of range")
                return value

        def scripted(state, rates, transition, *, seed, max_events):
            for time in (1, 2, 37, 121, 139):
                state, payload = transition(state, "substitution", Picks(), time)
                yield {"payload": payload}
            self.assertEqual(rates(state), {})

        arg = self._interval_fixture()
        before = json.dumps(arg, sort_keys=True)
        result = self._mutations(arg, mutation_rate=.1, jump_events=scripted)
        self.assertEqual(json.dumps(arg, sort_keys=True), before)
        self.assertEqual(result["evidence"], "simulated")
        self.assertEqual(result["ancestry_evidence"], "provided")
        self.assertEqual(result["mutation_count"], 4)
        self.assertEqual(result["sample_sequences"],
                         {"A": "ATAAAGAAAA", "B": "ACAAAAAAAA", "C": "AAAAAGAAAA"})
        self.assertEqual([(m["source"], m["position"], m["ancestral_base"], m["derived_base"])
                          for m in result["mutations"]],
                         [("x", 1, "A", "C"), ("A", 1, "C", "A"),
                          ("A", 1, "A", "T"), ("y", 5, "A", "G")])

    def test_jc69_mutation_marginals(self):
        from ssislib import load_vendored
        sak = load_vendored("ssis_saka_metrics", "vendor/saka_metrics.py")
        conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
        mu, n = .02, 512
        runs = [self._mutations(mutation_rate=mu, seed=i) for i in range(n)]
        self.assertEqual(runs[17], self._mutations(mutation_rate=mu, seed=17))
        expected = mu*138
        measured = sak.describe([r["mutation_count"] for r in runs])
        self.assertEqual(measured["count"], n)
        facts = {"count": abs(measured["mean"]-expected)}
        bounds = {"count": {"col": "count", "op": "<=", "value": 6*math.sqrt(expected/n)}}
        mismatches = []
        for pos, age in ((0, 5), (5, 6)):
            probability = .75*(-math.expm1(-4*mu*age/3))
            observed = sum(r["sample_sequences"]["A"][pos] != "A" for r in runs)/n
            key = f"site:{pos}"
            facts[key] = abs(observed-probability)
            bounds[key] = {"col": key, "op": "<=", "value": 6*math.sqrt(probability*(1-probability)/n)}
            mismatches.append({"position": pos, "observed": observed, "expected": probability})
        verdicts = conditions.compare_conditions(facts, bounds)
        print(json.dumps({"schema": "jc69-marginal-experiment/1", "replicates": n,
                          "observed_count": measured, "expected_count": expected,
                          "mismatches": mismatches, "verdicts": verdicts}, sort_keys=True,
                         allow_nan=False))
        self.assertTrue(all(v is True for v in verdicts.values()), verdicts)

    def test_mutations_on_simulated_linked_intervals(self):
        for seed in range(16):
            run = simulate_linked_loci(list("ABC"), effective_size=10, ploidy=2,
                                      boundaries=[0, 4, 10, 12, 30],
                                      recombination_rates=[.02, .04, .01],
                                      jump_events=self.jump_events, seed=seed)
            arg = run["arg"]
            result = self._mutations(arg, "ACGT"*7+"AC", seed=seed)
            self.assertEqual(result["ancestry_evidence"], "simulated")
            self.assertEqual(result["mutation_count"], len(result["mutations"]))
            self.assertEqual(set(result["sample_sequences"]), set("ABC"))
            self.assertTrue(all(len(seq) == 30 and set(seq) <= set("ACGT")
                                for seq in result["sample_sequences"].values()))
            ages = {node["id"]: node["age_generations"] for node in arg["nodes"]}
            for event in result["mutations"]:
                self.assertTrue(any(e["source"] == event["source"] and
                                    e["target"] == event["target"] and
                                    e["left"] <= event["position"] < e["right"]
                                    for e in arg["edges"]))
                self.assertLessEqual(ages[event["source"]], event["age_generations"])
                self.assertLessEqual(event["age_generations"], ages[event["target"]])
                self.assertNotEqual(event["ancestral_base"], event["derived_base"])
            # Independent per-tip, per-site replay of reported substitutions.
            for node in arg["nodes"]:
                if node["label"] is None:
                    continue
                for pos, observed in enumerate(result["sample_sequences"][node["label"]]):
                    lineage = []
                    child = node["id"]
                    while True:
                        parent_edges = [e for e in arg["edges"] if e["source"] == child
                                        and e["left"] <= pos < e["right"]]
                        if not parent_edges:
                            break
                        edge, = parent_edges
                        lineage.append((child, edge["target"]))
                        child = edge["target"]
                    base = result["root_sequence"][pos]
                    for child, parent in reversed(lineage):
                        for event in result["mutations"]:
                            if (event["position"], event["source"], event["target"]) == (pos, child, parent):
                                self.assertEqual(base, event["ancestral_base"])
                                base = event["derived_base"]
                    self.assertEqual(base, observed)

    def test_linked_tree_storage_provider_roundtrip(self):
        from hashlib import sha256
        provider_root = Path(os.environ["SSIS_STRUCTURE_PROVIDER_ROOT"]).resolve(strict=True)
        talk_root = (provider_root / "TalkCompress").resolve(strict=True)
        ccc_root = (provider_root / "CaChereCyCle").resolve(strict=True)
        sys.path[:0] = [str(talk_root), str(ccc_root)]
        try:
            talk = importlib.import_module("talkcompress")
            delta = importlib.import_module("RulePeerCodec.snapshot_delta")
            ccc = importlib.import_module("cacherecycle")
        finally:
            del sys.path[:2]
        for module, root in ((talk, talk_root), (delta, talk_root), (ccc, ccc_root)):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(root),
                            f"unstaged provider: {module.__name__}")
        run = simulate_linked_loci(list("ABC"), effective_size=10, ploidy=2,
                                   boundaries=[0, 4, 10, 12, 30],
                                   recombination_rates=[.02, .04, .01],
                                   jump_events=self.jump_events, seed=0)
        projected = local_genealogies(run["arg"], graph_factory=self.Graph,
                                      rooted_tree=self.onto.rooted_tree)
        self.assertGreater(len(projected["intervals"]), 1)

        def wire(record):
            return json.dumps(record, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False).encode("utf-8")

        originals = [wire(row) for row in projected["intervals"]]
        hashes = [sha256(raw).hexdigest() for raw in originals]
        packets, previous = [], None
        for raw in originals:
            target = raw.decode("utf-8")
            packet = talk.make_update(previous, target)
            restored = talk.apply_update(previous, packet)
            self.assertEqual(restored.encode("utf-8"), raw)
            packets.append(packet)
            previous = restored
        self.assertEqual(talk.replay_updates(packets, hashes).encode("utf-8"), originals[-1])
        receipt = wire({"schema": "ssis-local-tree-sequence-receipt/1", "sha256": hashes,
                        "coordinate_convention": projected["coordinate_convention"]})
        measurements = {}
        for name, payloads in (("raw-snapshots", originals),
                               ("talkcompress-updates", [p.encode("utf-8") for p in packets])):
            measured = ccc.measure_binary_cache(
                {str(i): raw for i, raw in enumerate(payloads)}, receipt=receipt)
            self.assertEqual(measured["logical_bytes"], sum(map(len, payloads))+len(receipt))
            self.assertEqual(measured["total_bytes"], measured["ccz_bytes"]+len(receipt))
            measurements[name] = {key: measured[key] for key in
                                  ("logical_bytes", "unique_files", "ccz_bytes",
                                   "receipt_bytes", "total_bytes")}
        # The shared ancestry table and the expanded projection have different
        # semantics. Never claim that an expanded snapshot restores the ARG.
        print(json.dumps({"schema": "ssis-linked-tree-storage-experiment/1",
                          "interval_count": len(originals),
                          "ancestry_table_bytes": len(wire(run["arg"])),
                          "expanded_interval_payload_bytes": sum(map(len, originals)),
                          "snapshot_storage": measurements}, sort_keys=True,
                         allow_nan=False))

    def test_interval_genealogies_independent_fixture_and_xml(self):
        rows = local_genealogies(self._interval_fixture(), graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
        self.assertEqual([(r["left"], r["right"], r["tmrca_generations"]) for r in rows],
                         [(0, 4, 5), (4, 10, 6)])
        for row, root, pair in zip(rows, ("rL", "rR"), (["A", "B"], ["A", "C"]), strict=True):
            tree = self._roundtrip(row["tree"])
            self.assertEqual(tree["representation_root"], root)
            self.assertEqual(tree["evidence"], "provided")
            graph = self._graph(tree)
            self.assertEqual(self.onto.tree_partitions(graph, root=root)["partitions"], [pair])
            weights = {(e["source"], e["predicate"], e["target"]): e["length"] for e in tree["edges"]}
            paths = self.onto.dijkstra(graph, root, predicates=["local_parent"],
                                                       direction="in", weights=weights)["distance"]
            for sample in "ABC":
                self.assertAlmostEqual(paths[sample], row["tmrca_generations"])
        left, right = [self._graph(row["tree"]) for row in rows]
        difference = self.onto.tree_partition_distance(
            left, right, left_predicates=["local_parent"], right_predicates=["local_parent"],
            left_root="rL", right_root="rR")
        self.assertEqual(difference["distance"], 2)
        self.assertEqual(difference["left_only"], [list("AB")])
        self.assertEqual(difference["right_only"], [list("AC")])

    def test_interval_genealogies_reject_malformed_ancestry(self):
        for mutate in (lambda a: a["edges"].append(a["edges"][0].copy()),
                       lambda a: a["edges"][0].update(right=5),
                       lambda a: a["edges"][0].update(right=0),
                       lambda a: a["edges"][0].update(target="missing"),
                       lambda a: a["nodes"][3].update(age_generations=0),
                       lambda a: a["nodes"].append({"id": "unused", "label": None, "age_generations": 9}),
                       lambda a: a["edges"].pop(0),
                       lambda a: a["nodes"][1].update(label="A")):
            arg = self._interval_fixture()
            mutate(arg)
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                local_genealogies(arg, graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)
        arg = self._interval_fixture()
        arg["nodes"].append({"id": "above", "label": None, "age_generations": 8})
        arg["edges"].append({"source": "rL", "target": "above", "left": 0, "right": 4})
        with self.assertRaisesRegex(ValueError, "most recent"):
            local_genealogies(arg, graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)

    def test_zero_recombination_matches_kingman(self):
        for seed in range(64):
            result = simulate_linked_loci(list("ABCD"), effective_size=100, boundaries=[0, 1, 2], recombination_rates=[0],
                                        jump_events=self.jump_events, seed=seed)
            expected = self._simulate_kingman(list("ABCD"), effective_size=100, seed=seed)
            self.assertEqual(result["roots"], [expected["tree"]["representation_root"]] * 2)
            self.assertEqual([e["time"] for e in result["events"]],
                             [e["age_generations"] for e in expected["events"]])
            self.assertEqual([e["payload"]["children"] for e in result["events"]],
                             [e["children"] for e in expected["events"]])
            rows = local_genealogies(result["arg"], graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
            self.assertEqual([(r["left"], r["right"], r["tmrca_generations"]) for r in rows],
                             [(0, 2, expected["tmrca_generations"])])
            self.assertEqual({(e["source"], e["target"], e["length"]) for e in rows[0]["tree"]["edges"]},
                             {(e["source"], e["target"], e["length"]) for e in expected["tree"]["edges"]})

    def _linked_loci_marginal_experiment(self, cuts, rates, first_seed, n, cdf_limit):
        """One independent ARG per seed; retain every declared interval, including merged projections."""
        from statistics import correlation
        from ssislib import load_vendored

        sak = load_vendored("ssis_saka_metrics", "vendor/saka_metrics.py")
        conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
        analytic = kingman_expectations(3, 10, ploidy=2)
        intervals = list(zip(cuts, cuts[1:]))
        metrics = ("tmrca_generations", "total_branch_generations")
        samples = {metric: [[] for _ in intervals] for metric in metrics}
        recombined = distinct_roots = 0
        for seed in range(first_seed, first_seed + n):
            run = simulate_linked_loci(list("ABC"), effective_size=10, ploidy=2,
                                       boundaries=cuts, recombination_rates=rates,
                                       jump_events=self.jump_events, seed=seed)
            self.assertEqual(run["evidence"], "simulated")
            recombined += any(e["event"] == "recombination" for e in run["events"])
            distinct_roots += len(set(run["roots"])) > 1
            rows = local_genealogies(run["arg"], graph_factory=self.Graph,
                                     rooted_tree=self.onto.rooted_tree)["intervals"]
            for i, (left, right) in enumerate(intervals):
                # Projection can combine adjacent input intervals sharing all edges.
                row, = [r for r in rows if r["left"] <= left < right <= r["right"]]
                self.assertEqual(row["tree"]["representation_root"], run["roots"][i])
                t = row["tmrca_generations"]
                length = math.fsum(e["length"] for e in row["tree"]["edges"])
                self.assertTrue(0 < t and math.isfinite(length))
                self.assertGreaterEqual(length, 2*t - 1e-10)
                self.assertLessEqual(length, 3*t + 1e-10)
                samples[metrics[0]][i].append(t)
                samples[metrics[1]][i].append(length)
        self.assertGreater(recombined, 0)
        self.assertGreater(distinct_roots, 0)

        facts, bounds, summaries = {}, {}, {}
        for metric, columns in samples.items():
            variance_key = "variance_" + metric + "2"
            mean, variance = analytic["expected_" + metric], analytic[variance_key]
            # With three samples, each marginal is the sum of two independent
            # exponentials. Total branch length weights waits by lineage count.
            a, b = sorted(w["mean_generations"] * (w["lineages"] if metric == metrics[1] else 1)
                          for w in analytic["waiting_times"])
            # Fourth central moment via exponential cumulants, and exact
            # sampling variance of the unbiased sample variance for iid ARGs.
            fourth = 6*(a**4 + b**4) + 3*variance**2
            mean_se = math.sqrt(variance/n)
            variance_se = math.sqrt((fourth - (n-3)/(n-1)*variance**2)/n)

            def cdf(x):
                return 1 - (b*math.exp(-x/b) - a*math.exp(-x/a))/(b-a)

            marginal = []
            for i, values in enumerate(columns):
                observed = sak.describe(values)
                self.assertEqual(observed["count"], n)
                unbiased = observed["population_stddev"]**2*n/(n-1)
                # Both limits at each jump of the empirical CDF; valid also for ties.
                distance = max(max(j/n-cdf(x), cdf(x)-(j-1)/n)
                               for j, x in enumerate(sorted(values), 1))
                prefix = f"{metric}:{i}"
                errors = {"mean": abs(observed["mean"]-mean),
                          "variance": abs(unbiased-variance), "cdf": distance}
                # Moment limits are deliberately conservative regression bands,
                # not simultaneous 6-sigma confidence intervals.
                for key, limit in (("mean", 6*mean_se), ("variance", 6*variance_se),
                                   ("cdf", cdf_limit)):
                    name = f"{prefix}:{key}"
                    facts[name] = errors[key]
                    bounds[name] = {"col": name, "op": "<=", "value": limit}
                marginal.append({"interval": list(intervals[i]), "simulated": observed,
                                 "sample_variance": unbiased, "errors": errors})

            # Paired by seed, never flatten the N x loci matrix as iid data.
            # The cluster mean SE reflects all within-ARG covariances.
            seed_means = [math.fsum(row)/len(columns) for row in zip(*columns, strict=True)]
            cluster = sak.describe(seed_means)
            summaries[metric] = {
                "analytic": {"mean": mean, "variance": variance,
                             "mean_mcse": mean_se, "sample_variance_mcse": variance_se,
                             "exponential_means": [a, b]},
                "marginals": marginal,
                "simulated_seed_mean": cluster["mean"],
                "cluster_mean_mcse": cluster["population_stddev"]/math.sqrt(n-1),
                "naive_iid_mean_mcse_not_for_inference": math.sqrt(variance/(n*len(columns))),
                "paired_pearson": [{"indices": [i, j], "r": correlation(columns[i], columns[j])}
                                   for i, j in itertools.combinations(range(len(columns)), 2)],
            }
        verdicts = conditions.compare_conditions(facts, bounds)
        return {"schema": "linked-loci-marginal-experiment/1", "evidence": "simulated",
                "analytic_reference": analytic, "boundaries": cuts, "recombination_rates": rates,
                "replicates": n, "first_seed": first_seed, "runs_with_recombination": recombined,
                "runs_with_distinct_roots": distinct_roots, "cdf_limit": cdf_limit,
                "metrics": summaries, "conditions": bounds, "verdicts": verdicts}

    def test_positive_recombination_kingman_marginals(self):
        # Predeclared fixed ensembles. One draw per seed per locus; no filtering
        # by event count, root or whether recombination actually occurred.
        cases = [([0, 1, 2], [.05]), ([0, 4, 10, 12, 30], [.02, .04, .01]),
                 (list(range(17)), [.002]*15)]
        n = 2048
        # DKW simultaneous CDF bands, union bound over both metrics and every
        # locus in all three cases. No independence between loci is assumed.
        family_alpha = .01
        comparisons = 2*sum(len(cuts)-1 for cuts, _ in cases)
        cdf_limit = math.sqrt(math.log(2*comparisons/family_alpha)/(2*n))
        for i, (cuts, rates) in enumerate(cases):
            with self.subTest(intervals=len(cuts)-1):
                result = self._linked_loci_marginal_experiment(cuts, rates, 10000+i*n, n, cdf_limit)
                result["cdf_family_alpha"] = family_alpha
                result["cdf_family_comparisons"] = comparisons
                print(json.dumps(result, sort_keys=True, allow_nan=False))
                self.assertTrue(result["verdicts"])
                self.assertTrue(all(v is True for v in result["verdicts"].values()),
                                {k: v for k, v in result["verdicts"].items() if v is not True})

    def test_two_locus_model_and_bounds(self):
        for seed in range(64):
            opts = dict(effective_size=10, boundaries=[0, 1, 2], recombination_rates=[.05], jump_events=self.jump_events, seed=seed)
            result = simulate_linked_loci(list("ABC"), **opts)
            self.assertEqual(result, simulate_linked_loci(list("CBA"), **opts))
            rows = local_genealogies(result["arg"], graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
            roots = {locus: row["tree"]["representation_root"] for row in rows
                     for locus in range(row["left"], row["right"])}
            self.assertEqual([roots[0], roots[1]], result["roots"])
            for row in rows:
                tree = row["tree"]
                graph = self._graph(tree)
                root = tree["representation_root"]
                weights = {(e["source"], e["predicate"], e["target"]): e["length"] for e in tree["edges"]}
                paths = self.onto.dijkstra(graph, root, predicates=["local_parent"],
                                                           direction="in", weights=weights)["distance"]
                for sample in ("n0", "n1", "n2"):
                    self.assertAlmostEqual(paths[sample], row["tmrca_generations"])
                self.assertEqual(tree["evidence"], "simulated")
                if seed == 0:
                    self._roundtrip(tree)
            if seed == 0:
                self.assertEqual(Counter(e["event"] for e in result["events"]),
                                 {"coalescence": 5, "recombination": 3})
                self.assertEqual(result["roots"], ["n11", "n13"])
                self.assertAlmostEqual(rows[0]["tmrca_generations"], 22.10018859445907)
                self.assertAlmostEqual(rows[1]["tmrca_generations"], 35.57202443457005)
        for options in ({"recombination_rates": [-1]}, {"recombination_rates": [math.nan]},
                        {"max_events": 1}, {"max_events": True}):
            opts = dict(effective_size=10, boundaries=[0, 1, 2], recombination_rates=[.05], jump_events=self.jump_events, seed=0)
            with self.subTest(options=options), self.assertRaises(ValueError):
                simulate_linked_loci(list("ABC"), **(opts | options))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            simulate_linked_loci(list("ABC"), effective_size=10, boundaries=[0, 1, 2], recombination_rates=[.05],
                               jump_events=lambda *a, **k: iter(()))

    def test_linked_loci_material_conservation_and_paths(self):
        cuts = [0, 4, 10, 12, 30]
        for seed in range(64):
            result = simulate_linked_loci(list("ABC"), effective_size=10, boundaries=cuts,
                                          recombination_rates=[.02, .04, .01],
                                          jump_events=self.jump_events, seed=seed)
            # Independent set-valued replay of the reported biological events.
            active = {n: set(range(4)) for n in ("n0", "n1", "n2")}
            expected = [set() for _ in range(4)]
            resolved = {}
            for event in result["events"]:
                p = event["payload"]
                if event["event"] == "coalescence":
                    a, b = p["children"]
                    parent, = p["parents"]
                    left, right = active.pop(a), active.pop(b)
                    for child, material in ((a, left), (b, right)):
                        for locus in material:
                            expected[locus].add((child, parent))
                    active[parent] = left | right
                else:
                    self.assertEqual(event["event"], "recombination")
                    child, = p["children"]
                    a, b = p["parents"]
                    split = cuts.index(p["breakpoint"])
                    material = active.pop(child)
                    left = {locus for locus in material if locus < split}
                    right = material - left
                    self.assertTrue(left and right)
                    active[a], active[b] = left, right
                    for parent, loci in ((a, left), (b, right)):
                        for locus in loci:
                            expected[locus].add((child, parent))
                finished = []
                for locus in range(4):
                    holders = [node for node, material in active.items() if locus in material]
                    if locus not in resolved and len(holders) == 1:
                        resolved[locus] = holders[0]
                        finished.append(locus)
                        active = {node: material - {locus} for node, material in active.items()
                                  if material - {locus}}
                self.assertEqual(p["resolved_loci"], finished)
            self.assertEqual(active, {})
            self.assertEqual(result["roots"], [resolved[i] for i in range(4)])
            rows = local_genealogies(result["arg"], graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
            for locus, (start, end) in enumerate(zip(cuts, cuts[1:])):
                row, = [row for row in rows if row["left"] <= start < end <= row["right"]]
                tree = row["tree"]
                root = tree["representation_root"]
                self.assertEqual(root, resolved[locus])
                self.assertEqual({(e["source"], e["target"]) for e in tree["edges"]}, expected[locus])
                graph = self._graph(tree)
                weights = {(e["source"], e["predicate"], e["target"]): e["length"] for e in tree["edges"]}
                paths = self.onto.dijkstra(graph, root, predicates=["local_parent"],
                                                           direction="in", weights=weights)["distance"]
                for sample in ("n0", "n1", "n2"):
                    self.assertAlmostEqual(paths[sample], row["tmrca_generations"])
                if seed == 0:
                    self._roundtrip(tree)
            if seed == 0:
                self.assertEqual(Counter(e["event"] for e in result["events"]),
                                 {"coalescence": 5, "recombination": 3})
                self.assertEqual(result["roots"], ["n13", "n13", "n13", "n12"])
                self.assertEqual(Counter(e["payload"]["breakpoint"] for e in result["events"]
                                         if e["event"] == "recombination"), {4: 1, 10: 1, 12: 1})
                self.assertEqual(len(result["arg"]["edges"]), 17)
                self.assertAlmostEqual(rows[0]["tmrca_generations"], 22.898870376724062)
                self.assertAlmostEqual(rows[-1]["tmrca_generations"], 19.140462575371043)

    def _linked_locus_marginal_experiment(self, cuts, rates, *, replicates, family_size):
        """Three-copy analytic oracle; one independent replicate per seed.

        The local trees come from SSIS and ONTO; FFSS executes the stochastic
        events. No pooling of linked intervals as independent observations.
        """
        import statistics
        from ssislib import load_vendored
        sak = load_vendored("ssis_saka_metrics", "vendor/saka_metrics.py")
        conditions = load_vendored("ssis_pyth_conditions", "vendor/pyth_conditions.py")
        expected = kingman_expectations(3, 10, ploidy=2)
        metrics = (
            ("tmrca_generations", "expected_tmrca_generations",
             "variance_tmrca_generations2", 0),
            ("total_branch_generations", "expected_total_branch_generations",
             "variance_total_branch_generations2", 1),
        )
        intervals = list(zip(cuts, cuts[1:]))
        observations = {key: [[] for _ in intervals] for key, *_ in metrics}
        breakpoints = Counter()
        recombining = discordant = 0
        for seed in range(replicates):
            run = simulate_linked_loci(list("ABC"), effective_size=10, ploidy=2,
                                       boundaries=cuts, recombination_rates=rates,
                                       jump_events=self.jump_events, seed=seed)
            self.assertEqual(run["evidence"], "simulated")
            observed_breaks = [e["payload"]["breakpoint"] for e in run["events"]
                               if e["event"] == "recombination"]
            breakpoints.update(observed_breaks)
            recombining += bool(observed_breaks)
            rows = local_genealogies(run["arg"], graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
            self.assertEqual(len(run["roots"]), len(intervals))
            times = []
            for i, (left, right) in enumerate(intervals):
                # The projection may merge adjacent intervals with identical
                # ancestry, so locate each requested interval by containment.
                row, = [r for r in rows if r["left"] <= left < right <= r["right"]]
                tree = row["tree"]
                self.assertEqual(tree["representation_root"], run["roots"][i])
                self.assertEqual(tree["branch_length_unit"], "generations")
                t = row["tmrca_generations"]
                length = math.fsum(e["length"] for e in tree["edges"])
                self.assertGreater(t, 0)
                self.assertGreaterEqual(length, 2*t - 1e-10)
                self.assertLessEqual(length, 3*t + 1e-10)
                observations["tmrca_generations"][i].append(t)
                observations["total_branch_generations"][i].append(length)
                times.append(t)
            discordant += len(set(times)) > 1
        self.assertGreater(recombining, 0)
        self.assertGreater(discordant, 0)
        self.assertEqual(set(breakpoints), set(cuts[1:-1]))

        # DKW uniform CDF bound with a union bound across every scenario,
        # interval and metric. It does not assume independence across loci.
        alpha = .001
        dkw_limit = math.sqrt(math.log(2*family_size/alpha)/(2*replicates))
        facts, bounds, summaries = {}, {}, {}
        for key, mean_key, var_key, weighted in metrics:
            mean, var = expected[mean_key], expected[var_key]
            scales = sorted(w["mean_generations"] * (w["lineages"] if weighted else 1)
                            for w in expected["waiting_times"])
            a, b = scales
            # For n=3 both metrics are sums of two exponentials with
            # distinct means. This is the exact continuous marginal CDF.
            def cdf(x):
                return 1 - (b*math.exp(-x/b) - a*math.exp(-x/a))/(b-a)

            mean_se = math.sqrt(var/replicates)
            # Fourth central moment from exponential cumulants. Exact
            # sampling variance of the unbiased sample variance (iid seeds).
            fourth = 3*var**2 + 6*math.fsum(s**4 for s in scales)
            variance_se = math.sqrt((fourth - (replicates-3)/(replicates-1)*var**2)
                                    / replicates)
            samples = observations[key]
            marginal = []
            for i, values in enumerate(samples):
                summary = sak.describe(values)
                self.assertEqual(summary["count"], replicates)
                sample_var = summary["population_stddev"]**2 * replicates/(replicates-1)
                dkw_distance = max(max(j/replicates - cdf(x), cdf(x) - (j-1)/replicates)
                                   for j, x in enumerate(sorted(values), 1))
                marginal.append({"interval": list(intervals[i]), "mean": summary["mean"],
                                 "sample_variance": sample_var, "count": summary["count"],
                                 "mean_standard_error_analytic": mean_se,
                                 "variance_standard_error_analytic": variance_se,
                                 "cdf_sup_distance": dkw_distance})
                for name, error, limit in (
                    ("mean", abs(summary["mean"]-mean), 6*mean_se),
                    ("variance", abs(sample_var-var), 6*variance_se),
                    ("cdf", dkw_distance, dkw_limit),
                ):
                    condition_id = f"{key}:{i}:{name}"
                    facts[condition_id] = error
                    bounds[condition_id] = {"col": condition_id, "op": "<=", "value": limit}

            # Pair by replicate, never by independently sorted marginal samples.
            correlations = [{"interval_indices": [i, j],
                             "pearson_r": statistics.correlation(samples[i], samples[j])}
                            for i, j in itertools.combinations(range(len(intervals)), 2)]
            # Equal-weighted interval mean: estimate its Monte Carlo error
            # from one aggregate value per replicate (preserves covariance).
            per_replicate = [math.fsum(values)/len(intervals)
                             for values in zip(*samples, strict=True)]
            aggregate = sak.describe(per_replicate)
            summaries[key] = {"marginals": marginal, "paired_correlations": correlations,
                              "replicate_mean": aggregate["mean"],
                              "replicate_mean_standard_error":
                                  aggregate["population_stddev"]/math.sqrt(replicates-1)}

        verdicts = conditions.compare_conditions(facts, bounds)
        return {"schema": "linked-locus-marginal-experiment/1", "analytic": expected,
                "simulated": {"evidence": "simulated", "replicates": replicates,
                              "seed_start": 0, "seed_stop_exclusive": replicates,
                              "boundaries": cuts, "recombination_rates": rates,
                              "recombining_replicates": recombining,
                              "discordant_tmrca_replicates": discordant,
                              "breakpoint_counts": dict(sorted(breakpoints.items())),
                              "metrics": summaries},
                "acceptance": {"moment_standard_errors": 6, "cdf_family_alpha": alpha,
                               "cdf_family_size": family_size, "cdf_limit": dkw_limit,
                               "facts": facts, "conditions": bounds, "verdicts": verdicts}}

    def test_positive_recombination_marginals(self):
        # Fixed scenarios cover unequal-length, unequal-rate and maximum-size
        # maps. The 16-interval case uses a modest positive total hazard.
        cases = (([0, 1, 2], [.05]),
                 ([0, 4, 10, 12, 30], [.02, .04, .01]),
                 (list(range(17)), [.002]*15))
        family_size = 2*sum(len(cuts)-1 for cuts, _ in cases)
        expected = kingman_expectations(3, 10, ploidy=2)
        self.assertAlmostEqual(expected["expected_tmrca_generations"], 80/3)
        self.assertAlmostEqual(expected["variance_tmrca_generations2"], 4000/9)
        self.assertAlmostEqual(expected["expected_total_branch_generations"], 60)
        self.assertAlmostEqual(expected["variance_total_branch_generations2"], 2000)
        for cuts, rates in cases:
            with self.subTest(cuts=cuts, rates=rates):
                report = self._linked_locus_marginal_experiment(
                    cuts, rates, replicates=2048, family_size=family_size)
                print(json.dumps(report, sort_keys=True, allow_nan=False))
                verdicts = report["acceptance"]["verdicts"]
                self.assertEqual(len(verdicts), 6*(len(cuts)-1))
                self.assertTrue(all(v is True for v in verdicts.values()),
                                {k: v for k, v in verdicts.items() if v is not True})

    def test_linked_loci_maximum_intervals_zero_rate_and_invalid_map(self):
        for seed in range(64):
            result = simulate_linked_loci(list("ABC"), effective_size=10,
                                          boundaries=list(range(17)), recombination_rates=[0]*15,
                                          jump_events=self.jump_events, seed=seed)
            expected = self._simulate_kingman(list("ABC"), effective_size=10, seed=seed)
            self.assertEqual(result["roots"], [expected["tree"]["representation_root"]]*16)
            row, = local_genealogies(result["arg"], graph_factory=self.Graph, rooted_tree=self.onto.rooted_tree)["intervals"]
            self.assertEqual((row["left"], row["right"]), (0, 16))
            self.assertEqual(row["tmrca_generations"], expected["tmrca_generations"])
            self.assertEqual({(e["source"], e["target"], e["length"]) for e in row["tree"]["edges"]},
                             {(e["source"], e["target"], e["length"]) for e in expected["tree"]["edges"]})
        for cuts, rates in (([1, 2, 3], [.1]), ([0, 1, 1], [.1]), ([0, 1, 2], []),
                            ([0, 1, 2], [True]), ([0, 1, 2], [math.nan]),
                            ([0, 1, 2], [1.1]), ([0, 1, True], [.1]),
                            (list(range(18)), [0]*16), ([0, 1, 10**9+1], [.1]),
                            (None, [.1]), ([0, 1, 2], None)):
            with self.subTest(cuts=cuts, rates=rates), self.assertRaises(ValueError):
                simulate_linked_loci(list("ABC"), effective_size=10, boundaries=cuts,
                                     recombination_rates=rates, jump_events=self.jump_events)

    def test_kingman_genealogy_xml_and_onto_paths(self):
        result = self._simulate_kingman(list("ABCD"), effective_size=100, seed=17)
        tree = self._roundtrip(result["tree"])
        graph = self._graph(tree)
        tips = [n["id"] for n in tree["nodes"] if n["type"] == "sample"]
        root = tree["representation_root"]
        ancestry = self.onto.common_ancestors(graph, tips, predicate="simulated_parent")
        self.assertEqual(ancestry["lowest_common_ancestors"], [root])
        weights = {(e["source"], e["predicate"], e["target"]): e["length"] for e in tree["edges"]}
        distances = self.onto.dijkstra(graph, root, predicates=["simulated_parent"],
                                       direction="in", weights=weights)["distance"]
        for tip in tips:
            self.assertAlmostEqual(distances[tip], result["tmrca_generations"])
        self.assertEqual(self.onto.tree_partitions(graph, root=root)["leaves"], sorted(tips))

    def test_deep_tree_uses_ironmate_expanded_capacity(self):
        # Strictly increasing pairwise merge distances force a caterpillar
        # with 70 vertex levels, beyond the former 64-level XML limit.
        n = 70
        matrix = {"labels": [f"L{i:02d}" for i in range(n)],
                  "distances": [[0 if i == j else max(i, j)/(n-1) for j in range(n)] for i in range(n)]}
        tree = upgma(matrix)
        graph = self._graph(self._roundtrip(tree))
        result = self.onto.common_ancestors(graph, ["n0", "n1"], predicate="inferred_parent")
        self.assertEqual(result["max_depth"], n)

    def test_phyloxml_roundtrip_preserves_reconstruction(self):
        matrix = distance_matrix(RECORDS, aligned=True)
        self.assertEqual(matrix["distances"], EXPECTED)
        for reconstruct in (upgma, neighbor_joining):
            for model in ("literal-p-distance", "jukes-cantor-69", "kimura-2-parameter"):
                with self.subTest(method=reconstruct.__name__, model=model):
                    self._roundtrip(reconstruct(distance_matrix(RECORDS, aligned=True, model=model)))
        negative = neighbor_joining({"labels": list("ABC"),
                                     "distances": [[0, .1, .1], [.1, 0, .5], [.1, .5, 0]]})
        self.assertEqual(self._roundtrip(negative)["negative_branch_lengths"], 1)

    def _graph(self, tree):
        graph = self.Graph()
        for node in tree["nodes"]:
            graph.add(node["id"], node["type"], label=node["label"])
        for edge in tree["edges"]:
            graph.link(edge["source"], edge["predicate"], edge["target"])
        graph.validate()
        return graph

    def test_xml_roundtrip_graph_topology_and_negative_control(self):
        """Compare labelled topology independently of record order and generated IDs."""
        matrix = distance_matrix(RECORDS, aligned=True)
        for reconstruct in (upgma, neighbor_joining):
            with self.subTest(method=reconstruct.__name__):
                tree = reconstruct(matrix)
                restored = self._roundtrip(tree)

                def projection(record, *, rename=False, changed=False):
                    graph = self.Graph()
                    ids = {n["id"]: ("renamed:" + n["id"] if rename else n["id"])
                           for n in record["nodes"]}
                    for node in reversed(record["nodes"]) if rename else record["nodes"]:
                        # ONTO matches node types, not arbitrary attributes. Encode
                        # the observed leaf label in the test-only projection so
                        # an incorrect taxon swap cannot pass as a tree symmetry.
                        graph.add(ids[node["id"]], json.dumps([node["type"], node["label"]]))
                    predicate = "structure_edge"
                    for edge in record["edges"]:
                        child, parent = edge["source"], edge["target"]
                        if changed:
                            child = {"n1": "n2", "n2": "n1"}.get(child, child)
                        graph.link(ids[child], predicate, ids[parent])
                        if not record["rooted"]:
                            # NJ is unrooted; serialization orientation is not ancestry.
                            graph.link(ids[parent], predicate, ids[child])
                    graph.validate()
                    return graph

                original = projection(tree)
                actual = projection(restored, rename=True)
                wrong = projection(restored, rename=True, changed=True)
                match = self.onto.graph_isomorphism(original, actual)
                self.assertIsNotNone(match)
                self.assertEqual(set(match), set(original.nodes))
                self.assertIsNone(self.onto.graph_isomorphism(original, wrong))
                # All edges in a connected tree are bridges in the simple
                # undirected projection. Check connectivity separately.
                root = "renamed:" + restored["representation_root"]
                self.assertEqual(set(actual.traverse(root, direction="both")) | {root},
                                 set(actual.nodes))
                self.assertEqual(len(self.onto.bridges(actual)), len(restored["edges"]))

    def _lineage_graph(self, edges):
        graph = self.Graph()
        for child, parent in edges:
            graph.add(child, "lineage")
            graph.add(parent, "lineage")
            graph.link(child, "parent", parent)
        return graph

    def _reconciliation_options(self):
        return dict(gene_root="g", species_root="R", gene_predicate="parent",
                    species_predicate="parent", rooted_tree=self.onto.rooted_tree,
                    tree_lca=self.onto.tree_lca)

    def test_gene_reconciliation_independent_duplication_loss_fixture(self):
        species = self._lineage_graph([("A", "X"), ("B", "X"), ("X", "R"), ("C", "R")])
        edges = [("a1", "u"), ("b1", "u"), ("a2", "v"), ("c1", "v"), ("u", "g"), ("v", "g")]
        genes = self._lineage_graph(edges)
        leaf_species = {"a1": "A", "b1": "B", "a2": "A", "c1": "C"}
        opts = self._reconciliation_options()
        result = reconcile_gene_tree(genes, species, leaf_species, **opts)
        self.assertEqual((result["duplications"], result["speciations"], result["inferred_losses"]),
                         (1, 2, 2))
        self.assertEqual(result["gene_to_species"],
                         dict(leaf_species, u="X", v="R", g="R"))
        self.assertEqual({row["gene_node"]: row["event"] for row in result["events"]},
                         {"g": "duplication", "u": "speciation", "v": "speciation"})
        self.assertEqual({(r["gene_parent"], r["gene_child"]): r["inferred_losses"]
                          for r in result["edge_losses"]},
                         {("g", "u"): 1, ("g", "v"): 0, ("u", "a1"): 0, ("u", "b1"): 0,
                          ("v", "a2"): 1, ("v", "c1"): 0})
        self.assertEqual({tuple(row["genes"]): row["relationship"] for row in result["gene_pairs"]},
                         {("a1", "b1"): "ortholog", ("a2", "c1"): "ortholog",
                          ("a1", "a2"): "paralog", ("a1", "c1"): "paralog",
                          ("a2", "b1"): "paralog", ("b1", "c1"): "paralog"})
        for pair in result["gene_pairs"]:
            lca = self.onto.common_ancestors(genes, pair["genes"], predicate="parent")
            self.assertEqual(lca["lowest_common_ancestors"], [pair["gene_lca"]])
        self.assertEqual(result["evidence"], "inferred")
        self.assertEqual(result["unrepresented_species"], [])
        self.assertEqual(result, reconcile_gene_tree(
            self._lineage_graph(reversed(edges)), species, leaf_species, **opts))

    def test_gene_reconciliation_speciation_and_unrepresented_species(self):
        species = self._lineage_graph([("A", "X"), ("B", "X"), ("X", "R"), ("C", "R")])
        opts = self._reconciliation_options()
        genes = self._lineage_graph([("a", "u"), ("b", "u"), ("u", "g"), ("c", "g")])
        result = reconcile_gene_tree(genes, species, {"a": "A", "b": "B", "c": "C"}, **opts)
        self.assertEqual((result["duplications"], result["speciations"], result["inferred_losses"]),
                         (0, 2, 0))
        self.assertTrue(all(row["relationship"] == "ortholog" for row in result["gene_pairs"]))
        genes = self._lineage_graph([("a", "g"), ("b", "g")])
        result = reconcile_gene_tree(genes, species, {"a": "A", "b": "A"}, **opts)
        self.assertEqual((result["duplications"], result["speciations"], result["inferred_losses"]),
                         (1, 0, 0))
        self.assertEqual(result["mapped_gene_root"], "A")
        self.assertEqual(result["unrepresented_species"], ["B", "C"])
        self.assertEqual(result["gene_pairs"][0]["relationship"], "paralog")

    def test_gene_reconciliation_rejects_invalid_hypotheses(self):
        species = self._lineage_graph([("A", "X"), ("B", "X"), ("X", "R"), ("C", "R")])
        opts = self._reconciliation_options()
        genes = self._lineage_graph([("a", "g"), ("b", "g")])
        for mapping in ({"a": "A"}, {"a": "A", "b": "X"}, {"a": "A", "b": "D"},
                        {"a": "A", "b": "B", "c": "C"}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                reconcile_gene_tree(genes, species, mapping, **opts)
        valid = {"a": "A", "b": "B"}
        with self.assertRaises(ValueError):
            reconcile_gene_tree(genes, species, valid, **dict(opts, gene_predicate="inferred_branch"))
        for edges in ([("a", "g"), ("b", "g"), ("c", "g")],
                      [("a", "u"), ("u", "g"), ("b", "g")],
                      [("a", "g"), ("b", "g"), ("x", "y"), ("y", "x")],
                      [("a", "g"), ("b", "g"), ("a", "b")]):
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                reconcile_gene_tree(self._lineage_graph(edges), species, valid, **opts)
        unresolved = self._lineage_graph([("A", "R"), ("B", "R"), ("C", "R")])
        with self.assertRaises(ValueError):
            reconcile_gene_tree(genes, unresolved, valid, **opts)

    def test_ancestral_parsimony_matches_independent_exhaustive_oracle(self):
        tree = upgma(distance_matrix(RECORDS, aligned=True))
        graph = self._graph(self._roundtrip(tree))
        leaves = {n["id"]: RECORDS[n["label"]] for n in tree["nodes"] if n["label"] is not None}
        root = tree["representation_root"]
        result = ancestral_parsimony(graph, leaves, root=root, predicate="inferred_parent",
                                     rooted_tree=self.onto.rooted_tree)
        self.assertEqual(result["minimum_changes"], 6)
        self.assertEqual(result["minimum_changes_by_site"], [1, 1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(result["ancestor_states"]["n4"], ["A"] * 8)
        self.assertEqual(result["ancestor_states"]["n5"], list("AAAAGGAA"))
        self.assertEqual(result["ancestor_states"][root], ["A", "A", "A", "A", "AG", "AG", "A", "A"])
        self.assertEqual(result["evidence"], "inferred")
        # Exhaust all 4^3 internal assignments at each site; no reuse of the DP.
        internals = sorted(result["ancestor_states"])
        for pos in range(8):
            best, optimal = 100, []
            for assignment in itertools.product("ACGT", repeat=len(internals)):
                bases = dict(zip(internals, assignment, strict=True))
                bases.update({k: v[pos] for k, v in leaves.items()})
                score = sum(bases[e["source"]] != bases[e["target"]] for e in tree["edges"])
                if score < best:
                    best, optimal = score, [assignment]
                elif score == best:
                    optimal.append(assignment)
            self.assertEqual(result["minimum_changes_by_site"][pos], best)
            for i, node in enumerate(internals):
                self.assertEqual(result["ancestor_states"][node][pos],
                                 "".join(sorted({a[i] for a in optimal})))

    def test_ancestral_parsimony_polytomy_ambiguity_rna_and_invalid_graphs(self):
        graph = self.Graph()
        for node in ("root", "a", "b", "c"):
            graph.add(node, "node")
        for leaf in ("a", "b", "c"):
            graph.link(leaf, "parent", "root")
        opts = dict(root="root", predicate="parent", rooted_tree=self.onto.rooted_tree,
                    alphabet="rna")
        rows = {"a": "AN-", "b": "GNN", "c": "R-N"}
        result = ancestral_parsimony(graph, rows, **opts)
        self.assertEqual(result["ancestor_states"], {"root": ["AG", "ACGU", "ACGU"]})
        self.assertEqual(result["minimum_changes_by_site"], [1, 0, 0])
        self.assertEqual(result["unobserved_sites"], 2)
        for invalid in ({"a": "AN-", "b": "GNN"},
                        dict(rows, d="AAA"), dict(rows, a="A"),
                        dict(rows, a="ATN")):
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                ancestral_parsimony(graph, invalid, **opts)
        with self.assertRaises(ValueError):
            ancestral_parsimony(graph, rows, **dict(opts, predicate="inferred_branch"))
        graph.link("a", "parent", "b")
        with self.assertRaises(ValueError):
            ancestral_parsimony(graph, rows, **opts)
        # Disconnected two-node cycle with each nonroot having one parent:
        # the canonical ONTO rooted-tree validator rejects it.
        cyclic = self.Graph()
        for node in ("root", "a", "b", "x", "y"):
            cyclic.add(node, "node")
        for child, parent in (("a", "root"), ("b", "root"), ("x", "y"), ("y", "x")):
            cyclic.link(child, "parent", parent)
        with self.assertRaises(ValueError):
            ancestral_parsimony(cyclic, {"a": "A", "b": "A"}, **opts)

    def test_inferred_upgma_ancestors_match_independent_fixture(self):
        tree = upgma(distance_matrix(RECORDS, aligned=True))
        graph = self._graph(self._roundtrip(tree))
        # This is a separate synthetic lineage fixture, not biological evidence
        # obtained from the alignment or inferred from the tree under test.
        observed = self.Graph()
        for label in RECORDS:
            observed.add(label, "sequence")
        for internal in ("AB", "CD", "ROOT"):
            observed.add(internal, "fixture_internal")
        for child, parent in (("A", "AB"), ("B", "AB"), ("C", "CD"), ("D", "CD"),
                              ("AB", "ROOT"), ("CD", "ROOT")):
            observed.link(child, "fixture_parent", parent)
        ids = {node["label"]: node["id"] for node in tree["nodes"] if node["label"] is not None}
        for labels, known, inferred in ((["A", "B"], "AB", "n4"), (["C", "D"], "CD", "n5"),
                                       (["A", "C"], "ROOT", "n6"), (list(RECORDS), "ROOT", "n6")):
            with self.subTest(labels=labels):
                truth = self.onto.common_ancestors(observed, labels, predicate="fixture_parent")
                estimated = self.onto.common_ancestors(
                    graph, [ids[label] for label in labels], predicate="inferred_parent")
                self.assertEqual(truth["lowest_common_ancestors"], [known])
                self.assertEqual(estimated["lowest_common_ancestors"], [inferred])
                self.assertEqual(
                    set(estimated["common_ancestors"]),
                    {inferred, "n6"} if inferred != "n6" else {"n6"})
                expected_steps = 2 if known == "ROOT" else 1
                for label in labels:
                    self.assertEqual(estimated["ancestor_distances"][ids[label]][inferred], expected_steps)
        self.assertEqual(self.onto.common_ancestors(
            graph, [ids["A"], ids["B"]], predicate="fixture_parent")["common_ancestors"], [])

    def test_both_trees_reproduce_observed_pair_distances(self):
        for reconstruct in (upgma, neighbor_joining):
            tree = reconstruct(distance_matrix(RECORDS, aligned=True))
            graph = self._graph(self._roundtrip(tree))
            predicate = "inferred_parent" if tree["rooted"] else "inferred_branch"
            weights = {(e["source"], e["predicate"], e["target"]): e["length"]
                       for e in tree["edges"]}
            paths = self.onto.all_pairs_shortest_paths(
                graph, predicates=[predicate], direction="both", weights=weights)
            ids = {node["label"]: node["id"] for node in tree["nodes"] if node["label"] is not None}
            for i, a in enumerate(RECORDS):
                for j, b in enumerate(RECORDS):
                    self.assertAlmostEqual(paths[ids[a]][ids[b]], EXPECTED[i][j])
            if not tree["rooted"]:
                # The arbitrary Newick display root cannot be used as an ancestor.
                self.assertEqual(self.onto.common_ancestors(
                    graph, [ids["A"], ids["B"]], predicate="inferred_parent")["common_ancestors"], [])


if __name__ == "__main__":
    unittest.main()

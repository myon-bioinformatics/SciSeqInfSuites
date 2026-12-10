"""Interval ancestry projection and a bounded two-locus coalescent model."""
import math
from itertools import islice

from ssislib.coalescent import _scale
from ssislib.phylogeny import MAX_TAXA, _check_labels

MAX_EVENTS = 2048
MAX_NODES = MAX_TAXA + 2 * MAX_EVENTS
MAX_EDGES = 4 * MAX_EVENTS
MAX_PROJECTION_WORK = 2_000_000


def local_genealogies(arg, *, graph_factory):
    """Project integer half-open interval ancestry edges to rooted local trees.

    Input is an explicit time-oriented ancestry hypothesis, not inferred from
    sequences. Every interval must connect every sample to one root. ONTO's
    Graph provides relationship lookup and connectivity. Unary vertices are
    retained; root ages and edge lengths use generations, not genetic distance.
    """
    if arg.get("schema") != "interval-ancestry/1" or arg.get("evidence") not in ("provided", "simulated", "inferred"):
        raise ValueError("expected explicit interval ancestry and evidence")
    length = arg["genome_length"]
    if type(length) is not int or not 1 <= length <= 10**9:
        raise ValueError("invalid genome length")
    raw_nodes, edges = arg["nodes"], arg["edges"]
    if not 3 <= len(raw_nodes) <= MAX_NODES or not 1 <= len(edges) <= MAX_EDGES:
        raise ValueError("ancestry table size outside bounds")
    nodes, samples = {}, {}
    for row in raw_nodes:
        node, label, age = row["id"], row["label"], row["age_generations"]
        if not isinstance(node, str) or not node or node in nodes:
            raise ValueError("duplicate or invalid node ID")
        if type(age) not in (int, float) or not 0 <= age <= 1e300:
            raise ValueError("invalid ancestor age")
        if label is not None:
            if age != 0:
                raise ValueError("samples must be contemporaneous")
            samples[node] = label
        nodes[node] = row
    _check_labels(list(samples.values()))
    boundaries, used = {0, length}, set(samples)
    for edge in edges:
        child, parent, left, right = (edge[k] for k in ("source", "target", "left", "right"))
        if child not in nodes or parent not in nodes:
            raise ValueError("unknown ancestry endpoint")
        if (type(left) is not int or type(right) is not int or not 0 <= left < right <= length
                or nodes[child]["age_generations"] >= nodes[parent]["age_generations"]):
            raise ValueError("invalid interval or nonincreasing ancestor age")
        boundaries.update((left, right))
        used.update((child, parent))
    if used != nodes.keys() or (len(boundaries) - 1) * len(edges) > MAX_PROJECTION_WORK:
        raise ValueError("unused node or interval projection budget exceeded")
    intervals = []
    cuts = sorted(boundaries)
    for left, right in zip(cuts, cuts[1:]):
        graph = graph_factory()
        for sample in samples:
            graph.add(sample, "sample")
        local_edges, parents = [], set()
        for edge in edges:
            if not edge["left"] <= left < right <= edge["right"]:
                continue
            child, parent = edge["source"], edge["target"]
            if child in parents:
                raise ValueError("multiple parents within a genomic interval")
            parents.add(child)
            for node in (child, parent):
                graph.add(node, "sample" if node in samples else "ancestor")
            graph.link(child, "local_parent", parent)
            local_edges.append({"source": child, "target": parent, "predicate": "local_parent",
                                "length": nodes[parent]["age_generations"] - nodes[child]["age_generations"]})
        graph.validate()
        roots = [n for n in graph.nodes if not graph.out(n, "local_parent")]
        tips = {n for n in graph.nodes if not graph.inc(n, "local_parent")}
        if len(roots) != 1 or tips != samples.keys():
            raise ValueError("interval must have one root and exactly the declared sample tips")
        root = roots[0]
        if len(graph.inc(root, "local_parent")) < 2:
            raise ValueError("local root must be the most recent common ancestor")
        if set(graph.traverse(root, ("local_parent",), direction="in")) | {root} != graph.nodes.keys():
            raise ValueError("disconnected local genealogy")
        tree = {"schema": "local-genealogy/1", "evidence": arg["evidence"],
                "method": "interval-projection", "rooted": True, "representation_root": root,
                "branch_length_unit": "generations", "negative_branch_lengths": 0,
                "nodes": [{"id": n, "type": graph.nodes[n]["type"], "label": nodes[n]["label"]}
                          for n in sorted(graph.nodes)],
                "edges": sorted(local_edges, key=lambda e: (e["source"], e["target"]))}
        intervals.append({"left": left, "right": right, "tree": tree,
                          "tmrca_generations": nodes[root]["age_generations"]})
    return {"schema": "local-genealogies/1", "evidence": arg["evidence"],
            "coordinate_convention": "0-based-half-open", "intervals": intervals}


def simulate_two_locus(labels, *, effective_size, recombination_rate, jump_events,
                       ploidy=2, seed=0, max_events=MAX_EVENTS):
    """Simulate two linked loci in a neutral constant-size population.

    Each active lineage carries locus 0, locus 1, or both. All lineage pairs
    merge at rate 1/(ploidy*Ne); a lineage carrying both splits at the given
    rate per generation. Stop tracking a locus at its MRCA. FFSS owns event
    time and randomness. No sequence/mutation model, inference or arbitrary
    crossover map. Integer intervals [0,1), [1,2) denote loci, not base pairs.
    """
    if isinstance(labels, (str, bytes)) or type(seed) is not int:
        raise ValueError("expected a collection of labels and an integer seed")
    if type(max_events) is not int or not 1 <= max_events <= MAX_EVENTS:
        raise ValueError("invalid ancestry event budget")
    if type(recombination_rate) not in (int, float) or not 0 <= recombination_rate <= 1:
        raise ValueError("recombination hazard must be finite in [0,1]")
    labels = list(islice(labels, MAX_TAXA + 1))
    _check_labels(labels)
    labels.sort()
    scale = _scale(len(labels), effective_size, ploidy)
    nodes = [{"id": f"n{i}", "label": label, "age_generations": 0.0}
             for i, label in enumerate(labels)]
    initial = [(i, 3) for i in range(len(nodes))]
    edges, resolved = [], {}

    def new_node(time):
        index = len(nodes)
        nodes.append({"id": f"n{index}", "label": None, "age_generations": time})
        return index

    def link(child, parent, mask):
        left, right = {1: (0, 1), 2: (1, 2), 3: (0, 2)}[mask]
        edges.append({"source": f"n{child}", "target": f"n{parent}", "left": left, "right": right})

    def rates(active):
        return {"coalescence": math.comb(len(active), 2) / scale,
                "recombination": recombination_rate * sum(mask == 3 for _, mask in active)}

    def transition(active, channel, rng, time):
        if channel == "coalescence":
            a, b = sorted(rng.sample(active, 2))
            parent = new_node(time)
            for child, mask in (a, b):
                link(child, parent, mask)
            consumed, created = [a, b], [(parent, a[1] | b[1])]
        elif channel == "recombination":
            a = rng.choice([row for row in active if row[1] == 3])
            created = [(new_node(time), mask) for mask in (1, 2)]
            for parent, mask in created:
                link(a[0], parent, mask)
            consumed = [a]
        else:
            raise ValueError("unknown ancestry event channel")
        remaining = [row for row in active if row not in consumed] + created
        finished = []
        for locus, mask in enumerate((1, 2)):
            carriers = [node for node, material in remaining if material & mask]
            if locus not in resolved and len(carriers) == 1:
                resolved[locus] = f"n{carriers[0]}"
                finished.append(locus)
                remaining = [(node, material & ~mask) for node, material in remaining if material & ~mask]
        payload = {"children": [f"n{i}" for i, _ in consumed],
                   "parents": [f"n{i}" for i, _ in created], "resolved_loci": finished}
        return remaining, payload

    events = list(jump_events(initial, rates, transition, seed=seed, max_events=max_events))
    if set(resolved) != {0, 1}:
        raise ValueError("incomplete ancestry event stream")
    return {"schema": "two-locus-coalescent/1", "evidence": "simulated", "seed": seed,
            "effective_size": effective_size, "ploidy": ploidy, "recombination_rate": recombination_rate,
            "roots": [resolved[i] for i in range(2)], "events": events,
            "arg": {"schema": "interval-ancestry/1", "evidence": "simulated", "genome_length": 2,
                    "nodes": nodes, "edges": edges}}

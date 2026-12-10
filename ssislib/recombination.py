"""Interval ancestry projection and a bounded linked-locus coalescent model."""
import math
from itertools import islice

from ssislib.coalescent import _scale
from ssislib.phylogeny import MAX_TAXA, _check_labels

MAX_EVENTS = 2048
MAX_LOCI = 16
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


def simulate_linked_loci(labels, *, effective_size, boundaries, recombination_rates,
                         jump_events, ploidy=2, seed=0, max_events=MAX_EVENTS):
    """Bounded neutral coalescent on 2..16 linked genomic intervals.

    Boundaries are increasing integer coordinates starting at zero; each
    internal boundary has a crossover hazard per eligible lineage per
    generation. A lineage is eligible when it carries material on both
    sides, including across a gap. Stop each interval at its own MRCA.
    FFSS owns event timing and weighted channel selection. No sequence,
    mutation, changing demography or inference model.
    """
    if isinstance(labels, (str, bytes)) or type(seed) is not int:
        raise ValueError("expected a collection of labels and an integer seed")
    if type(max_events) is not int or not 1 <= max_events <= MAX_EVENTS:
        raise ValueError("invalid ancestry event budget")
    if isinstance(boundaries, (str, bytes)) or isinstance(recombination_rates, (str, bytes)):
        raise ValueError("expected boundaries and crossover hazards as collections")
    try:
        cuts = list(islice(boundaries, MAX_LOCI + 2))
        hazards = list(islice(recombination_rates, MAX_LOCI + 1))
    except TypeError as exc:
        raise ValueError("expected iterable boundaries and crossover hazards") from exc
    if (not 3 <= len(cuts) <= MAX_LOCI + 1 or any(type(x) is not int for x in cuts)
            or cuts[0] != 0 or cuts[-1] > 10**9 or any(a >= b for a, b in zip(cuts, cuts[1:]))):
        raise ValueError("expected 2..16 intervals with strictly increasing integer boundaries from zero")
    n_loci = len(cuts) - 1
    if len(hazards) != n_loci - 1 or any(type(h) not in (int, float) or not 0 <= h <= 1 for h in hazards):
        raise ValueError("one finite crossover hazard in [0,1] per internal boundary required")
    labels = list(islice(labels, MAX_TAXA + 1))
    _check_labels(labels)
    labels.sort()
    scale = _scale(len(labels), effective_size, ploidy)
    nodes = [{"id": f"n{i}", "label": label, "age_generations": 0.0}
             for i, label in enumerate(labels)]
    initial = [(i, (1 << n_loci) - 1) for i in range(len(nodes))]
    edges, resolved = [], {}
    channels = {f"recombination:{i:02d}": (i, (1 << i) - 1, hazard)
                for i, hazard in enumerate(hazards, 1)}

    def new_node(time):
        index = len(nodes)
        nodes.append({"id": f"n{index}", "label": None, "age_generations": time})
        return index

    def link(child, parent, mask):
        # One edge for each contiguous run of inherited intervals; no
        # per-base expansion and no edge spanning a gap of absent material.
        while mask:
            start = (mask & -mask).bit_length() - 1
            end = start + 1
            while mask & (1 << end):
                end += 1
            if len(edges) >= MAX_EDGES:
                raise ValueError("ancestry edge budget exceeded")
            edges.append({"source": f"n{child}", "target": f"n{parent}",
                          "left": cuts[start], "right": cuts[end]})
            mask &= ~((1 << end) - 1)

    def eligible(active, below):
        return [row for row in active if row[1] & below and row[1] & ~below]

    def rates(active):
        return {"coalescence": math.comb(len(active), 2) / scale,
                **{name: hazard * len(eligible(active, below))
                   for name, (_, below, hazard) in channels.items() if hazard}}

    def transition(active, channel, rng, time):
        breakpoint = None
        if channel == "coalescence":
            a, b = sorted(rng.sample(active, 2))
            parent = new_node(time)
            for child, mask in (a, b):
                link(child, parent, mask)
            consumed, created = [a, b], [(parent, a[1] | b[1])]
        elif channel in channels:
            split, below, _ = channels[channel]
            a = rng.choice(eligible(active, below))
            created = [(new_node(time), mask) for mask in (a[1] & below, a[1] & ~below)]
            for parent, mask in created:
                link(a[0], parent, mask)
            consumed = [a]
            breakpoint = cuts[split]
        else:
            raise ValueError("unknown ancestry event channel")
        remaining = [row for row in active if row not in consumed] + created
        finished = []
        for locus in range(n_loci):
            mask = 1 << locus
            carriers = [node for node, material in remaining if material & mask]
            if locus not in resolved and len(carriers) == 1:
                resolved[locus] = f"n{carriers[0]}"
                finished.append(locus)
                remaining = [(node, material & ~mask) for node, material in remaining if material & ~mask]
        payload = {"children": [f"n{i}" for i, _ in consumed],
                   "parents": [f"n{i}" for i, _ in created], "resolved_loci": finished}
        if breakpoint is not None:
            payload["breakpoint"] = breakpoint
        return remaining, payload

    events = []
    for row in jump_events(initial, rates, transition, seed=seed, max_events=max_events):
        events.append({**row, "event": "recombination" if row["event"] in channels else row["event"]})
    if set(resolved) != set(range(n_loci)):
        raise ValueError("incomplete ancestry event stream")
    return {"schema": "linked-locus-coalescent/1", "evidence": "simulated", "seed": seed,
            "effective_size": effective_size, "ploidy": ploidy, "boundaries": cuts,
            "recombination_rates": hazards, "roots": [resolved[i] for i in range(n_loci)],
            "events": events,
            "arg": {"schema": "interval-ancestry/1", "evidence": "simulated", "genome_length": cuts[-1],
                    "nodes": nodes, "edges": edges}}

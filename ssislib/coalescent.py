"""Kingman coalescent reference values and seeded simulated gene genealogies."""
import math
import random
from itertools import islice

from ssislib.phylogeny import MAX_TAXA, _append_tree_join, _check_labels

MAX_EFFECTIVE_SIZE = 10**12


def _scale(sample_count, effective_size, ploidy):
    if type(sample_count) is not int or not 2 <= sample_count <= MAX_TAXA:
        raise ValueError(f"sample_count must be an integer in 2..{MAX_TAXA}")
    if type(effective_size) is not int or not 1 <= effective_size <= MAX_EFFECTIVE_SIZE:
        raise ValueError("effective_size must be a positive integer <= 10**12")
    if type(ploidy) is not int or ploidy not in (1, 2):
        raise ValueError("ploidy must be 1 (haploid) or 2 (diploid autosomal)")
    return effective_size * ploidy


def kingman_expectations(sample_count, effective_size, *, ploidy=2):
    """Constant-size neutral Kingman model, contemporaneous samples, no recombination.

    Effective size is the number of haploid or diploid individuals as specified.
    In generations the exponential waiting rate is C(k,2)/(ploidy * Ne).
    The returned moments concern this model, not an estimated population.
    """
    scale = _scale(sample_count, effective_size, ploidy)
    waits = [(k, scale / math.comb(k, 2)) for k in range(sample_count, 1, -1)]
    return {"schema": "kingman-expectations/1", "evidence": "analytic-model",
            "sample_count": sample_count, "effective_size": effective_size, "ploidy": ploidy,
            "waiting_times": [{"lineages": k, "mean_generations": t} for k, t in waits],
            "expected_tmrca_generations": math.fsum(t for k, t in waits),
            "variance_tmrca_generations2": math.fsum(t*t for k, t in waits),
            "expected_total_branch_generations": math.fsum(k*t for k, t in waits),
            "variance_total_branch_generations2": math.fsum((k*t)**2 for k, t in waits)}


def simulate_kingman(labels, *, effective_size, ploidy=2, seed=0):
    """One seeded genealogy from the neutral constant-size Kingman model.

    Uniform unordered active-lineage pairs merge backward in continuous
    generation time. The tree reuses the existing flat exchange record;
    event ages and model settings are separate from the tree. No mutation,
    recombination, gene conversion, selection, demography, or inference.
    """
    if isinstance(labels, (str, bytes)) or type(seed) is not int:
        raise ValueError("expected a collection of labels and an integer seed")
    labels = list(islice(labels, MAX_TAXA + 1))
    _check_labels(labels)
    labels.sort()
    scale = _scale(len(labels), effective_size, ploidy)
    rng = random.Random(seed)
    active = list(range(len(labels)))
    nodes = [{"id": f"n{i}", "type": "sample", "label": label}
             for i, label in enumerate(labels)]
    ages = dict.fromkeys(active, 0.0)
    edges, events = [], []
    time = 0.0
    while len(active) > 1:
        k = len(active)
        waiting = rng.expovariate(math.comb(k, 2) / scale)
        time += waiting
        a, b = sorted(rng.sample(active, 2))
        parent = _append_tree_join(nodes, edges, (a, b), (time - ages[a], time - ages[b]),
                                   predicate="simulated_parent", kind="simulated_internal")
        ages[parent] = time
        events.append({"lineages": k, "children": [f"n{a}", f"n{b}"], "ancestor": f"n{parent}",
                       "waiting_generations": waiting, "age_generations": time})
        active = [i for i in active if i not in (a, b)] + [parent]

    tree = {"schema": "simulated-genealogy/1", "evidence": "simulated",
            "method": "kingman-coalescent", "rooted": True,
            "representation_root": f"n{active[0]}", "branch_length_unit": "generations",
            "nodes": nodes, "edges": edges, "negative_branch_lengths": 0}
    return {"schema": "kingman-coalescent/1", "evidence": "simulated",
            "sample_count": len(labels), "effective_size": effective_size,
            "ploidy": ploidy, "seed": seed, "tmrca_generations": time,
            "total_branch_generations": math.fsum(edge["length"] for edge in edges),
            "events": events, "tree": tree}

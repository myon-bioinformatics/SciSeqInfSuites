"""Kingman coalescent reference values and specialist genealogy transitions."""
import math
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


def simulate_kingman(labels, *, effective_size, jump_events, ploidy=2, seed=0):
    """One seeded genealogy from the neutral constant-size Kingman model.

    Pass FFSS's canonical jump_events. SSIS declares the biological merger
    hazard and uniform lineage-pair transition; FFSS owns time, RNG and budget.
    The tree reuses the flat exchange record; event ages/settings are separate.
    No mutation, recombination, selection, demography, or inference.
    """
    if isinstance(labels, (str, bytes)) or type(seed) is not int:
        raise ValueError("expected a collection of labels and an integer seed")
    labels = list(islice(labels, MAX_TAXA + 1))
    _check_labels(labels)
    labels.sort()
    scale = _scale(len(labels), effective_size, ploidy)
    initial = list(range(len(labels)))
    nodes = [{"id": f"n{i}", "type": "sample", "label": label}
             for i, label in enumerate(labels)]
    ages = dict.fromkeys(initial, 0.0)
    edges = []

    def rates(active):
        k = len(active)
        return {"coalescence": math.comb(k, 2) / scale} if k > 1 else {}

    def transition(active, channel, rng, time):
        a, b = sorted(rng.sample(active, 2))
        parent = _append_tree_join(nodes, edges, (a, b), (time - ages[a], time - ages[b]),
                                   predicate="simulated_parent", kind="simulated_internal")
        ages[parent] = time
        payload = {"lineages": len(active), "children": [f"n{a}", f"n{b}"],
                   "ancestor": f"n{parent}"}
        return [i for i in active if i not in (a, b)] + [parent], payload

    events = [{**row["payload"], "waiting_generations": row["waiting"],
               "age_generations": row["time"]}
              for row in jump_events(initial, rates, transition, seed=seed,
                                     max_events=len(labels) - 1)]
    if len(events) != len(labels) - 1:
        raise ValueError("incomplete coalescent event stream")
    tree = {"schema": "simulated-genealogy/1", "evidence": "simulated",
            "method": "kingman-coalescent", "rooted": True,
            "representation_root": events[-1]["ancestor"], "branch_length_unit": "generations",
            "nodes": nodes, "edges": edges, "negative_branch_lengths": 0}
    return {"schema": "kingman-coalescent/1", "evidence": "simulated",
            "sample_count": len(labels), "effective_size": effective_size,
            "ploidy": ploidy, "seed": seed, "tmrca_generations": events[-1]["age_generations"],
            "total_branch_generations": math.fsum(edge["length"] for edge in edges),
            "events": events, "tree": tree}

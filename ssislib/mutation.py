"""Finite-site JC69 mutations conditional on explicit interval genealogies."""
from bisect import bisect_right
from collections import defaultdict
import math

from ssislib.comparison import _alphabet_tables
from ssislib.recombination import local_genealogies

MAX_MUTATIONS = 2048
MAX_SITE_NODE_WORK = 2_000_000


def simulate_jc69_mutations(arg, root_sequence, *, mutation_rate, graph_factory,
                            rooted_tree, jump_events, seed=0, max_mutations=MAX_MUTATIONS):
    """Simulate substitutions on local trees, with caller-provided MRCA bases.

    The canonical DNA root_sequence specifies the starting bases at each
    interval's own MRCA, not necessarily a single historical ancestor.
    Each branch-site has total substitution hazard mutation_rate per generation;
    each of the other three bases is equally likely. FFSS samples a Poisson
    process on concatenated branch-site exposure, not chronological genome time.
    Its final overshoot is a stop receipt, not a mutation. SSIS maps points to
    branches/sites and transmits bases from older to younger nodes. Recurrent
    and reverse substitutions are retained. No indels or sequence inference.
    """
    alphabet = sorted(_alphabet_tables("dna")[0])
    if (type(seed) is not int or type(max_mutations) is not int
            or not 0 <= max_mutations <= MAX_MUTATIONS):
        raise ValueError("invalid seed or mutation budget")
    if type(mutation_rate) not in (int, float) or not 0 <= mutation_rate <= 1:
        raise ValueError("mutation hazard must be finite in [0,1]")
    if (type(root_sequence) is not str or not root_sequence
            or len(root_sequence) != arg.get("genome_length")
            or len(root_sequence) > MAX_SITE_NODE_WORK
            or not set(root_sequence) <= set(alphabet)):
        raise ValueError("root_sequence must contain one canonical DNA base per coordinate")
    intervals = local_genealogies(arg, graph_factory=graph_factory,
                                  rooted_tree=rooted_tree)["intervals"]
    if sum((r["right"] - r["left"]) * len(r["tree"]["nodes"])
           for r in intervals) > MAX_SITE_NODE_WORK:
        raise ValueError("mutation site-node budget exceeded")
    ages = {n["id"]: n["age_generations"] for n in arg["nodes"]}
    segments, ends = [], []
    exposure = 0.0
    for index, row in enumerate(intervals):
        width = row["right"] - row["left"]
        for edge in row["tree"]["edges"]:
            end = exposure + width * edge["length"]
            if not math.isfinite(end) or end <= exposure:
                raise ValueError("branch-site exposure cannot advance finitely")
            segments.append((index, edge, exposure))
            ends.append(end)
            exposure = end

    by_branch = defaultdict(list)
    count = 0
    if mutation_rate:
        def rates(active):
            return {"substitution": mutation_rate} if active else {}

        def transition(active, channel, rng, time):
            if time >= exposure:
                return False, None
            index = bisect_right(ends, time)
            interval, edge, start = segments[index]
            row = intervals[interval]
            parent_age, child_age = ages[edge["target"]], ages[edge["source"]]
            fraction = (time - start) / (ends[index] - start)
            age = max(child_age, parent_age - fraction * edge["length"])
            event = {"position": rng.randrange(row["left"], row["right"]),
                     "source": edge["source"], "target": edge["target"],
                     "age_generations": age, "alternative_rank": rng.randrange(3)}
            return True, (interval, event)

        stopped = False
        for receipt in jump_events(True, rates, transition, seed=seed,
                                   max_events=max_mutations + 1):
            payload = receipt["payload"]
            if stopped:
                raise ValueError("event after mutation stop receipt")
            if payload is None:
                stopped = True
                continue
            count += 1
            if count > max_mutations:
                raise ValueError("mutation budget exceeded")
            interval, event = payload
            by_branch[interval, event["source"]].append(event)
        if not stopped:
            raise ValueError("incomplete mutation event stream")

    samples, mutations = defaultdict(list), []
    for index, row in enumerate(intervals):
        tree, left, right = row["tree"], row["left"], row["right"]
        root = tree["representation_root"]
        parents = {e["source"]: e["target"] for e in tree["edges"]}
        bases = {root: root_sequence[left:right]}
        # Parent ages strictly exceed child ages in the already validated
        # interval table. This is chronological transmission, not new DFS.
        for node in sorted(tree["nodes"], key=lambda n: (-ages[n["id"]], n["id"])):
            nid = node["id"]
            if nid != root:
                inherited = bases[parents[nid]]
                changes = by_branch.get((index, nid), ())
                if changes:
                    letters = list(inherited)
                    for event in changes:
                        offset = event["position"] - left
                        before = letters[offset]
                        after = [base for base in alphabet if base != before][event["alternative_rank"]]
                        letters[offset] = after
                        mutations.append({k: v for k, v in event.items() if k != "alternative_rank"}
                                         | {"ancestral_base": before, "derived_base": after})
                    inherited = "".join(letters)
                bases[nid] = inherited
            if node["label"] is not None:
                samples[node["label"]].append(bases[nid])
    if len(mutations) != count:
        raise ValueError("unapplied mutation events")
    return {"schema": "jc69-mutations/1", "evidence": "simulated",
            "ancestry_evidence": arg["evidence"], "coordinate_convention": "0-based-site",
            "seed": seed, "mutation_rate": mutation_rate, "root_sequence": root_sequence,
            "branch_site_generations": exposure, "expected_mutation_count": mutation_rate * exposure,
            "mutation_count": count, "mutations": mutations,
            "sample_sequences": {label: "".join(parts) for label, parts in sorted(samples.items())}}

"""Ancestral nucleotide-state estimation on an explicitly rooted tree.

The caller supplies ONTO's Graph and dependency_order. SSIS owns only the
biological character-state model and dynamic program, not graph traversal.
"""
import math

from ssislib.comparison import _alphabet_tables, _candidate_set, _validate
from ssislib.phylogeny import MAX_TAXA, _alignment_rows

MAX_STATE_EVALUATIONS = 8_000_000


def _lineage_order(graph, root, predicate, dependency_order):
    """Validate the declared rooted lineage hypothesis, with ONTO ordering."""
    if not isinstance(predicate, str) or not predicate or predicate == "inferred_branch":
        raise ValueError("select an explicit rooted ancestry predicate")
    graph.validate()
    if root not in graph.nodes or not 3 <= len(graph.nodes) <= 2 * MAX_TAXA - 1:
        raise ValueError("expected a declared root and bounded tree")
    children = {}
    for node in graph.nodes:
        parents = graph.out(node, predicate)
        if len(parents) != (0 if node == root else 1):
            raise ValueError("each nonroot must have exactly one selected parent")
        children[node] = graph.inc(node, predicate)
    return children, dependency_order(children)


def ancestral_parsimony(graph, records, *, root, predicate, dependency_order, alphabet="dna"):
    """Equal-cost Sankoff parsimony; all globally optimal states per ancestor.

    records maps each leaf ID to one aligned DNA/RNA sequence. The selected
    child -> parent relation is an explicit rooted tree hypothesis, not a
    biological observation. Use ONTO's canonical dependency_order callable.
    IUPAC symbols constrain possible bases; gaps mean unknown, not deletion
    events. Branch lengths and probabilities are deliberately not used.
    """
    if alphabet not in ("dna", "rna"):
        raise ValueError("ancestral states require DNA or RNA")
    children, order = _lineage_order(graph, root, predicate, dependency_order)
    leaves = {node for node in order if not children[node]}
    rows = _alignment_rows(records, aligned=True, alphabet=alphabet)
    if set(rows) != leaves:
        raise ValueError("records must match the selected tree leaves exactly")
    width = len(next(iter(rows.values())))
    if not width or any(len(seq) != width for seq in rows.values()):
        raise ValueError("expected nonempty equal-length aligned sequences")
    canonical, ambiguous = _alphabet_tables(alphabet)
    for node, seq in rows.items():
        _validate(seq, alphabet, node)
    states = sorted(canonical)
    indices = range(len(states))
    if width * len(order) * len(states)**2 > MAX_STATE_EVALUATIONS:
        raise ValueError("ancestral-state evaluation exceeds the reference budget")

    ancestors = {node: [] for node in order if children[node]}
    scores = []
    unobserved = 0
    for pos in range(width):
        costs = {}
        known = False
        for node in order:
            if node in leaves:
                symbol = rows[node][pos]
                allowed = canonical if symbol == "-" else _candidate_set(symbol, canonical, ambiguous)
                known |= allowed != canonical
                costs[node] = tuple(0 if base in allowed else math.inf for base in states)
            else:
                costs[node] = tuple(
                    sum(min(costs[child][j] + (i != j) for j in indices)
                        for child in children[node]) for i in indices)
        unobserved += not known
        best = min(costs[root])
        scores.append(int(best))
        optimal = {root: {i for i in indices if costs[root][i] == best}}
        # Propagate feasible optimal states downward. A local optimum alone
        # does not imply that a state belongs to a globally optimal assignment.
        for node in reversed(order):
            possible = optimal[node]
            if not children[node]:
                continue
            ancestors[node].append("".join(states[i] for i in sorted(possible)))
            for child in children[node]:
                feasible = set()
                for i in possible:
                    values = [costs[child][j] + (i != j) for j in indices]
                    minimum = min(values)
                    feasible.update(j for j in indices if values[j] == minimum)
                optimal[child] = feasible

    return {"schema": "ancestral-parsimony/1", "evidence": "inferred",
            "method": "equal-cost-sankoff", "alphabet": alphabet,
            "root": root, "predicate": predicate,
            "coordinate_convention": "1-based-inclusive", "sites": width,
            "unobserved_sites": unobserved, "leaf_count": len(leaves),
            "minimum_changes": sum(scores), "minimum_changes_by_site": scores,
            "ancestor_states": ancestors}

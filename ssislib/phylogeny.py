"""Small, deterministic distance-based phylogeny (no evolutionary clock fitting).

Observed p-distances come from SSIS aligned comparison. UPGMA assumes an
ultrametric model; NJ is unrooted. Internal vertices and branches are inferred,
not observed genealogy. No sequence reconstruction or biological dating.
"""
from collections.abc import Mapping
from itertools import combinations
import math
import re

from ssislib.alignment import align_records
from ssislib.comparison import compare_aligned, _normalize

MAX_TAXA = 256
MAX_PAIR_COLUMNS = 8_000_000


def _check_labels(labels):
    if not 2 <= len(labels) <= MAX_TAXA:
        raise ValueError(f"expected 2..{MAX_TAXA} taxa")
    if any(not isinstance(label, str) or not label or not label.isprintable()
           for label in labels):
        raise ValueError("taxon labels must be nonempty printable strings")
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate taxon label")


def distance_matrix(records, *, aligned, alphabet="dna", gap_policy="exclude",
                    ambiguity_policy="exclude"):
    """Symmetric literal p-distances and actual compared column counts.

    Explicit aligned=True preserves supplied columns; aligned=False uses the
    existing nucleotide aligner once for the whole input, never per pair.
    Distances with zero compared sites are undefined and rejected, not zero.
    """
    if type(aligned) is not bool:
        raise ValueError("aligned must be explicitly True or False")
    rows = {}
    for label, sequence in (records.items() if isinstance(records, Mapping) else records):
        if not isinstance(label, str) or not label or not label.isprintable():
            raise ValueError("taxon labels must be nonempty printable strings")
        if label in rows:
            raise ValueError("duplicate taxon label")
        if not isinstance(sequence, str):
            raise ValueError("sequence must be text")
        rows[label] = sequence
        if len(rows) > MAX_TAXA:
            raise ValueError("too many taxa")
    _check_labels(list(rows))
    if not aligned:
        if alphabet not in ("dna", "rna"):
            raise ValueError("unaligned input requires dna or rna")
        rows = align_records(rows.items())
    else:
        rows = {label: _normalize(sequence) for label, sequence in rows.items()}
    labels = sorted(rows)
    n = len(labels)
    if max(map(len, rows.values())) * n * (n + 1) // 2 > MAX_PAIR_COLUMNS:
        raise ValueError("pairwise comparison exceeds 8 million columns")
    distances = [[0.0] * n for _ in labels]
    compared = [[0] * n for _ in labels]
    for i, left in enumerate(labels):
        for j in range(i, n):
            right = labels[j]
            result = compare_aligned(rows[left], rows[right], alphabet=alphabet,
                                     gap_policy=gap_policy, ambiguity_policy=ambiguity_policy)
            counts = result["counts"]
            count = counts["compared_positions"]
            if not count:
                raise ValueError(f"no comparable positions: {left!r}, {right!r}")
            distances[i][j] = distances[j][i] = counts["mismatches"] / count
            compared[i][j] = compared[j][i] = count
    return {"schema": "sequence-distance-matrix/1", "evidence": "aligned-comparison",
            "metric": "literal-p-distance", "alignment": "provided" if aligned else "estimated",
            "alphabet": alphabet, "gap_policy": gap_policy, "ambiguity_policy": ambiguity_policy,
            "labels": labels, "aligned_records": {label: rows[label] for label in labels},
            "distances": distances, "compared_positions": compared}


def _matrix(matrix):
    labels, rows = list(matrix["labels"]), matrix["distances"]
    _check_labels(labels)
    n = len(labels)
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError("distance matrix must be square")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            if (type(value) not in (int, float) or not 0 <= value <= 1
                    or value != rows[j][i] or (i == j and value != 0)):
                raise ValueError("expected symmetric finite p-distances in [0,1] with zero diagonal")
    return labels, {(i, j): float(rows[i][j]) for i, j in combinations(range(n), 2)}


def upgma(matrix):
    """Rooted, size-weighted average-linkage tree from a p-distance matrix."""
    return _reconstruct(matrix, rooted=True)


def neighbor_joining(matrix):
    """Unrooted NJ tree; negative inferred branch lengths are retained."""
    return _reconstruct(matrix, rooted=False)


def _reconstruct(matrix, *, rooted):
    labels, distances = _matrix(matrix)
    active = list(range(len(labels)))
    nodes = [{"id": f"n{i}", "type": "sequence", "label": label}
             for i, label in enumerate(labels)]
    edges = []
    sizes = dict.fromkeys(active, 1)
    heights = dict.fromkeys(active, 0.0)
    predicate = "inferred_parent" if rooted else "inferred_branch"

    def distance(i, j):
        return distances[min(i, j), max(i, j)]

    def join(children, lengths):
        index = len(nodes)
        nodes.append({"id": f"n{index}", "type": "inferred_internal", "label": None})
        for child, length in zip(children, lengths, strict=True):
            edges.append({"source": f"n{child}", "target": f"n{index}",
                          "predicate": predicate, "length": 0.0 if length == 0 else length})
        return index

    while len(active) > (1 if rooted else 3):
        m = len(active)
        if rooted:
            a, b = min(combinations(active, 2), key=lambda pair: distance(*pair))
            height = distance(a, b) / 2
            merged = join((a, b), (height - heights[a], height - heights[b]))
            sizes[merged] = sizes[a] + sizes[b]
            heights[merged] = height
        else:
            totals = {i: math.fsum(distance(i, j) for j in active if i != j)
                      for i in active}
            a, b = min(combinations(active, 2),
                       key=lambda pair: (m - 2) * distance(*pair) - totals[pair[0]] - totals[pair[1]])
            limb_a = (distance(a, b) + (totals[a] - totals[b]) / (m - 2)) / 2
            merged = join((a, b), (limb_a, distance(a, b) - limb_a))
        remaining = [i for i in active if i not in (a, b)]
        for i in remaining:
            if rooted:
                updated = (sizes[a] * distance(a, i) + sizes[b] * distance(b, i)) / sizes[merged]
            else:
                updated = (distance(a, i) + distance(b, i) - distance(a, b)) / 2
            distances[i, merged] = updated
        for i in active:
            if i != a:
                distances.pop((min(i, a), max(i, a)), None)
            if i != b:
                distances.pop((min(i, b), max(i, b)), None)
        active = remaining + [merged]

    if rooted:
        root = active[0]
    elif len(active) == 2:
        a, b = active
        root = join(active, (distance(a, b) / 2,) * 2)
    else:
        a, b, c = active
        ab, ac, bc = distance(a, b), distance(a, c), distance(b, c)
        root = join(active, ((ab + ac - bc) / 2, (ab + bc - ac) / 2, (ac + bc - ab) / 2))
    return {"schema": "distance-phylogeny/1", "evidence": "inferred",
            "method": "upgma" if rooted else "neighbor-joining",
            "rooted": rooted, "representation_root": f"n{root}",
            "branch_length_unit": "p-distance", "nodes": nodes, "edges": edges,
            "negative_branch_lengths": sum(edge["length"] < 0 for edge in edges)}


def to_newick(tree):
    """Serialize a reconstruction result. NJ's display root is not ancestry.

    Labels containing Newick delimiters, underscores or quotes are escaped.
    Rootedness remains in the result metadata; Newick alone is not evidence.
    """
    children = {node["id"]: [] for node in tree["nodes"]}
    labels = {node["id"]: node["label"] for node in tree["nodes"]}
    for edge in tree["edges"]:
        children[edge["target"]].append((edge["source"], edge["length"]))

    def render(node):
        label = labels[node]
        if label is not None:
            return label if re.fullmatch(r"[A-Za-z0-9.-]+", label) else "'" + label.replace("'", "''") + "'"
        return "(" + ",".join(f"{render(child)}:{length!r}" for child, length in children[node]) + ")"

    return render(tree["representation_root"]) + ";"

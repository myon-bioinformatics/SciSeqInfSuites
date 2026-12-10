"""Small, deterministic distance-based phylogeny (no evolutionary clock fitting).

Observed p-distances and modeled substitutions come from SSIS aligned comparison. UPGMA assumes an
ultrametric model; NJ is unrooted. Internal vertices and branches are inferred,
not observed genealogy. No sequence reconstruction or biological dating.
"""
from collections import Counter
from collections.abc import Mapping
from itertools import combinations, compress
import math
import re

from ssislib.alignment import align_records
from ssislib.comparison import compare_aligned, _normalize, _alphabet_tables, _validate
from ssislib.sequence_analysis import nucleotide_pairwise

MAX_TAXA = 256
MAX_PAIR_COLUMNS = 8_000_000
DISTANCE_MODELS = ("literal-p-distance", "jukes-cantor-69", "kimura-2-parameter")


def _check_labels(labels):
    if not 2 <= len(labels) <= MAX_TAXA:
        raise ValueError(f"expected 2..{MAX_TAXA} taxa")
    if any(not isinstance(label, str) or not label or not label.isprintable()
           for label in labels):
        raise ValueError("taxon labels must be nonempty printable strings")
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate taxon label")


def _alignment_rows(records, *, aligned, alphabet):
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
    return dict(sorted(rows.items()))


def _model_distance(result, model):
    counts = result["counts"]
    n = counts["compared_positions"]
    p = counts["mismatches"] / n
    if model == "literal-p-distance":
        return p
    if model == "jukes-cantor-69":
        if 4 * counts["mismatches"] >= 3 * n:
            raise ValueError("JC69 distance undefined at or beyond saturation (p >= 0.75)")
        return -0.75 * math.log1p(-4 * p / 3) if p else 0.0
    ti = result["substitutions"]["transitions"]
    tv = result["substitutions"]["transversions"]
    if 2 * ti + tv >= n or 2 * tv >= n:
        raise ValueError("K80 distance undefined at or beyond saturation")
    return (-0.5 * math.log1p(-(2 * ti + tv) / n)
            -0.25 * math.log1p(-2 * tv / n)) if ti or tv else 0.0


def distance_matrix(records, *, aligned, alphabet="dna", gap_policy="exclude",
                    ambiguity_policy="exclude", model="literal-p-distance"):
    """Observed literal p-distances or JC69/K80 substitution estimates.

    Corrected nucleotide models exclude gaps and ambiguous sites pairwise.
    Saturation and zero comparable sites are errors, not fabricated distances.
    Explicit aligned=False uses the existing nucleotide aligner once.
    """
    if model not in DISTANCE_MODELS:
        raise ValueError("unknown distance model")
    corrected = model != "literal-p-distance"
    if corrected and (alphabet not in ("dna", "rna") or gap_policy != "exclude"
                      or ambiguity_policy != "exclude"):
        raise ValueError("corrected distances require DNA/RNA with gap and ambiguity exclusion")
    rows = _alignment_rows(records, aligned=aligned, alphabet=alphabet)
    labels = list(rows)
    n = len(labels)
    if max(map(len, rows.values())) * n * (n + 1) // 2 > MAX_PAIR_COLUMNS:
        raise ValueError("pairwise comparison exceeds 8 million columns")
    distances = [[0.0] * n for _ in labels]
    compared = [[0] * n for _ in labels]
    observed = [[0.0] * n for _ in labels] if corrected else None
    compare = nucleotide_pairwise if model == "kimura-2-parameter" else compare_aligned
    for i, left in enumerate(labels):
        for j in range(i, n):
            right = labels[j]
            result = compare(rows[left], rows[right], alphabet=alphabet,
                                     gap_policy=gap_policy, ambiguity_policy=ambiguity_policy)
            counts = result["counts"]
            count = counts["compared_positions"]
            if not count:
                raise ValueError(f"no comparable positions: {left!r}, {right!r}")
            try:
                value = _model_distance(result, model)
            except ValueError as exc:
                raise ValueError(f"{left!r}, {right!r}: {exc}") from exc
            distances[i][j] = distances[j][i] = value
            if observed is not None:
                observed[i][j] = observed[j][i] = counts["mismatches"] / count
            compared[i][j] = compared[j][i] = count
    document = {"schema": "sequence-distance-matrix/1",
                "evidence": "model-estimate" if corrected else "aligned-comparison",
                "metric": model, "alignment": "provided" if aligned else "estimated",
                "alphabet": alphabet, "gap_policy": gap_policy, "ambiguity_policy": ambiguity_policy,
                "labels": labels, "aligned_records": rows,
                "distances": distances, "compared_positions": compared}
    if observed is not None:
        document["observed_p_distances"] = observed
    return document


def population_diversity(records, *, alphabet="dna"):
    """One phased haploid sample per record; complete-case aligned nucleotide sites.

    Descriptive diversity and Tajima's D, not a test of selection by itself.
    Excluded columns are shared across all samples; no imputation or phasing.
    """
    if alphabet not in ("dna", "rna"):
        raise ValueError("population diversity requires DNA or RNA")
    rows = _alignment_rows(records, aligned=True, alphabet=alphabet)
    n = len(rows)
    width = len(next(iter(rows.values())))
    if not width or any(len(seq) != width for seq in rows.values()):
        raise ValueError("expected nonempty equal-length aligned samples")
    if n * width > MAX_PAIR_COLUMNS:
        raise ValueError("population alignment exceeds 8 million symbols")
    canonical, _ = _alphabet_tables(alphabet)
    for label, sequence in rows.items():
        _validate(sequence, alphabet, label)
    mask = bytearray()
    segregating = mismatch_pairs = 0
    pairs = n * (n - 1) // 2
    for column in zip(*rows.values(), strict=True):
        counts = Counter(column)
        include = counts.keys() <= canonical
        mask.append(include)
        if include:
            segregating += len(counts) > 1
            mismatch_pairs += pairs - sum(k * (k - 1) // 2 for k in counts.values())
    sites = sum(mask)
    if not sites:
        raise ValueError("no complete canonical alignment columns")
    haplotypes = {}
    for label, sequence in rows.items():
        haplotypes.setdefault("".join(compress(sequence, mask)), []).append(label)
    mean_differences = mismatch_pairs / pairs
    a1 = math.fsum(1 / i for i in range(1, n))
    a2 = math.fsum(1 / i**2 for i in range(1, n))
    theta = segregating / a1
    tajima = None
    if n >= 4 and segregating:
        b1 = (n + 1) / (3 * (n - 1))
        b2 = 2 * (n*n + n + 3) / (9 * n * (n - 1))
        e1 = (b1 - 1 / a1) / a1
        e2 = (b2 - (n + 2) / (a1*n) + a2 / a1**2) / (a1**2 + a2)
        variance = e1 * segregating + e2 * segregating * (segregating - 1)
        if variance > 0:
            tajima = (mean_differences - theta) / math.sqrt(variance)
    return {"schema": "population-diversity/1", "evidence": "sample-statistics",
            "alphabet": alphabet, "site_policy": "complete-canonical-columns", "samples": n,
            "aligned_sites": width, "compared_sites": sites, "excluded_sites": width - sites,
            "segregating_sites": segregating, "mean_pairwise_differences": mean_differences,
            "nucleotide_diversity": mean_differences / sites, "watterson_theta_per_site": theta / sites,
            "tajimas_d": tajima,
            "haplotype_diversity": 1 - sum(len(ids) * (len(ids) - 1) // 2
                                           for ids in haplotypes.values()) / pairs,
            "haplotypes": [{"sequence": seq, "samples": ids, "count": len(ids)}
                           for seq, ids in sorted(haplotypes.items())]}


def _matrix(matrix):
    labels, rows = list(matrix["labels"]), matrix["distances"]
    _check_labels(labels)
    n = len(labels)
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError("distance matrix must be square")
    model = matrix.get("metric", "literal-p-distance")
    if model not in DISTANCE_MODELS:
        raise ValueError("unknown distance model")
    # The finite corrected estimates obtained from the bounded site counts
    # cannot exceed log(3 * MAX_PAIR_COLUMNS); retain the same input bound
    # for manually supplied model matrices, avoiding numerical overflow.
    upper = 1 if model == "literal-p-distance" else math.log(3 * MAX_PAIR_COLUMNS)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            if (type(value) not in (int, float) or not 0 <= value <= upper
                    or value != rows[j][i] or (i == j and value != 0)):
                raise ValueError("expected symmetric finite model distances within bounds with zero diagonal")
    return labels, {(i, j): float(rows[i][j]) for i, j in combinations(range(n), 2)}


def upgma(matrix):
    """Rooted, size-weighted average-linkage tree from a sequence distance matrix."""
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
    method = "upgma" if rooted else "neighbor-joining"
    model = matrix.get("metric", "literal-p-distance")
    corrected = model != "literal-p-distance"
    return {"schema": "distance-phylogeny/1", "evidence": "inferred",
            "method": method + ":" + model if corrected else method,
            "rooted": rooted, "representation_root": f"n{root}",
            "branch_length_unit": "substitutions/site" if corrected else "p-distance",
            "nodes": nodes, "edges": edges,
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

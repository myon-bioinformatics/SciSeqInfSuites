"""Small, deterministic distance-based phylogeny (no evolutionary clock fitting).

Observed p-distances and modeled substitutions come from SSIS aligned comparison. UPGMA assumes an
ultrametric model; NJ is unrooted. Internal vertices and branches are inferred,
not observed genealogy. No sequence reconstruction or biological dating.
"""
from collections import Counter
from collections.abc import Mapping
from itertools import combinations, compress
import math
import random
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


def _canonical_alignment(records, alphabet):
    if alphabet not in ("dna", "rna"):
        raise ValueError("complete canonical alignment requires DNA or RNA")
    rows = _alignment_rows(records, aligned=True, alphabet=alphabet)
    n = len(rows)
    width = len(next(iter(rows.values())))
    if not width or any(len(seq) != width for seq in rows.values()):
        raise ValueError("expected nonempty equal-length aligned samples")
    if n * width > MAX_PAIR_COLUMNS:
        raise ValueError("alignment exceeds 8 million symbols")
    canonical, _ = _alphabet_tables(alphabet)
    for label, sequence in rows.items():
        _validate(sequence, alphabet, label)
    return rows, width, canonical


def _complete_columns(rows, canonical):
    for position, column in enumerate(zip(*rows.values(), strict=True)):
        if set(column) <= canonical:
            yield position, column


def population_diversity(records, *, alphabet="dna"):
    """One phased haploid sample per record; complete-case aligned nucleotide sites.

    Descriptive diversity and Tajima's D, not a test of selection by itself.
    Excluded columns are shared across all samples; no imputation or phasing.
    """
    rows, width, canonical = _canonical_alignment(records, alphabet)
    n = len(rows)
    mask = bytearray(width)
    segregating = mismatch_pairs = 0
    pairs = n * (n - 1) // 2
    for position, column in _complete_columns(rows, canonical):
        counts = Counter(column)
        mask[position] = 1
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


def _append_tree_join(nodes, edges, children, lengths, *, predicate, kind="inferred_internal"):
    """Append one internal vertex to the existing flat tree exchange record."""
    index = len(nodes)
    nodes.append({"id": f"n{index}", "type": kind, "label": None})
    for child, length in zip(children, lengths, strict=True):
        edges.append({"source": f"n{child}", "target": f"n{index}",
                      "predicate": predicate, "length": 0.0 if length == 0 else length})
    return index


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

    while len(active) > (1 if rooted else 3):
        m = len(active)
        if rooted:
            a, b = min(combinations(active, 2), key=lambda pair: distance(*pair))
            height = distance(a, b) / 2
            merged = _append_tree_join(nodes, edges, (a, b), (height - heights[a], height - heights[b]),
                                       predicate=predicate)
            sizes[merged] = sizes[a] + sizes[b]
            heights[merged] = height
        else:
            totals = {i: math.fsum(distance(i, j) for j in active if i != j)
                      for i in active}
            a, b = min(combinations(active, 2),
                       key=lambda pair: (m - 2) * distance(*pair) - totals[pair[0]] - totals[pair[1]])
            limb_a = (distance(a, b) + (totals[a] - totals[b]) / (m - 2)) / 2
            merged = _append_tree_join(nodes, edges, (a, b), (limb_a, distance(a, b) - limb_a),
                                       predicate=predicate)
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
        root = _append_tree_join(nodes, edges, active, (distance(a, b) / 2,) * 2, predicate=predicate)
    else:
        a, b, c = active
        ab, ac, bc = distance(a, b), distance(a, c), distance(b, c)
        root = _append_tree_join(nodes, edges, active,
                                 ((ab + ac - bc) / 2, (ab + bc - ac) / 2, (ac + bc - ab) / 2),
                                 predicate=predicate)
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


def _biallelic_sites(records, alphabet, *, minimum_samples):
    rows, width, canonical = _canonical_alignment(records, alphabet)
    n = len(rows)
    if n < minimum_samples:
        raise ValueError(f"at least {minimum_samples} phased haploid samples required")
    complete = multiallelic = 0
    sites = []
    for position, column in _complete_columns(rows, canonical):
        complete += 1
        alleles = sorted(set(column))
        if len(alleles) > 2:
            multiallelic += 1
        elif len(alleles) == 2:
            mask = sum(1 << i for i, base in enumerate(column) if base == alleles[0])
            sites.append((position + 1, alleles, mask))
            if len(sites) * (len(sites) - 1) // 2 > 250_000:
                raise ValueError("biallelic site-pair budget exceeded")
    if not complete:
        raise ValueError("no complete canonical alignment columns")
    metadata = {"alphabet": alphabet, "coordinate_convention": "1-based-inclusive-alignment",
                "sample_count": n, "aligned_sites": width, "complete_sites": complete,
                "missing_sites": width - complete, "multiallelic_sites": multiallelic,
                "biallelic_sites": len(sites), "tested_pairs": len(sites) * (len(sites) - 1) // 2}
    return metadata, sites


def _gamete_pairs(sites, n):
    all_samples = (1 << n) - 1
    for (i, a, left), (j, b, right) in combinations(sites, 2):
        not_left, not_right = all_samples ^ left, all_samples ^ right
        counts = [(left & right).bit_count(), (left & not_right).bit_count(),
                  (not_left & right).bit_count(), (not_left & not_right).bit_count()]
        yield {"positions": [i, j], "alleles": [a, b]}, counts


def four_gamete_test(records, *, alphabet="dna"):
    """Four-gamete incompatibilities among complete biallelic aligned sites.

    Each row is one phased haploid sample. Ignore missing and multiallelic
    columns rather than inventing alleles. Four observed gametes reject a
    nonrecombining infinite-sites model; recurrent mutation is an alternative.
    No breakpoint, recombination event count, or biological ancestry is inferred.
    """
    metadata, sites = _biallelic_sites(records, alphabet, minimum_samples=4)
    incompatible = [row for row, counts in _gamete_pairs(sites, metadata["sample_count"])
                    if all(counts)]
    return {"schema": "four-gamete-test/1", "evidence": "observed-site-incompatibility",
            **metadata, "incompatible_pairs": incompatible}


def linkage_disequilibrium(records, *, alphabet="dna"):
    """Sample D, signed D-prime and r-squared for complete biallelic site pairs.

    Alleles are in lexical order, with the first at each site defining D.
    Gamete counts are [00, 01, 10, 11] in that allele order. D and D-prime
    change sign when one site's coding is reversed; r-squared is invariant.
    Each row is a phased haploid sample. No phase estimation, significance
    test, population correction, or inference of recombination rate.
    """
    metadata, sites = _biallelic_sites(records, alphabet, minimum_samples=2)
    n = metadata["sample_count"]
    pairs = []
    for row, counts in _gamete_pairs(sites, n):
        n00, n01, n10, n11 = counts
        a, b = n00 + n01, n00 + n10
        # Exact integer numerator of D avoids cancellation and zero-sign errors.
        delta = n * n00 - a * b
        limit = (min(a * (n - b), (n - a) * b) if delta >= 0
                 else min(a * b, (n - a) * (n - b)))
        pairs.append({**row, "gamete_counts": counts, "D": delta / (n * n),
                      "D_prime": delta / limit,
                      "r_squared": delta**2 / (a * (n - a) * b * (n - b))})
    return {"schema": "linkage-disequilibrium/1", "evidence": "sample-statistics",
            **metadata, "gamete_count_order": ["00", "01", "10", "11"], "pairs": pairs}


def site_bootstrap(records, *, graph_factory, tree_partitions, method="upgma",
                   replicates=100, seed=0, alphabet="dna"):
    """Nonparametric complete-case alignment-column bootstrap using p-distance.

    Pass ONTO's Graph and tree_partitions. Resample the same column indices
    for every leaf, with replacement, and reconstruct each replicate with the
    existing method. Report support for reference clades (UPGMA) or unrooted
    splits (NJ), never rooted NJ clades. Deterministic reconstruction ties
    can inflate support; support is not a posterior probability or proof.
    """
    if type(replicates) is not int or not 1 <= replicates <= 1000 or type(seed) is not int:
        raise ValueError("replicates must be 1..1000 and seed an integer")
    methods = {"upgma": upgma, "neighbor-joining": neighbor_joining}
    if method not in methods:
        raise ValueError("unknown reconstruction method")
    rows, width, canonical = _canonical_alignment(records, alphabet)
    positions = [p for p, _ in _complete_columns(rows, canonical)]
    n, sites = len(rows), len(positions)
    if not sites:
        raise ValueError("no complete canonical alignment columns")
    if ((replicates + 1) * sites * n * (n + 1) // 2 > MAX_PAIR_COLUMNS
            or (replicates + 1) * n**3 > MAX_PAIR_COLUMNS):
        raise ValueError("bootstrap comparison or tree reconstruction budget exceeded")

    def infer(indices):
        sampled = {label: "".join(sequence[i] for i in indices) for label, sequence in rows.items()}
        tree = methods[method](distance_matrix(sampled, aligned=True, alphabet=alphabet))
        graph = graph_factory()
        ids = {node["id"]: ("leaf:" + node["label"] if node["label"] is not None
                             else "internal:" + node["id"]) for node in tree["nodes"]}
        for node in tree["nodes"]:
            graph.add(ids[node["id"]], node["type"])
        for edge in tree["edges"]:
            graph.link(ids[edge["source"]], edge["predicate"], ids[edge["target"]])
        root = ids[tree["representation_root"]] if tree["rooted"] else None
        result = tree_partitions(graph, root=root)
        if result["rooted"] != tree["rooted"] or result["leaves"] != ["leaf:" + label for label in rows]:
            raise ValueError("partition provider returned a different tree leaf set or rootedness")
        parts = {tuple(leaf.removeprefix("leaf:") for leaf in part) for part in result["partitions"]}
        return tree, parts

    reference, expected = infer(positions)
    rng = random.Random(seed)
    counts = Counter()
    for _ in range(replicates):
        _, partitions = infer([positions[rng.randrange(sites)] for _ in positions])
        counts.update(expected & partitions)
    return {"schema": "site-bootstrap/1", "evidence": "resampling-support",
            "method": method, "metric": "literal-p-distance", "alphabet": alphabet,
            "seed": seed, "replicates": replicates, "aligned_sites": width,
            "resampled_sites": sites, "excluded_sites": width - sites,
            "reference_tree": reference,
            "support": [{"partition": list(part), "replicates_present": counts[part],
                         "fraction": counts[part] / replicates}
                        for part in sorted(expected, key=lambda part: (len(part), part))]}

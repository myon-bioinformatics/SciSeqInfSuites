"""Duplication/loss reconciliation of rooted gene and species tree hypotheses."""
from collections.abc import Mapping
from itertools import product

from ssislib.ancestral import _lineage_order


def reconcile_gene_tree(gene_graph, species_graph, leaf_species, *, gene_root,
                        species_root, gene_predicate, species_predicate,
                        dependency_order, common_ancestors):
    """Reconcile binary rooted trees by the canonical ONTO lowest common ancestor.

    leaf_species maps every gene leaf to a species leaf, not an inferred match.
    Graphs use the specified child-to-parent predicates. LCA mapping assumes
    duplication/loss only; no horizontal transfer, incomplete lineage sorting,
    dating, sequence-based homology discovery, or support estimation.
    Losses are model counts on traversed species edges below the mapped gene
    root, not evidence of absence. The species tree is an explicit hypothesis.
    """
    gene_children, gene_order = _lineage_order(
        gene_graph, gene_root, gene_predicate, dependency_order)
    species_children, _ = _lineage_order(
        species_graph, species_root, species_predicate, dependency_order)
    for children in (gene_children, species_children):
        if any(len(kids) not in (0, 2) for kids in children.values()):
            raise ValueError("reconciliation requires fully resolved binary rooted trees")
    gene_leaves = {node for node, kids in gene_children.items() if not kids}
    species_leaves = {node for node, kids in species_children.items() if not kids}
    if not isinstance(leaf_species, Mapping) or set(leaf_species) != gene_leaves:
        raise ValueError("map every gene leaf exactly once to a species leaf")
    if any(not isinstance(value, str) or value not in species_leaves
           for value in leaf_species.values()):
        raise ValueError("gene leaves must map to declared species leaves")

    mapping = dict(sorted(leaf_species.items()))
    events, losses, pairs = [], [], []
    for node in gene_order:
        if node in gene_leaves:
            continue
        left, right = sorted(gene_children[node])
        a, b = mapping[left], mapping[right]
        result = common_ancestors(species_graph, [a, b], predicate=species_predicate)
        ancestor, = result["lowest_common_ancestors"]
        mapping[node] = ancestor
        duplication = ancestor in (a, b)
        event = "duplication" if duplication else "speciation"
        events.append({"gene_node": node, "species_node": ancestor, "event": event})
        for child in (left, right):
            distance = result["ancestor_distances"][mapping[child]][ancestor]
            losses.append({"gene_parent": node, "gene_child": child,
                           "species_edges": distance,
                           "inferred_losses": distance - (0 if duplication else 1)})

        def tips(child):
            # Reuse ONTO's traversal; relationship is determined by this gene LCA.
            return gene_leaves.intersection([child, *gene_graph.traverse(
                child, (gene_predicate,), direction="in")])

        for x, y in product(tips(left), tips(right)):
            first, second = sorted((x, y))
            pairs.append({"genes": [first, second], "gene_lca": node,
                          "relationship": "paralog" if duplication else "ortholog"})

    events.sort(key=lambda row: row["gene_node"])
    losses.sort(key=lambda row: (row["gene_parent"], row["gene_child"]))
    pairs.sort(key=lambda row: row["genes"])
    return {"schema": "gene-tree-reconciliation/1", "evidence": "inferred",
            "method": "binary-lca-duplication-loss", "gene_root": gene_root,
            "species_root": species_root, "mapped_gene_root": mapping[gene_root],
            "gene_predicate": gene_predicate, "species_predicate": species_predicate,
            "gene_to_species": mapping, "events": events, "edge_losses": losses,
            "duplications": sum(row["event"] == "duplication" for row in events),
            "speciations": sum(row["event"] == "speciation" for row in events),
            "inferred_losses": sum(row["inferred_losses"] for row in losses),
            "unrepresented_species": sorted(species_leaves - set(leaf_species.values())),
            "gene_pairs": pairs}

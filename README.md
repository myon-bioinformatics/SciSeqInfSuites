# SciSeqInfSuites (SSIS)

**Scientific Sequence Informatics Suites**

🌐 [GitHub Pages](https://myon-bioinformatics.github.io/SciSeqInfSuites/) · 🏠 [Portfolio](https://myon-bioinformatics.github.io/)

<p align="center">
  <img src="https://myon-bioinformatics.github.io/SciSeqInfSuites/icon.png" alt="SciSeqInfSuites icon" width="160" />
</p>

[Icon](https://myon-bioinformatics.github.io/SciSeqInfSuites/icon.png) · [Favicon](https://myon-bioinformatics.github.io/SciSeqInfSuites/favicon.png)
## Summary
![DNA_IMAGE](line_dna_short.webp)

- Narrowly, find sequences including nucleotide (or amino acid) spaces and output the results to CSV files.
- Broadly, you can find the specific sequences of front and back while ignoring the middle sequences.
- Language: Python (CI lanes: 3.12 runtime; 3.12, 3.15 development)
>__Note__ Bioinformatics tips are collected on the [repository Wiki](https://github.com/myon-bioinformatics/SciSeqInfSuites/wiki).

![GitHub license](https://img.shields.io/github/license/myon-bioinformatics/SciSeqInfSuites)
![GitHub last commit](https://img.shields.io/github/last-commit/myon-bioinformatics/SciSeqInfSuites)
[![CI](https://github.com/myon-bioinformatics/SciSeqInfSuites/actions/workflows/ci.yml/badge.svg)](https://github.com/myon-bioinformatics/SciSeqInfSuites/actions/workflows/ci.yml)

[![GitHub followers](https://img.shields.io/github/followers/myon-bioinformatics?style=social)](https://github.com/myon-bioinformatics)
[![Reddit User Karma](https://img.shields.io/reddit/user-karma/combined/myon_reddit?style=social)](https://www.reddit.com/user/myon_reddit/)
[![Twitter Follow](https://img.shields.io/twitter/follow/myonitbusiness?style=social)](https://twitter.com/myonitbusiness)



## Concept overview

![Sequence inputs and anchor pairs pass through matching and analysis tools to CSV or JSONL results and hit summaries.](docs/images/repository-concept.png)

Anchor sequences and gap constraints drive matching, with CSV/JSONL output and follow-on sequence summaries. Command-specific formats, supported inputs, and scientific limits are documented below.

### Challenges, roles, and outcomes

![Challenges, roles, and outcomes for sequence reading, anchor-gap matching, candidate analysis, and result summaries.](docs/images/repository-concept-v2.png)

Search multiple mRNAs for a similar or reverse-complementary region with one command.
Both orientations, local alignments, coordinates and short-query seed patterns are included by default.
[Transcript search examples](docs/roadmap-tools.md#transcript-region-search)

Inspect one RNA residue's sequence neighbours, consensus partner and mapped 3D contacts with
[`base-neighbors`](docs/roadmap-tools.md#rna-base-neighbours). Export an entire deposited model for [3D inspection and classification](docs/roadmap-tools.md#inspect-deposited-3d-coordinates).

To align unaligned DNA/RNA records, run `python -S ssis.py align transcripts.fa > aligned.sto`.
Use `--format fasta` for aligned FASTA. [Algorithm and Rfam accuracy results](docs/roadmap-tools.md#generate-an-alignment-from-unaligned-fasta).

To search an annotated Stockholm alignment, run
`python -S ssis.py annotated-match tests/fixtures/tRNA5.sto --left GUUC --right GA`.
Each hit includes its ungapped positions, alignment columns and consensus annotation.

To map a search hit or annotation onto an aligned second record, use the
[`project` CLI or `project_interval` HTTP/MCP tool](docs/roadmap-tools.md#project-a-search-hit-or-annotation-across-an-alignment).

Complementary view of sequence readers, matching/candidate tools, and result summaries. Formats and limits vary by command; the comparison tools use already-aligned sequences and do not perform alignment or infer homology.

## Layout

- Root: `ssis.py` is the sole supported CLI entry point, including MCP (`python -S ssis.py service stdio`) and HTTP (`python -S ssis.py service http`). Use `ssis.py match` for sequence searches. The historical chromosome-21 CSV records are preserved as regression fixtures under `tests/fixtures/`.
- `ssislib/`: the helper modules (`sequence_readers.py`, `sequence_service.py`, matchers, comparison, summaries, and the protein core `ssislib/protein_*.py`). Import them as `from ssislib.sequence_readers import ...`, `from ssislib.sequence_service import ...`, and `from ssislib.protein_features import ...`.
- `tests/`, `docs/`, `scripts/`, `examples/` and `vendor/` hold the rest.

### Renderer-independent spatial paths

`ssislib.spatial_paths.spatial_paths` is a standalone standard-library geometry
provider. It resolves named 2D/3D coordinates and relative offsets, then
returns point paths for lines, polylines, polygons, Bézier curves, and 2D
circles/ellipses in the original units. For example:

```python
from ssislib.spatial_paths import spatial_paths

geometry = spatial_paths(
    {"O": [0, 0], "A": [4, 0], "B": [4, 3]},
    [
        {"type": "polygon", "points": ["O", "A", "B"]},
        {"type": "bezier", "points": ["O", [1, 3], "B"], "steps": 16},
        {"type": "circle", "center": "A", "rx": 1},
    ],
)
# geometry["anchors"] and geometry["paths"] retain input order.
```

Polygon and ellipse closure is exact; curve step counts refer to segments
and include both endpoints. Coordinates are geometry, not pixels: adapters
such as DRAgoWing and ascii_artist own colors, labels, axes and rendering.
No Plotly, SVG, HTML, display or physics dependency is needed. Sampling a
defined curve does not interpolate missing observations or infer a
simulation trajectory.

### Migrating helper imports

The helper-module move is an intentional Python import-path change. Replace
`from sequence_readers import read_sequences` with
`from ssislib.sequence_readers import read_sequences`, replace
`import anchor_matcher` with `from ssislib import anchor_matcher`, and update
`sequence_service` and `protein` imports to `ssislib.sequence_service` and
`ssislib.protein_*`. Apply the same `ssislib.` prefix to other helper imports and
string-based mock/patch targets. There are no root-level compatibility aliases;
`ssis.py` remains at the repository root. Copy the `ssislib/` directory alongside
`ssis.py` when distributing the source runtime.

Previously pickled helper objects refer to the old module names and will not
load unchanged. Before upgrading, export trusted stored objects to an explicit
interchange format such as JSON and reconstruct them with the new API. New
pickles refer to `ssislib` and cannot be loaded by older checkouts. Only load
pickle data from trusted sources.

## Search, summarize and analyze

Runtime remains standard-library only. [Roadmap tools and contracts](docs/roadmap-tools.md)
cover the new CLI, limits, coordinate semantics and optional adapters.

```sh
python -S ssis.py match input.fa --left AC --right GT --min-gap 1 --jsonl
python -S ssis.py candidates input.fa --mode pairwise --seed 42 --limit 1000
python -S ssis.py summarize-hits hits.csv --gap-merge 10000 --top 10
python -S ssis.py compare a.fa b.fa --alphabet dna --window 21 --summary
python -S ssis.py nucleotide-features input.fa --alphabet dna --jsonl
python -S ssis.py translate input.fa --frame 0 --strand + --jsonl
python -S ssis.py rna-fold input.fa --jsonl
```

To inspect the strongest hit counts first, add `--top 10` to `match` and omit
`--jsonl`. Each result links back to its record, pattern and first match span.
[Optional Jev review and ranking rules](docs/roadmap-tools.md#search-priority).

Also available: JSON pattern packs; JSON/JSONL and GenBank ORIGIN readers;
FASTA/FASTQ/text chunk search; poly-A/TSD/SNP/STR clues; pH charge/pI;
preprocessing with receipts and MEGA export; NCBI acquisition; PDB/mmCIF
geometry; bounded HTTP/MCP adapters and an optional Jev routing boundary.
External services, scientific model quality and Docker deployment need their
own operational validation. FASTA↔TSV conversion remains out of scope.

## Independent shallow-water reference

`ssislib.shallow_water_reference` owns the Ritter dry-bed depth and signed
isoline-speed reference transferred from FFSS. Its scientific assumptions,
units and acceptance checks are documented in
[the shallow-water reference](docs/shallow-water-reference.md).
FFSS retains its flow engine, experiment measurements and model-limit checks.

## Scientific waveform sampling

`ssislib.wave.sample_wave(components, sample_rate_hz=..., samples=..., offset=0)` generates a bounded numerical sinusoidal superposition. Each component declares `frequency_hz`, `amplitude`, and optional `phase_rad`. Samples start at time zero and use `t = n / sample_rate_hz`; frequencies must be nonnegative and strictly below Nyquist. No plotting, audio playback, animation, or physical propagation model is implied.

```sh
python -S ssis.py wave --sample-rate 100 --samples 100 --component 3 0.5 0 --component 7 1.5 0.2 --offset 0.3
```

`--sample-rate` is in Hz; each `--component` gives frequency (Hz), amplitude and phase (rad).

The JSON `ssis-wave/1` contains explicit time coordinates, amplitudes, input components and sampling parameters. Limits: 32 components, 100,000 samples and 1,000,000 component evaluations. Floating-point results are deterministic for the same runtime; use tolerance-based numerical comparisons across runtimes.

## Closed-form samples

`ssislib.closed_form_samples.sample_closed_form(name, start=..., stop=..., steps=..., parameters=...)` evaluates one catalogued scalar closed form on an inclusive grid. `steps` is the interval count, so the result has `steps + 1` points. Each ordinate is the owning reference function at that abscissa. The catalog currently names `first_order_relaxation`, `newton_cooling_temperature`, `circular_orbit_speed` and `escape_speed`. Drawing stays with the caller.

## Collision and multi-bounce reflection primitives

`ssislib.collision_primitives` provides stdlib-only, arbitrary-dimension impulse-momentum reflection, two-body oblique collisions, cancellation-free continuous time-of-impact (`toi_sphere_hyperplane`, `toi_moving_spheres`, `toi_sphere_segment`, `toi_sphere_cavity`), geometry builders (`box_walls`, `polygon_segments`), and the event-driven `trace_bounces` multi-bounce trajectory solver.

```python
from ssislib.collision_primitives import box_walls, trace_bounces
import dragowing

pit = trace_bounces(
    (2.0, 1.0), (1.5, 2.5),
    box_walls((0.0, 0.0), (6.0, 6.0), open_faces=("+y",)),
    radius=0.2, restitution=0.9, max_bounces=8,
)
spec = dragowing.spatial_figure(
    {f"B{i}": ev["position"] for i, ev in enumerate(pit["events"])},
    [{"type": "polyline", "points": pit["waypoints"], "name": "trajectory"}],
)
```

Boundaries are treated as rigid, frictionless, spin-free surfaces moving along uniform-velocity piecewise-linear segments between exact impact instants without external gravity.

In `trace_bounces`, a moving plane or sphere can strike a stationary particle. A grazing contact with no impulse uses no bounce. Simultaneous impacts with perpendicular normals share one waypoint and count once per normal, including at `max_time`. If the remaining `max_bounces` budget cannot fit the whole group, the trace stops at the preceding waypoint.

Each rigid-boundary result and trace event reports `external_work` (signed impulse dot boundary velocity), `dissipated_energy` (nonnegative), `kinetic_energy_before`, `kinetic_energy_after`, `boundary_velocity`, and the signed `energy_balance_residual = K_after - K_before - external_work + dissipated_energy`, all energies in joules for SI inputs. A stationary boundary has zero work; a retreating boundary can absorb energy (negative work). The trace reports `total_external_work`, `total_dissipated_energy`, and the independent endpoint residual `K_final - K_initial - total_external_work + total_dissipated_energy`. Zero events give zero work and dissipation. Same-time events retain their individual pre/post energies in event order; do not zip them with unique waypoint times or deduplicate event times.

For Rich Markdown, use the existing DRAgoWing `multi-series` constructor with the initial state followed by each event, including repeated times. Markers avoid implying continuous energy transfer between impacts:

```python
from itertools import accumulate

events = pit["events"]
times = [0.0, *(ev["time"] for ev in events)]
args = dict(title="Collision energy", x_title="Time (s)", y_title="Energy (J)",
            series=[dict(x=times, y=values, name=name, mode="markers")
                    for name, values in (
                        ("K", [pit["initial_kinetic_energy"], *(ev["kinetic_energy_after"] for ev in events)]),
                        ("W", list(accumulate((ev["external_work"] for ev in events), initial=0.0))),
                        ("D", list(accumulate((ev["dissipated_energy"] for ev in events), initial=0.0))),
                        ("Residual", [0.0, *(ev["energy_balance_residual"] for ev in events)]),
                    )])
markdown = dragowing.figure_markdown("multi-series", **args)
```

The same `{"multi-series": args}` record can be serialized with the existing `toon_format.dumps` and supplied to the `toon` fence in PSWB RenderMarket. No new renderer or simulation is required. The residual is a numerical observation, not a value forced to zero.

The solver raises `ValueError` for simultaneous non-orthogonal impacts and for continued tangential motion against the inside of a spherical cavity, including after an oblique impact with zero restitution. These cases require coupled impulses or sustained contact forces.

## Optimization and congestion-aware routing primitives

`ssislib.optimization_primitives` provides stdlib-only combinatorial and continuous optimization via `simulated_annealing` (with `cooling_temperature` and N-D `placement_energy`) alongside PathFinder `negotiated_congestion_route` (with `grid_graph` and `shortest_path`).

```python
from ssislib.optimization_primitives import grid_graph, negotiated_congestion_route
import dragowing

g = grid_graph(5, 5)
routed = negotiated_congestion_route(
    g["adjacency"],
    [{"id": "a", "source": (0, 2), "target": (4, 2)},
     {"id": "b", "source": (2, 1), "target": (2, 3)}],
)
spec = dragowing.spatial_figure(
    {"start": [0, 2], "end": [4, 2]},
    [{"type": "polyline", "points": [list(p) for p in routed["paths"]["a"]], "name": "a"}],
)
```

## Reusing analytic observations in DRAgoWing

With SSIS and DRAgoWing on the import path, compute each point once and
render the same traces twice. Only the caller imports the renderer.

```python
from ssislib.exam_science_catalog import exam_reference_series
import dragowing

series = exam_reference_series(
    "fabry_perot_etalon", reflectivity=0.2,
    points=((nm, {"cavity_spacing_m": 1e-3 + nm * 1e-9}) for nm in range(-125, 126)),
    outputs=("transmission", "reflectance"),
)
spec = dragowing.gif_series_figure(series, x_title="offset (nm)", y_title="fraction", frames=24)
svg = dragowing.figure_svg(spec)
gif = dragowing.figure_gif(spec)
```

Each pair gives a finite horizontal coordinate and the parameters for that
observation. A turn index works too. Keep model inputs in their native units.
Order and repeated coordinates are retained. Supply at least two points and
distinct numeric output names. A missing result (such as undefined exact
finesse) fails at its point. GIF playback advances by sample order, independent
of physical time. For separate units use separate figures.

## Numerical integration and independent references

`ssislib.calculus.solve_ode_rk4(rhs, t0, y0, t1, steps=...)` assembles an
observation grid using the canonical `FluidFullSpeedSimulation/fluidlib/rk4.py`
step adopted as `vendor/ffss_rk4.py`. Its exact source identity is recorded in
`vendor.lock.json`; `vendor/ffss-LICENSE` preserves the provider's MIT license.
SSIS no longer implements a separate RK4 stage formula. Its existing stacked
spring consumer uses this shared path. Signed time intervals are supported;
zero duration returns the initial state without evaluating the derivative.

FFSS owns numerical stepping and model-specific domain checks. SSIS retains
independent closed-form references, including RL current/work/heat, Henry
gas/liquid concentrations, and the two-stage RC decay poles. The existing
cross-repository suite compares common observation times and halved steps,
including exact RC eigenmode trajectories built from those poles. Conservation
and numerical convergence are separate checks: a preserved mass or energy
balance alone does not establish agreement with an analytic trajectory.

`ssislib.calculus` also provides `split_interval`, `map_reduce_domain`, and
`integrate_piecewise` to decompose integration or evaluation domains at branch
points, simplify each sub-domain independently, and optionally delegate
parallel execution via `map_fn` (such as `NagoyAction`'s `nagoyalib.parallel.parallel_map`
on Python 3.15+).

## Protein sequence tools (in development)
Standard library only. CI uses Python 3.12 and 3.15. Values are sequence-derived hints, not structure.

```sh
python ssis.py fasta validate in.fasta
python ssis.py protein features in.fasta            # JSON (protein-hints/1)
python ssis.py protein profile in.fasta --window 9  # per-residue TSV (or --json / --jsonl)
python ssis.py protein roi in.fasta --ascii         # regions of interest (heuristic)
```

Ambiguity codes B/Z/J/X are excluded by default (`--ambiguity mean-of-candidates` to opt in). Exit code 2 means an input error. Details, thresholds and limitations: [docs/protein.md](docs/protein.md).

## 🧬 可逆な塩基・タンパク質ビット詰め（SQS1）

DNA・RNAを2ビット/残基、標準20アミノ酸を5ビット/残基に
**厳密に往復できる形式**で格納する `ssislib/sequence_bitpack.py` を追加しました。
長さ、配列種別、CRC32、終端パディングを検査し、曖昧記号や欠損を
勝手に補完しません。得られたバイト列はCCCC #37の互換性を保った`spell/unspell`に渡せます。

このビット詰めが**配列の情報量削減**を担当し、CCCCは文字表現を担当し、PSWBはページ保存UIを担当します。
[仕様・上限・PSWBとの接続例](docs/sequence-bitpack.md)。

## Experimental vacuum 3D mechanics

The stdlib-only `vacuum` CLI evaluates Coulomb, Lennard-Jones,
harmonic-bond, angle, proper-torsion and improper energies and analytic
atomic forces from a **known** PDB/mmCIF structure
and explicit atom-level force-field parameters. It returns display-ready
3D coordinates for DRAgoWing. This is a small, deterministic single-point
baseline, **not** sequence-to-fold prediction, energy minimization or
a validated molecular-dynamics engine. See [the contract, examples and
limitations](docs/vacuum-3d.md).

```sh
python -S ssis.py vacuum molecule.pdb --input-format pdb --parameters forcefield.json
```

The isolated-pair reference also supports a calculation-free-of-sampling
analytic energy envelope over an explicitly supplied distance interval:

```sh
python -S ssis.py pair-reference --parameters isolated-pair.json --energy-range-nm 0.3 0.8
```

The Coulomb and Lennard-Jones extrema bound the total energy; the two
component extrema need not occur at the same distance. Bounds are ordinary
floating-point calculations, not certified outward-rounded intervals or a
molecular optimizer.

## Streaming sequence readers

`sequence_readers.read_sequences()` yields common `SequenceRecord` values from
FASTA, FASTQ, plain text, CSV, TSV, JSON, JSONL and the GenBank ORIGIN subset, including
gzip/bz2/xz/lzma paths (CSV/TSV need an explicit sequence column). Runtime is
stdlib-only. Contract, detection rules, supported subset and migration map:
[docs/sequence-readers.md](docs/sequence-readers.md).

## Aligned sequence comparison

The stdlib-only comparison tools accept already-aligned DNA, RNA, or protein
pairs. They do not perform alignment or infer homology.

```sh
python -S ssis.py compare a.fasta b.fasta --alphabet dna
python -S ssis.py compare a.fasta b.fasta --alphabet dna --window 21 --step 5
python -S ssis.py compare a.fasta b.fasta --alphabet protein --ascii --width 60
```

S1 reports exact identity and comparison coverage. S2 adds sliding-window
identity/local divergence and an ASCII aligned diff while preserving the same
gap and ambiguity policies. Details and scientific boundaries:
[docs/comparison.md](docs/comparison.md).

## Distance-based phylogeny (stdlib)

```python
from ssislib.phylogeny import distance_matrix, upgma, neighbor_joining, to_newick

records = {"A": "TAAAAAAA", "B": "ATAAAAAA", "C": "AATAGGAA", "D": "AAATGGAA"}
matrix = distance_matrix(records, aligned=True, alphabet="dna")
rooted = upgma(matrix)
unrooted = neighbor_joining(matrix)
print(to_newick(rooted))    # ((A:0.125,B:0.125):0.125,(C:0.125,D:0.125):0.125);
print(to_newick(unrooted))  # (C:0.125,D:0.125,(A:0.125,B:0.125):0.25);
```

Choose `aligned=True` for supplied columns, or `aligned=False` for one
estimated nucleotide multiple alignment via `align_records()`. Distances
use the exact mismatch/compared counts from `compare_aligned()`, not
rounded percentages or compatible-symbol scores. The result records aligned
rows, pairwise compared counts, gap/ambiguity policies and alignment source.
Zero comparable columns are rejected; pairwise exclusion may produce
nonmetric distances. Limits: 2–256 taxa, up to 8 million pairwise comparison
columns including diagonal checks. Reconstruction accepts symmetric finite
p-distances in [0,1] or finite corrected distances up to log(3 × 8 million),
consistent with the site-count bound, and has cubic time / quadratic working space.

UPGMA assumes an ultrametric model (equal root-to-tip distances). NJ does not
imply a root; its representation root exists only for serialization and
its edges have the distinct predicate `inferred_branch`. NJ can retain
negative inferred branch lengths; the result reports their count. The
`rooted` metadata is authoritative; plain Newick alone does not establish
rootedness. Default branch lengths are in p-distance units; corrected model
branches are in expected substitutions/site. Neither is a calendar age. Ties are deterministic for a fixed
matrix label order (distance_matrix sorts the labels). No biological
ancestor, ancestral sequence, homology, or confidence is established.

The specialized sequence models are selected with `model="jukes-cantor-69"`
(JC69, equal base frequencies/rates) or `model="kimura-2-parameter"` (K80,
equal base frequencies with separate transition and transversion rates).
Both require DNA/RNA and pairwise deletion of gaps and ambiguous symbols.
K80 reuses `nucleotide_pairwise()`; JC69 reuses `compare_aligned()`.
Saturated or uncomparable pairs raise rather than returning a fictitious
finite value. The observed p-distance matrix remains separately available as
`observed_p_distances`; the tree carries the model name in its method
(e.g. `upgma:jukes-cantor-69`) and the branch unit `substitutions/site`
through Ironmate without another XML mapping.

`population_diversity(records, alphabet="dna")` treats each record as one
phased haploid sample from a single population. It uses the same complete
canonical alignment columns across all samples and reports segregating sites,
mean pairwise differences, nucleotide diversity π per site, Watterson's θ
per site, Tajima's D, haplotype groups and unbiased haplotype diversity.
Undefined D (fewer than four samples, no segregating sites or zero variance)
is null. These are sample statistics; a neutral-model interpretation requires
additional assumptions (e.g. population history and mutation model), not
proof of selection, ancestry, or phasing. No imputation.

The existing CI stages [ONTO #92](https://github.com/myon-bioinformatics/ONTO/pull/92)
with its canonical Graph from `onto.py`, rooted_tree, tree_lca, common_ancestors,
tree_partition_distance and shortest-path operations. The independent synthetic lineage fixture is
kept separate from the inferred tree; NJ is checked as an undirected
branch graph, never rooted for ancestor queries. Distance reconstruction and population
statistics have no ONTO runtime import.

For ancestral nucleotide states on an explicitly rooted ONTO graph, use:

```python
from onto import Graph
from ontolib.graph_algorithms import rooted_tree
from ssislib.ancestral import ancestral_parsimony
# graph uses the selected child -> parent predicate; leaf_records keys are leaf IDs.
# graph and leaf_records must describe the caller's explicit rooted hypothesis.
result = ancestral_parsimony(graph, leaf_records, root=root_id, predicate="inferred_parent",
                            rooted_tree=rooted_tree)
```

The caller supplies the canonical ONTO graph and rooted-tree operation; SSIS
does not implement a second graph traversal or cycle detector. Equal-cost
Sankoff parsimony returns per-site minimum changes and the set of states
that occurs in at least one globally optimal reconstruction at each internal
node. IUPAC ambiguity is a constraint; gaps and fully ambiguous symbols are
unknown (no inferred indel event). DNA/RNA only; no branch length or likelihood
model, dating, confidence, or single arbitrary ancestor sequence. Sitewise
sets are not a claim that every combination of states is jointly optimal.
The computation is bounded to 8 million node-site-state-pair evaluations;
unrooted NJ's serialization edges are refused. CI checks the four-sequence
fixture against exhaustive enumeration and rejects cycles/missing/duplicate parents.

Gene/species-tree reconciliation is available through
`ssislib.gene_reconciliation.reconcile_gene_tree`. Give both rooted binary
ONTO graphs, their roots, child-to-parent predicates, a complete explicit
gene-leaf to species-leaf mapping, and ONTO's `rooted_tree` and
`tree_lca` callables. The species tree snapshot is reused for every LCA query. The function reuses the ancestral-state
module's rooted lineage input contract and ONTO's LCA and traversal. It
returns the species mapping for every gene node, inferred speciation and
duplication events, model loss counts on gene edges, and all unordered
gene-leaf pairs classified by the event at their gene LCA (ortholog or
paralog). Both trees have the existing 511-node bound. Unresolved trees,
unknown/missing leaf mappings, cycles and unrooted display edges are refused.
Unrepresented species are reported separately; loss counts are not measured
absence and exclude history above the mapped gene root. This is an
explicit binary duplication/loss model: no HGT, incomplete lineage sorting,
sequence-based homology discovery, dating, or statistical support.

For nonparametric alignment-column support, call
`site_bootstrap(records, graph_factory=Graph, tree_partitions=tree_partitions,
method="neighbor-joining", replicates=100, seed=0)` using the canonical
ONTO Graph and `ontolib.graph_algorithms.tree_partitions` from #89.
The shared complete-canonical-column contract also serves population
diversity; each replicate resamples the same column indices for every
sample and uses the existing p-distance UPGMA or NJ reconstruction.
Support is a reference-clade (rooted UPGMA) or reference-split (unrooted NJ)
frequency, not a probability of biological truth; deterministic reconstruction
ties can inflate it. Missing/ambiguous columns are excluded globally. The
initial method accepts 1–1000 replicates within both existing eight-million
comparison and cubic reconstruction budgets; corrected distance models are
not yet offered for resampling.

`four_gamete_test(records, alphabet="dna")` reports observed pairs of complete
biallelic alignment sites with all four allele combinations in phased
haploid samples (at least four). Multiallelic and missing sites are counted
but not used; the original 1-based alignment positions are preserved.
This rejects a nonrecombining infinite-sites model, but recurrent mutation
can also explain incompatibility; it does not estimate recombination events,
breakpoints or an ancestral recombination graph. At most 250,000 site pairs
are tested; excess raises rather than silently truncating.

The same biallelic-site and gamete-count implementation supplies
`linkage_disequilibrium(records, alphabet="dna")`: D, signed D-prime and
r-squared for complete biallelic site pairs, with the observed 00/01/10/11
counts and lexical allele order. D and D-prime are signed with respect to
the first allele at each site; r-squared is coding-invariant. At least two
phased haploid records are required; missing and multiallelic columns follow
the four-gamete policy. No significance, phasing or recombination-rate inference.

`ssislib.coalescent.kingman_expectations(n, effective_size, ploidy=2)` gives
analytic waiting times, TMRCA and total branch-length means/variances under
the constant-size neutral Kingman model. Ploidy 1 means haploid individuals,
2 means diploid autosomal individuals; the scale is ploidy times effective
size in generations. `simulate_kingman(labels, effective_size=100, seed=0,
jump_events=jump_events)` uses FFSS's canonical `fluidlib.stochastic_events.jump_events`
(merged [#117](https://github.com/myon-bioinformatics/FluidFullSpeedSimulation/pull/117)).
SSIS supplies only the coalescence hazard, uniform pair transition and tree
projection; FFSS owns the event clock, random stream and termination budget.
No fallback simulator or package dependency. The analytic expectations API
remains standalone. A simulated rooted tree plus event ages/settings is
returned; the staged cross-provider CI evaluates the ensemble via the
existing SakAnalytics describe and PythDRagoras compare_conditions providers. Sample count is
2–256 and effective size an integer 1–10^12. No population-size estimation,
mutation simulation, recombination, ARG reconstruction or inferred history.
The same Ironmate tree profile carries the simulated tree, with explicit
simulated evidence and branch unit generations; ONTO validates ancestry
and root-to-tip distances. Existing distance-based trees share their flat
internal-vertex append operation, not a second graph algorithm.
The verified Ironmate #399 expansion (32 MiB, depth 256, 250,000 nodes)
is exercised with a 70-level UPGMA tree in existing cross-provider CI.

For explicit interval ancestry, `ssislib.recombination.local_genealogies(arg,
graph_factory=Graph, rooted_tree=rooted_tree)` projects the `interval-ancestry/1` node/edge table
to rooted local trees at all supplied interval boundaries. Nodes have id,
sample label (null for internal nodes) and age_generations; edges specify
source (child), target (parent), left and right (integer, 0-based, half-open).
Samples are contemporaneous and present over the whole declared genome;
each interval must be a connected tree rooted at its MRCA. Strictly older
parent ages, duplicate/overlapping parents, missing samples and unused
nodes are checked. Unary internal vertices remain; a unary root is refused.
ONTO supplies Graph lookup and rooted-tree validation. This is projection of
an explicit ancestry hypothesis, not reconstruction of an ARG from sequences.
No XML implementation: each local tree can be passed to Ironmate's existing
profile if it satisfies that profile's separate bounds and token rules.

The single linked-locus simulation API is
`simulate_linked_loci(labels, effective_size=10, boundaries=[0,4,10,12,30],
recombination_rates=[.02,.04,.01], jump_events=jump_events, seed=0)`.
It replaces the former two-locus-only entry point; use boundaries [0,1,2]
and a one-element rate list for that case. No duplicate implementation.
The bounded neutral constant-size coalescent handles 2–16 genomic
intervals with strictly increasing integer coordinates starting at zero.
Each internal boundary has its own hazard (0..1 per eligible lineage per
generation, not a probability); eligibility means ancestral material lies
on both sides, including across a gap. FFSS selects competing event
channels; SSIS supplies material masks and biological merger/split rules.
Contiguous inherited intervals share one ancestry edge, without filling gaps.
Each locus stops at its own MRCA; roots are in input interval order.
The output distinguishes simulated evidence, crossover locations, event
history, and the interval ancestry table. Bounds: 2048 events, 8192 edges,
and two-million interval-edge projection work. Exhaustion raises an error.
No mutation, gene conversion, changing demography, arbitrary continuous
crossover map, genome-scale ARG inference or tree-sequence compression.
Independent material replay and prior two-locus landmarks are checked
with FFSS/ONTO/Ironmate in the existing staged-provider suite.

Conditional finite-site JC69 substitutions use
`ssislib.mutation.simulate_jc69_mutations(arg, root_sequence, mutation_rate=0.02,
graph_factory=Graph, rooted_tree=rooted_tree, jump_events=jump_events, seed=0)`.
The caller supplies one canonical uppercase DNA base per coordinate as the
starting state at that interval's MRCA (not necessarily one historical
ancestor). FFSS generates a Poisson process over concatenated branch-site
exposure; SSIS assigns sites and alternative bases, then transmits states
from older to younger nodes of the ONTO-validated local trees. Each branch-site
has the given total substitution hazard per generation; the other three bases
are equally likely. Mutation events retain recurrent/reverse substitutions,
zero-based coordinates, branch endpoints, age and before/after bases.
The resulting sequences are **simulated**, not inferred or observed. Bounds:
2048 mutations and two million site-node operations. No indels, selection,
rate heterogeneity, or continuous genome-scale ARG reconstruction.

The staged-provider test suite also measures exact local-tree snapshot
round trips through TalkCompress updates and CaChereCyCle's private binary
cache, counting payload and receipt bytes. The original shared ancestry
table and expanded local-tree projections are compared as distinct
representations, not asserted to be byte-equivalent or mutually invertible.
No new codec or persistence implementation; no universal compression claim.

PhyloXML is the primary XML exchange format, owned by [Ironmate](https://github.com/myon-bioinformatics/Ironmate/pull/397). Pass the reconstruction result directly to `ironlib.phylo_xml.write_phylogeny(tree)` and read with `read_phylogeny(raw)`. No SSIS XML implementation or runtime import is needed. The existing cross-provider CI tests the complete round trip before querying ONTO; ONTO #86 additionally checks labelled topology under renamed IDs, connectivity and bridges with a swapped-taxon negative control. Generic topology checks are not XSD validation, biological support estimation or proof of ancestry. Newick remains an optional plain-text export.

```sh
python -S -m unittest discover -s tests -p test_phylogeny.py -v
python -S -m unittest discover -s tests -p test_genealogy_models.py -v
```

With the existing SSIS_STRUCTURE_PROVIDER_ROOT pointing to the staged
provider parent directory, the same suite checks the ONTO and Ironmate checkouts; offline
runs without the variable skip only the cross-provider tests.

## SEARCH_SEQUENCE_IMAGE
![SciSeqInfSuites search illustration](docs/images/ssis-search.jpg)

## References
- About Nucleotides:https://www.ncbi.nlm.nih.gov/nuccore/
- About amino-acid: https://www.ncbi.nlm.nih.gov/protein/


## Test evidence

The stdlib [anchor/gap matcher](docs/anchor-matcher.md) supports exact/ranged
gaps, coordinate-preserving normalization, IUPAC DNA compatibility and reverse
search as a separate importable module.

pytest is a development dependency with a lower bound only (`pytest>=9.1.1`).
CI runs that suite with `uv run --locked pytest`, and preserves native pytest
JSONL and JUnit while retaining the `python -S` runtime isolation lane. See
[recording and exploration](docs/pytest-observations.md).

## Runtime and development Python policy

The standard-library runtime supports Python 3.12+ (✅ 3.12 confirmed by SHA comparison / 🧪 built and tested on the newest 3.x / ⭐ recommended: the newest 3.x). The shared stdlib runtime job in `ci.yml` checks Python 3.12
on Linux, Windows and macOS with `python -S`, without installing pytest or any third-party package.
Development/test environments use Python 3.12+ and a committed uv lock:

```sh
uv sync --locked --python 3.12
uv run --locked pytest
python -S -m unittest discover -s tests -p test_sequence_readers.py -v
```

`pyproject.toml` is the canonical development dependency definition. pytest is
declared there as a lower bound only.
The runtime has no third-party dependencies. Runtime metadata does not
raise the source/vendoring floor to the development floor. CI pins setup-uv
v10.3.3 by full commit SHA and selects uv version latest. Every other action,
including those from the actions organization, is also pinned to a full commit
SHA with its release tag as a comment. Setup actions
using Node 24 require runner 2.327.1 or newer (GitHub-hosted runners are used).

CI checks the stdlib runtime floor on Linux, Windows and macOS. One test matrix
owns all locked pytest environments, including Windows and macOS at Python 3.15.
Each producer preserves native observations and its exact JUnit report for the
unified identity collector.
Intermediate Python 3.13/3.14 lanes are not independently scheduled.

## Discover production entry points

```sh
python -S ssis.py discover ./data --format fasta --format fastq --pattern 'sample*'
```

The native command lists sequence input candidates using the existing reader format/compression rules. [Discovery usage and optional source inspection](docs/convention-discovery.md).

## Focused test discovery

See [standard-library discovery commands](docs/unittest-discovery.md) for
validated `python -S -m unittest discover` recipes, filename/name filtering,
and the boundary with the full pytest suite.


### Sampled-signal processing

`ssislib.signal` owns channel-by-frame PCM WAV / AIFF I/O, peak/RMS and dBFS,
FFT/IFFT/STFT, dominant frequency, 🎼 pitch (`fundamental_frequency`: the note a
recording plays even under a louder overtone; `pitch`: its name and cents;
`resample`: the recording played faster or slower, as a sampler transposes it),
RBJ low/high/band-pass filters, and silence intervals. 🎹 It also owns the
note arithmetic a composer needs: `note_number` / `note_frequency` (note and
key names with ♭ ♯ ⇄ MIDI ⇄ Hz), and `note_plan` (a typed track as a timed score in
microseconds: note names, `null` rests, degrees `I`…`vii` of a major or minor key
(`♭III`, `V7`, `ii7`, `Vm`), chord names (`Am7`, `Csus4`), a bass after `/` or
` on ` (`I on ♭III`, `C/E`), note values as marks `♬ ♪ ♩ 🎵 🎶`, the whole track
transposed). These implementations and regression suites originate from
[SakAnalytics @ a7ed28d5b632](https://github.com/myon-bioinformatics/SakAnalytics/blob/a7ed28d5b632de62377c6b9a951ca1c80b79bcf1/sakanalytics.py).
The existing `ssislib.wave.sample_wave` generates sinusoidal superpositions;
pass `[record["values"]]` to signal processing functions. Audio playback,
composition, and visualization remain consumer responsibilities.

#### Phase-preserving Fourier recovery

`fft(values)` returns the full, unnormalized spectrum as `[real, imag]`
pairs. `ifft(bins)` recovers the sampled waveform with the positive-exponent
inverse and `1/N` normalization, reusing the same FFT kernel. It accepts a
power-of-two number of pairs, from 1 through 1,048,576, and returns complex
`[real, imag]` time samples. For a real waveform, check that the recovered
imaginary parts are within the application's numerical tolerance before
selecting the real parts. Editing only one of a conjugate pair can produce
a complex wave; the API preserves that evidence.

```python
from ssislib.signal import fft, ifft
from ssislib.wave import sample_wave

wave = sample_wave([{"frequency_hz": 4, "amplitude": 0.5, "phase_rad": 0.3}],
                   sample_rate_hz=128, samples=128)
bins = fft(wave["values"])
restored = ifft(bins)
assert max(abs(imag) for real, imag in restored) < 1e-12
assert max(abs(pair[0] - value) for pair, value in zip(restored, wave["values"])) < 1e-12
```

This recovers finite, uniformly sampled data to floating-point precision;
it does not recover an unknown original analog signal after aliasing or
quantization. Use the existing PCM writer/reader for declared 8/16/24/32-bit
quantization, and measure its error separately from FFT/IFFT recovery.
Magnitudes and the current magnitude-only STFT omit phase and cannot serve
as inverse input. No implicit padding, window, interpolation, or symmetry
repair occurs. Very small subnormal values can underflow during inverse
normalization; this is not a bit-exact transform.

FFSS continues to own numerical integration and conservation checks. Its
consumer declares sample times, units and numerical tolerances, while SSIS
owns spectral analysis and recovery. Check equal spacing before using an
FFT: a rounded, sparsely sampled simulation grid need not be uniform. A
periodic interval with both endpoints should explicitly select the half-open
grid rather than count the duplicated endpoint as an extra FFT sample.

#### Reversible integer wavelet transform

```python
from ssislib.signal import integer_haar, inverse_integer_haar

values = [100, 101] * 4
coefficients = integer_haar(values)  # [100, 0, 0, 0, 1, 1, 1, 1]
assert inverse_integer_haar(coefficients) == values
```

The full one-dimensional Haar lifting transform computes an integer detail
`d = b - a` and low value `s = a + d // 2` for each adjacent pair.
It carries an odd final sample unchanged into the next low band. The flat
coefficient layout is the coarsest low followed by coarse-to-fine details;
the length alone determines the inverse layout. Empty and singleton arrays
are identities. At most 1,048,576 actual Python integers, including negative
and arbitrary-precision values, are accepted; floats and bool are refused.
No float conversion, padding, quantization or coefficient omission.
Integer coefficients may require more bits than the input, so a narrower
storage codec may reject a candidate even when the transform is reversible.

SSIS owns the transform, not a new storage format. Existing TalkCompress
integer row packets and CaChereCyCle verified binary storage are exercised
in the staged provider regression (constant, smooth, periodic, step and
noise inputs). Compare actual complete storage bytes, including receipts;
keep the raw representation if the transform is unavailable or larger.
Raw IEEE-754 floating-point data is not silently quantized. No claim of
universal compression savings. The 1-D reversible 5/3 lifting pair
`integer_cdf53` / `inverse_integer_cdf53` shares the same full-length
multilevel layout and uses whole-sample symmetric extension of missing
neighbours at each end. It predicts odd samples from neighbouring even
samples and updates the low band using the rounded quarter sum of adjacent
details. See [ITU-T T.801, G.4.1.1](https://www.itu.int/epublications/publication/itu-t-t-801-v3-2023-08-information-technology-jpeg-2000-image-coding-system-extensions).
The exact integer lifting equations are used here, not a JPEG 2000
codestream implementation. For a ramp `[0,10,20,30,40,50,60,70,80]`, the
5/3 result is `[40,80,0,0,0,0,0,0,0]`. The existing storage test delegates candidate selection to
[TalkCompress's select_integer_transform](https://github.com/myon-bioinformatics/TalkCompress/pull/302)
and verified storage measurement to CaChereCyCle. It compares identity,
Haar and 5/3 in both TNI1 and minimum-width TNB1 (six candidates) with
identical inputs and complete method/encoding/source/packet receipts.
The selected packet is independently decoded and inverse-transformed;
an unrepresentable coefficient is an unavailable candidate, not a
truncated value. No two-dimensional transform or float-bit encoding in
this change.

CLI: `python -S -m ssislib.signal wav-info tone.wav` (also `levels`,
`spectrum [--stft]`, `silence`, `pitch [--transpose SEMITONES]`; each reads
WAV or AIFF). `pitch --transpose 7 A4.aiff` answers the note heard and the
note heard after playing it 7 semitones up. JSON never emits nonfinite values.

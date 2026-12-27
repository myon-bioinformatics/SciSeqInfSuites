# Observed DNA + p53 (RCSB PDB 3KMD)

3KMD is an X-ray structure of human p53 DNA-binding core domains assembled as a
tetramer on DNA, not a prediction or full-length p53 structure.
Source: https://www.rcsb.org/structure/3KMD (2.15 Å; DOI 10.2210/pdb3KMD/pdb).

The existing SSIS acquisition and structure graph retain the source SHA-256,
model and atom coordinates. DRAgoWing uses scatter3d and supplied polymer paths.
ascii_artist produces the text chain inventory; PSWB supplies the HTML/Plotly host.
There is no new renderer or mandatory runtime dependency.

## Reproduce with explicit sibling checkouts

From the SSIS checkout, use the following exact provider revisions for the
merged provider integration:

| Repository | Revision |
| --- | --- |
| DRAgoWing | `5dc3d1c6f3544f9c1c9a797e121a036185c7b026` (merged #130) |
| ascii_artist | `8a949281b74a78c6f8f11d828cf1c2bbac787a94` |
| PySaiyanWeBoo | `73afd827d88a08e9d1fa4913c9de37dfc136be32` |
| CaChereCyCle | `90f892ad1dcb52e374f761723f8990ccf4dcb647` (merged #57; verified candidate storage measurement) |
| TalkCompress | `46c7e1541e9d375802c0f6d2bf19df93926c763a` (includes merged #287; exact numeric dictionary rows) |
| PythDRagoras | `ccdc4a5ad3d9708d8755979342980cfdcadb1757` (merged #122; public coordinate error verification) |

Check out these repositories next to SSIS and verify their HEADs (and use
clean working trees). Example commands for bash:

```sh
PYTHONPATH="$PWD:$PWD/../DRAgoWing:$PWD/../ascii_artist:$PWD/../PySaiyanWeBoo:$PWD/../CaChereCyCle:$PWD/../TalkCompress:$PWD/../PythDRagoras" python -S examples/structure_report.py --pdb 3KMD --out build/3kmd
```

Build Plotly with MAKIMONO's existing verified source gate and serve the output
over HTTP. The existing optional CI lane performs the same preparation; Node is
used for this build, not by the rendered page or SSIS numerical runtime.

```sh
npm ci --prefix ../MAKIMONO/tools/build/browser-modules --ignore-scripts
python -S ../MAKIMONO/tools/build/browser-modules/build.py plotly build/3kmd/assets --adopt-tool ../myon-bioinformatics/tools/js_adopt.py
python -m http.server --bind 127.0.0.1 --directory build/3kmd 8000
```

Open `http://127.0.0.1:8000/structure.html`. PSWB's generic
`pswlib.browser.mount_html` calls MAKIMONO's `renderFigure` export; the emitted
module, license and build receipt remain beside the report. The mounts retain
the `ui-panel` containers and Meiryo-first font fallback; each figure keeps its
own colors and backgrounds. Select **DNA only**,
**PROTEIN only**, **All polymer guides**, or
**All atoms + guides**. Click individual legend entries to inspect chains and
contact candidates. 📏 Below it, DRAgoWing's `contact_distance_figure` shows the model's contact-distance
distribution: every contact within 3 Å, from `structure_graph(..., distance_bin=0.1)` (0.1 Å bins), counted before the
top-100 edge listing. The text table and raw graph, guide and figure JSON are also
written. The fetched input receipt is kept separately to preserve the exact
source coordinates; the report checks its SHA-256 before using it.
No static 3D-to-SVG projection, artificial double-helix rungs, secondary
structure inference or chemical bonds are generated.

### Interaction candidates and chemical limits

The same SSIS spatial contact scan supplies geometry, distance bins and
candidate labels. Salt bridges are opposite standard LYS/ARG versus ASP/GLU
charge-site proxies within 4 Å; the sites are typed once per atom, not once
per contact. Ionic contacts use the same cutoff with a recognized monatomic
ion or a canonical nucleotide phosphate site. For a monatomic ion, the
HETATM component ID, atom name and element must agree
with the [NA](https://www.rcsb.org/ligand/NA), [K](https://www.rcsb.org/ligand/K),
[MG](https://www.rcsb.org/ligand/MG), [CA](https://www.rcsb.org/ligand/CA),
[ZN](https://www.rcsb.org/ligand/ZN), [MN](https://www.rcsb.org/ligand/MN) or
[CL](https://www.rcsb.org/ligand/CL)
chemical component. Opposite sites also include nonbridging phosphate oxygens
(OP1/OP2, legacy O1P/O2P) of canonical DNA/RNA residues. The
`phosphate-contact-candidate` label is a subset of ionic contacts; these
site signs do not assign partial charges or sum to nucleotide net charge. The CCD's nominal
charge is a component-level proxy, not a measured partial charge. No charge
is guessed for arbitrary ligand atoms, histidine or ambiguous metal valence.
The ionic label is distinct from the protein salt-bridge label. Metal
coordination candidates require a recognized metal element and an N/O/S
neighbor at a nonzero distance up to 3 Å; the broader metal-contact label
remains. These are deliberately narrow geometry screens, not PLIP-equivalent
chemical typing, coordination-number/angle validation, a pH calculation,
or an interaction-energy estimate.

[PLIP's interaction definitions](https://github.com/pharmai/plip/blob/master/plip/basic/config.py)
and [Arpeggio's interaction classes](https://github.com/PDBeurope/arpeggio)
distinguish these from hydrophobic contacts, aromatic ring interactions,
halogen bonds and water bridges. Those require independent chemical or
multi-atom geometry evidence; they are not inferred from simple proximity
alone. Deposited SSBOND/LINK/CONECT and struct_conn declarations remain
separate from all calculated candidates. Each `_struct_conn` record keeps
every deposited field and also carries `ends`: the deposited atoms its two
partners resolve to when exactly one atom matches, otherwise `None` per
partner, so consumers can show a one-line summary beside the full fields
without guessing an ambiguous end.

**p53 reference: [3KMD](https://www.rcsb.org/structure/3KMD).** The
original 1,499,967-byte mmCIF was restored from run 47324484656,
artifact 15834983015, with SHA-256
`1b5413c9854d6ec4923bedb7ce4fd50d9e8d39f10c42e2c5e3bb8faacdfec87c`.
Independent coordinate enumeration of the 7,587-atom original identifies
14 positive-site/phosphate atom pairs within 4 Å (Lys120: 2, Arg248: 4,
Arg273: 8) and 16 Zn-to-N/S contacts within 3 Å, matching the 16 deposited
`metalc` partner pairs (maximum coordinate-distance discrepancy from the
rounded deposited distance: 0.000451 Å). The source contains 48 deposited `hydrog` records
but no explicit hydrogen atoms; that is not 48 computed hydrogen candidates.
The existing structure unit suite includes a 43-atom excerpt with the exact
IDs and coordinates of all 30 target pairs. It checks both sets of IDs,
distances, original excerpt SHA and label-filter invariance without fetching
the full structure or adding a workflow. This excerpt is deliberately not
a full-structure or energy benchmark.

**RNA reference: [9EWW](https://www.rcsb.org/structure/9EWW) and
[1EHZ](https://www.rcsb.org/structure/1EHZ).** Canonical RNA A-U/G-C
Watson-Crick atom-site patterns and G-U wobble atom-site patterns use the
same spatial scan with a sparse typed-site index. The two labels
`rna-wc-edge-candidate` and `rna-wobble-edge-candidate` require matching
N/O sites at 2.4–3.5 Å in different compatible residues of one model. These
are individual heavy-atom contact screens, not assignment of whole base
pairs, planes, stacking, cis/trans orientation, or hydrogen-bond geometry.
See [RNA 3D Hub interaction definitions](https://rna.bgsu.edu/rna3dhub/pages/interactions)
and [Leontis-Westhof geometry discussion](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681097/).
Do not infer identities for modified bases, DNA or unknown elements.

The 9EWW original (120-nt human p53 mRNA coding-region fragment, EM
resolution 8.57 Å) was restored from CI run 48046691973 / artifact
16162390599. ZIP SHA-256
`607737b96262b0d238c01bf821fa47d4ea8fcf2b3f2a158a8b6ded40934639b6`;
source SHA-256
`8bb224f632deeb951978c09addd9121c86e4e6d79b595ba95191c956b21b4f87`,
397,875 bytes. Independent local mmCIF enumeration gives 3,828 coordinate
records including 1,292 H, 95 deposited hydrog rows, 107 WC-site and 10
wobble-site contact candidates. Of these, 77 and 6 respectively have the
same partner atom identities as deposited hydrog rows; there are 34 other
distance candidates and 12 deposited-only rows outside this narrow screen.
All are model-coordinate comparisons; the low-resolution EM map does not
independently establish these atomic contacts. There are no metal ions in
this original. The existing unit suite checks a 16-atom excerpt with exact
coordinates, seven matching contact pairs and one retained U-C mispair
declaration outside the screen, source SHA, filters and top limits.

Reuse the existing 1EHZ G19/C56 excerpt (1.93 Å X-ray structure) in
`test_rna_neighbors.py`: the three WC-site distances agree with the existing
base-neighbors closest-contact result (N2/O2, 2.8174 Å). Keep the original
alignment and explicit mapping contracts. No full 1EHZ metal-site analysis
is asserted: the available excerpt contains only the two bases.

## Opt-in integration check

```sh
PYTHONPATH="$PWD:$PWD/../DRAgoWing:$PWD/../ascii_artist:$PWD/../PySaiyanWeBoo:$PWD/../CaChereCyCle:$PWD/../TalkCompress:$PWD/../PythDRagoras" \
  python -S -m unittest discover -s examples -p test_structure_report.py -v
```

The small synthetic PDB exercises the actual provider APIs, and the explicit two-site vacuum reference and missingness gate. It is not a 3KMD
substitute and does not check WebGL rendering or the live PDB download.


## One-command cache and optional vacuum

With the pinned merged CCCC provider, `--pdb 3KMD` obtains mmCIF through SSIS Client and keeps the exact response bytes in `.cache/structures/*.ccz` (no intermediate text file). `--offline` prohibits network on a cache miss. Legacy PDB via `--format pdb` retains raw REMARK/SEQRES records; mmCIF unobserved/zero-occupancy category rows are retained in observations.json. An absent declaration never proves complete coordinates. Zero or unknown occupancy is excluded from guide selection; the all-atoms view includes the deposited coordinates with a warning. Missing coordinates are not reconstructed. `--parameters forcefield.json` evaluates the existing SSIS vacuum kernel with explicit aligned sites only (256 atom limit); declared missingness requires review and explicit `--allow-partial`, zero or unknown occupancy requires resolution. No inferred forcefield or full p53 vacuum claim. Output JSON/HTML are report artifacts, not source caches. The source binary cache retains exact downloaded bytes. In addition, the parsed cache under .cache/structures/parsed uses TalkCompress TNR1 binary64 rows and CCCC CCZ1 storage. SSIS keeps atom metadata, source hash, unit and missingness separately, linked to the coordinate packet by SHA-256. On a valid cache hit both source parsing and missingness scanning are bypassed. The original bytes are still checked; this is not a claim of zero-copy loading or measured speed/size savings. Corrupt or missing referenced packets fail closed. Update the parsed cache schema when parser semantics change.


## Build DNA without PDB, then preview on an integer grid

After setting the same pinned sibling PYTHONPATH above:

```sh
python -S ssis.py dna-helix ACGTACGTACGT
python -S examples/structure_report.py --dna ACGTACGTACGT --preview-step 0.01 --preview-max-error 0.01 --out build/dna
python -S examples/structure_report.py --pdb 3KMD --preview-step 0.01 --preview-max-error 0.01 --out build/3kmd
```

The DNA guide is a B-like idealized residue model with explicit antiparallel
base-pair and backbone guide edges; it is not an atom model or fold
prediction. `--preview-step` and `--preview-max-error` are in Å. Both paths use PythDRagoras #110 for identity-basis quantization
(or explicit `--preview-basis svd --preview-rank 2`), TalkCompress #258 TNI1
integer rows and CCCC's verified cache. Preview options never change the
authoritative coordinates, input topology or vacuum evaluation. The preview
has a separate HTML panel, figure and metadata, and observed contact edges
are omitted from the approximate panel. `preview.tni` is independently
restorable using origin, basis, step and point IDs from `preview.json`;
the SHA-256 binds the packet. The same bytes are also stored in CCCC under
the content digest. The maximum allowed error is optional, but when given
excess error fails explicitly. Low-rank loss is included in the measured
error. No automatic selection or physical accuracy guarantee.


## Sequence-derived protein backbone, including p53

`examples/p53-canonical.fasta` is the 393-residue reviewed UniProt P04637-1
canonical sequence (sequence version 4, source https://www.uniprot.org/uniprot/P04637).
Sequence MD5 C133DFCE69F606F20865E9008199F852, SHA-256
e3ca60f18e3b6e98986ad6749215ee3b7a3abc09c191675213d1f243c035c9a3.
It is an input sequence, not deposited coordinates. With the same sibling
PYTHONPATH above:

```sh
python -S ssis.py protein-backbone --fasta examples/p53-canonical.fasta
python -S examples/structure_report.py --protein-fasta examples/p53-canonical.fasta --preview-step 0.01 --preview-max-error 0.01 --out build/p53
python -S examples/structure_report.py --protein AGP --littlebit-rank 1 --out build/peptide
```

The uniform N/CA/C/O template uses PythDRagoras #111 local frames, explicit
internal angles and SSIS canonical residue identities. Default extended
dihedrals are -120/140/180 degrees; explicit scalar or per-residue values
can be passed to the API. Rounded bond parameters follow the scale of
Tien et al., PeerJ 2013, doi:10.7717/peerj.80, not residue-specific force-field
parameters. A 393-residue sequence yields 1572 backbone heavy-atom points.
The same report now includes a separate bounded 2D schematic of the first
up to three residues, using the existing DRAgoWing graph_figure and PSWB
Plotly host. It reuses the actual template atom IDs and peptide edges; the
conventional formal C=O double-line depiction uses existing parallel edge
routing only for display. It is not a second molecular model or projection
of the 3D coordinates. The original model, coordinates and bond list are
unchanged. `protein_schematic_figure(model, start=..., count=...)` selects
a window of up to 12 residues for other consumers. The same existing
ascii_artist inventory table remains alongside the figures.

It is not a folded p53, not all-atom, and cannot be passed to the current
256-atom vacuum calculation as if physically complete. Side chains are optional via the CCD bank below; H,
terminal OXT and steric relaxation remain unimplemented. LittleBit is
an explicitly lossy optional candidate with measured error, not a
compression-size or scientific-accuracy claim.

`propose_missing_backbone_oxygen(graph, observations, requests)` is a
separate explicit-request helper. With valid adjacent backbone anchors
it generates a candidate O position without overwriting the original.
Unknown/zero occupancy, alternate conformers, gaps, absent or degenerate
anchors remain unresolved. It does not infer missingness from numbering.

The existing CI native pytest lane on Python 3.15 stages the six exact merged
provider SHAs above using sparse checkouts and executes the same example
suite under `python -S`. The wrapper verifies checkout HEADs and actual
module paths, then covers both the earlier DNA/PDB examples and the
new protein backbone and candidate regression. No standalone workflow,
manual trigger, live RCSB request or browser screenshot is introduced.


## Add side chains with a cached canonical CCD reference bank

The standard twenty residue topologies are checked against the explicit
CCD atom/bond rows. Source SHA-256 and parsed template SHA-256 are retained.
H and terminal OXT are excluded. PythDRagoras #113 performs the rigid
transfer; SSIS retains all backbone coordinates and reports anchor and
bond residuals. This is not a folded or relaxed protein.

Using the same pinned sibling PYTHONPATH:

```sh
python -S ssis.py protein-templates --fetch > bank.json
python -S ssis.py protein-heavy --fasta examples/p53-canonical.fasta --templates bank.json
python -S examples/structure_report.py --protein-fasta examples/p53-canonical.fasta --ccd-bank bank.json --preview-step 0.01 --preview-max-error 0.01 --out build/p53-heavy
```

Or a single explicitly network-enabled invocation on first use, followed
by offline reuse of the CCCC source cache:

```sh
python -S examples/structure_report.py --protein-fasta examples/p53-canonical.fasta --fetch-ccd --out build/p53-heavy
python -S examples/structure_report.py --protein-fasta examples/p53-canonical.fasta --fetch-ccd --offline --out build/p53-heavy
```

The existing 2D backbone schematic is unchanged, while the existing 3D
graph includes the side-chain heavy atoms and original unique template
edges. The existing native CI lane uses the same pinned six providers
and synthetic all-20 fixture geometry; no live CCD download, validated
rotamers, full molecular energy or browser capture is claimed by that test.


## Explicit real-data benchmark (no live request in normal CI)

Use the same pinned sibling PYTHONPATH above. The benchmark requires a new
output directory so the first acquisition and parsed cache population really
start cold. It then restores the exact source offline, checks the parsed
TNR1/CCZ1 roundtrip bit-for-bit, builds the original and approximate reports
with the same warm parsed cache, and independently restores the TNI1 packet
from CCZ1 to verify marker IDs, guide paths and errors.

```sh
python -S examples/structure_benchmark.py --pdb 3KMD --preview-step 0.01 --preview-max-error 0.01 --out build/3kmd-benchmark
```

`benchmark.json` records the actual source SHA-256, model, counts, environment,
wall-clock seconds and file byte counts. Its single `environment` record comes
from the existing `tools.benchmark_evaluation.environment()` adapter: Yourself
supplies structured OS/Python facts and resource conditions. The observation
occurs before the first measured operation, outside timing and allocation
tracing; unknown values stay null and measured zero stays zero. The same record
includes `provider_source` with the SHA-256 of the Yourself source file on disk
at observation time and a status (`observed` or the I/O error class, with null
SHA-256). Compare that digest to the trusted checkout/vendor lock obtained via
the existing provenance path; it does not authenticate the loaded bytecode or
a self-reported checkout. No local source path is included. Standalone
selection measurements carry this record themselves; a complete benchmark
records its own single observation before cold acquisition and reuses that
context for selection without observing again or repeating it in `selection`. The former separate
`python` and `platform` metadata fields are removed. This auxiliary metadata is
outside the scientific verifier's coordinate/cache contract; its `/1` schema
and historical evidence remain unchanged. TNR1/parsed CCZ1 cover all parsed
atoms; TNI1/preview cover the selected model only. Compare the raw XYZ
binary64 baseline (24 bytes per point) with TNR1 and TNI1, and include the
preview manifest (point identities, basis, origin, errors) when comparing
restorable preview sizes. Parsed CCZ1 includes metadata; it is not simply
a coordinate-only file. Cache timings include the respective read/write and
integrity checks; nested TNR1 timings must not be added to their parent
timings. Report timings include graph construction and figure/HTML generation,
not browser/WebGL execution. Each run provides one sample, not a throughput
claim; repeat in new output directories to compare variation.

The generated HTML and both figure JSONs are retained for inspection;
the source, parsed and preview caches remain separately verifiable.
The benchmark fails instead of reporting success if exact bytes/float bits,
guide paths, authoritative graph/figure, independent preview restoration or
the maximum error contract disagree. Browser render time is explicitly null.

The existing pinned-provider native pytest lane discovers the new synthetic
benchmark regression automatically; it uses SSIS Client with a deterministic
transport and the real codec/cache/render APIs, not a live RCSB request.
3KMD live retrieval, numerical results and browser rendering have not yet
been measured in the editing environment; do not substitute synthetic results.

### Schematic display frame

The backbone template records explicit formal bond details; the heavy-atom
model already carries reviewed CCD details. The report selects only the
canonical main-chain atom IDs, retains those bond details, and uses the
existing PythDRagoras `restore_coordinate_frame` with an explicit 2D identity
basis and 0.05 display-grid step. The integer local positions are layout
choices, not quantized experimental coordinates. The resulting positions
and existing DRAgoWing routes drive the drawing. No replacement scientific
model or inferred physical bond order is created by the renderer.

### Explicit CI browser evidence

The existing Python 3.15 native CI job can run the real 3KMD benchmark and
browser observation when the PR body contains the literal marker
`[3kmd-benchmark]` or `[9eww-benchmark]` **at automatic PR workflow start**. Ordinary PRs, pushes
and schedules do not incur live RCSB requests, module builds or browser provisioning.
Use the same lane with `[9eww-benchmark]` instead to measure human p53 mRNA
CDS (120 nt; RCSB 9EWW), retaining `reports/9eww-benchmark` and its artifact.
This is a deposited fragment, not the full TP53 transcript or proven bonds.
The numeric receipt also compares separate and shared composition/geometry
calls with identical 3 Å cutoff and top 300, requiring equal reports and
source hashes; each timing is one sample. No persistent analysis cache.
The opt-in diagnostic fails if live acquisition or actual rendering fails;
a synthetic test or missing capture is not a successful real-data sample.
No new workflow or SSIS dependency is introduced.

BrowserTestKit is checked out at the verified integrated commit `1af2a9bb099f07c71e02d6865feb8d7a40283198`
(the run prints the observed commit; provider CI 48221032453 passed). Its existing
locked optional browser group and `find_browser`, `write_capture_evidence_cli`
and `btk.serve_static` APIs are reused. The runner's available Chromium
is selected by BTK; no independent browser installer is added. The application
observer `examples/structure_browser.py` imports MAKIMONO's module before the
existing PSWB mounts, observes the actual `react` promise before initialization, compares actual trace IDs,
coordinates and guide metadata to the two figure JSON files, activates the
existing all-atoms view, and captures both panels. The recorded per-panel
promise-settlement durations and two-animation-frame observations are not
GPU completion or screenshot encoding times. Initial original render has
guides visible; the subsequent all-atoms capture is not timed as initial render.
Chromium software WebGL flags, version, local module bytes/digest/version,
input hashes and current CI checkout/run identity are recorded. The module is
built by MAKIMONO at `d0ace5857bce6063f90919588c86982ade3c865e`, using the
canonical parent's `js_adopt` from `main` (the `tools/` path was reviewed at
`c79827d29283270bb987e6b6b2e8de7546ede707`; the checkout records the run's revision);
the builder verifies declared upstream Git blobs and SHA-256 before emitting
`assets/plotly.js` (the official full Plotly.js bundle, minified), its license
and `plotly.build.json`. Browser response
bytes must match that receipt. There is no global `window.Plotly` or classic
script/CDN fallback. The browser receipt uses `ssis-structure-browser/2` with
`render_method: react` and per-panel `render_ms`; `browser_render_seconds` keeps
the per-panel seconds. Original and observer-instrumented HTML hashes are kept
separately. Compare timings only with matching module hashes and rendering method.

The existing artifact uploader preserves `reports/3kmd-benchmark`, including
`benchmark.json`, original and preview JSON/HTML, source and parsed CCZ1 files,
`browser/browser.json`, and BTK PNGs and `browser/evidence.json`.
The numeric benchmark receipt is not overwritten by browser evidence.
The latter can report partial/failure stages even when no success PNG exists.


## Offline verification of preserved evidence

Archive acquisition and run identity belong to gh_identity. Before expansion,
use CaChereCyCle's `verify_zip_archive(path, sha256=trusted_digest, size=trusted_size)`
to independently verify the ZIP and inventory all members. The digest and size
must come from the preserved CI artifact metadata, not from the ZIP itself.
Extract only the verified regular files into a private new directory; keep the
original archive unchanged. BrowserTestKit's existing `check_capture_evidence`
checks the separate capture receipt (use the original checkout SHA, run ID,
attempt, project and capture set). These are not SSIS implementations.

For the scientific layer, using the merged providers above and the existing
PYTHONPATH, run:

```sh
python -S examples/structure_benchmark.py --verify-directory build/3kmd-benchmark --expected-source-sha256 1b5413c9854d6ec4923bedb7ce4fd50d9e8d39f10c42e2c5e3bb8faacdfec87c
```

The digest in this example is from the preserved 3KMD run 47324484656, artifact
15834983015. For other runs, supply their own trusted source SHA. The verifier
requires existing cache entries (no population or repair), restores the raw
source through CaChereCyCle, compares parsed binary64 bits against a fresh parse,
rebuilds authoritative graph/guide semantics without a renderer, restores the
integer frame through TalkCompress/PythDRagoras and delegates the numerical
metric to PythDRagoras. It checks ordered point identities, all per-point errors,
reported sizes including the manifest and scientific tolerance. It does not
measure or certify browser/GPU timing or authenticate a self-supplied digest.
This is a version-bound domain adapter, not a generic verify.py. xprobe cases
exercise corrupt identity, missing cache, point errors and size disagreement.
The historical original ZIP and its original independent verification script
remain unchanged.

### Manifest storage comparison

The offline verification receipt includes `manifest_storage` with schema
`ssis-manifest-storage-comparison/1`. Four candidates are compared: raw JSON,
whole-manifest CCZ, separated TNR1 error rows with JSON metadata, and separated
TNR1 dictionary plus TNB1 indices with the same metadata. CCCC owns verified
private CCZ staging and deduplicated physical file byte counts; TalkCompress
owns the numeric representation. SSIS owns the domain-specific split and
byte-exact reconstruction check. Split candidates are excluded (with
`split_status`) when reserializing the original JSON would change even one byte.
A failed numeric codec roundtrip raises instead of silently selecting a fallback.

Every candidate includes the unchanged coordinate CCZ size and its own exact
serialized receipt length. The receipt binds the independently known source
digest, original manifest and coordinate packet digests/lengths and all part
roles, digests and lengths. The reported recommendation is the smallest total
byte length, preferring raw JSON, whole CCZ, plain TNR1, then dictionary in that
order on ties. This is an offline comparison, not a new persisted format or
automatic migration. The historical `sizes_bytes` and original input files are
unchanged; no input cache is created, repaired or modified. No disk allocation
blocks, outer ZIP, CPU or browser/GPU time are included in the selection metric.

For archived 3KMD run 47324484656 / artifact 15834983015, local tests of this
candidate helper using pinned CCCC excerpts and the complete blob-matched
TalkCompress numeric module measured totals of 261695 B (raw), 84724 B (whole
CCZ), 78746 B (split TNR1), and 74099 B (dictionary). Source identity is explicitly
included in each receipt, so these totals differ from earlier research receipts.
The original ZIP SHA-256 remained unchanged. The full SSIS scientific adapter
and provider CI are distinct from that local helper experiment. This does not
remeasure the browser or GPU. Other structures may choose a different candidate.
Existing tests cover actual CCZ byte counts, exact one-byte choice boundaries,
signed zeros, JSON whitespace and integer lexemes. No new codec, renderer,
dependency, workflow or benchmark input is introduced.

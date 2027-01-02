# IUPAC compatibility with four-bit masks

The anchor and streaming matchers previously allocated Python sets for every
IUPAC-symbol comparison. They now share a 15-entry lookup of possible bases:
A=1, C=2, G=4, T=8, and ambiguity codes contain the union of those bits.
Compatibility is a nonzero bitwise AND. Input validation, literal matching,
reverse complements, coordinates, ordering, limits and output schemas are unchanged.
The existing `_BASES` strings remain available to candidate generation.

This is a four-bit **logical representation** used in Python integer objects.
It does not pack the sequence buffer, shrink serialized reports, or demonstrate
smaller builds. A fixed lookup is retained for the lifetime of the module; no
net process-memory reduction is claimed.

## Verification

- `python -S -m unittest discover -s tests -p test_iupac_bitmasks.py -v`
  checks every one of the 225 symbol pairs in each anchor position, including
  a chunk boundary, against independently declared base sets. Literal behavior
  is checked separately.
- `uv run --locked pytest -xq`: 340 passed, 675 subtests passed
  (CPython 3.14.9, Linux). Existing randomized tests cover both strands,
  source coordinates, variable gaps and chunk boundaries.
- `python -S -m scripts.benchmark_iupac_masks` loads the fixed pre-change
  commit, asserts equality of whole result dictionaries and streaming event
  lists, then alternates the two versions for nine samples each.

## Local timing experiment

Raw samples and environment are in [iupac-mask-measurement.toon](iupac-mask-measurement.toon). The fixed historical TOON is the source record; the former JSON formatting is deterministically recoverable (two-space indentation, original key order, final LF), SHA-256 `a256f1906f76b5a14bcd841b85b7fe0511f0470fa312a2932b87882b1c3303b3`. The replay command accepts TOON or JSON and does not re-measure the historical samples.
CPython 3.12.14 on Linux, seed 20261104, 20,000 synthetic concrete DNA bases,
IUPAC anchors ACR/YGT, both strands, gap range 0–2 bases; output construction and
normalization are included. Reference commit: `5ab1885919c52c46a255c7944ef475ae8061c46d`.

| Path | Previous median | Mask median |
| --- | ---: | ---: |
| Whole sequence | 70.946 ms | 55.308 ms |
| 1,024-character chunks | 69.416 ms | 52.450 ms |

These are about 22% and 24% reductions in this local workload. They are not
CI/build-time measurements or guarantees for other inputs. Literal-mode
performance, process peak memory and deployed artifact size were not benchmarked.
No dependencies or workflow changes are added.

## Optimized Python guard

Benchmark parity checks use explicit conditions and `SystemExit`, so they remain
active under `python -O`. A subprocess regression test injects incorrect results
and verifies a nonzero exit with a mismatch diagnostic and no success JSON:

```sh
python -S -m unittest discover -s tests -p test_fleet.py -k benchmark -v
```

## Paired evidence (reanalysis; no new measurements)

The reusable timing protocol is provided by locked `vendor/xprobe.py`;
`tools/benchmark_evaluation.py` retains the evidence summary adapter, and the
workload-specific command remains in `scripts/`.

`python -S -m scripts.benchmark_iupac_masks --replay docs/iupac-mask-measurement.toon`
replays the preserved original arrays by their explicit positions; unequal
lengths are rejected, and null values represent missing observations. The
historic document does not record actual per-sample execution order. Its
documented alternating protocol is therefore reported separately as planned
order, not as observed order. New measurements record the actual method order,
raw nanoseconds, output parity at every pair, and Yourself environment facts.

| Workload | Pairs improved | Median paired difference (ns) | P25 (ns) | P75 (ns) | P95 (ns) | Total improvement (ns) | Total adverse (ns) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole | 9/9 | -15939901 | -16629191 | -13851706 | -6910419 | 136666867 | 0 |
| Chunks 1024 | 9/9 | -14114842 | -18430944 | -13516811 | -5502971 | 146176622 | 0 |

SakAnalytics computes the nearest-rank percentiles and matched distribution;
PythDRagoras evaluates condition predicates, xprobe observes elapsed ns, and
SSIS owns workload comparability and output equality. Conditional proportions
are observed frequencies with missing-outcome identification bounds (not
confidence intervals). The explicit exponent-2 magnitude balance is descriptive,
not a calibrated probability; zero total magnitude is undefined.

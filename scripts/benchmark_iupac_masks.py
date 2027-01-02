"""Run from repo root: python -S -m scripts.benchmark_iupac_masks.

Load a fixed pre-change reference using git; compare complete outputs before timing.
"""
import argparse, json, random, subprocess, sys, types
from pathlib import Path

from ssislib import anchor_matcher
from ssislib import load_vendored
from ssislib import streaming_matcher
from tools.benchmark_evaluation import environment, summarize_comparison

_probe = load_vendored("ssis_xprobe", "vendor/xprobe.py")

BASELINE = '5ab1885919c52c46a255c7944ef475ae8061c46d'


def reference(name, anchor_reference=None):
    module = types.ModuleType('_baseline_' + name)
    module.__file__ = name + '.py'
    sys.modules[module.__name__] = module
    code = subprocess.check_output(['git', 'show', BASELINE + ':' + name + '.py'])
    # The pre-change code imports flat top-level modules; alias the ssislib.* ones under those names meanwhile.
    missing = object()
    aliases = {key.split('.', 1)[1]: value for key, value in sys.modules.items() if key.startswith('ssislib.')}
    if name == 'streaming_matcher':
        # Streaming imports must resolve to the reference anchor module.
        aliases['anchor_matcher'] = anchor_reference
    saved = {key: sys.modules.get(key, missing) for key in aliases}
    sys.modules.update(aliases)
    try:
        exec(compile(code, module.__file__, 'exec'), module.__dict__)
    finally:
        for key, value in saved.items():
            if value is missing:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module



def replay_iupac(document):
    """Re-evaluate the historical arrays; preserve the original observations and provenance.

    The documented alternating protocol is a plan, not a per-sample execution receipt.
    Nulls are explicit missing values; shortened arrays cannot establish pairing.
    """
    repeats = document["repeats"]
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    cases = set()
    rows = []
    known_protocol = (document.get("baseline") == BASELINE and
                      document.get("seed") == 20261104 and
                      document.get("sequence_length") == 20000 and repeats == 9)
    for row in document["measurements"]:
        name = row["case"]
        if name in cases:
            raise ValueError("duplicate IUPAC case")
        cases.add(name)
        before, after = row["before_ns"], row["after_ns"]
        if len(before) != repeats or len(after) != repeats:
            raise ValueError("ambiguous sample positions; use explicit nulls")
        has_plan = known_protocol and name in ("whole", "chunks_1024")
        samples = [{"id": str(i + 1), "order": None,
                    "planned_order": list(_probe.planned_order(("before", "after"), i)) if has_plan else None,
                    "ns": {"before": before[i], "after": after[i]}}
                   for i in range(repeats)]
        rows.append({"case": name, "output_equal": row.get("output_equal"),
                     "order_evidence": "documented_plan_only" if has_plan else "unknown",
                     "samples": samples,
                     "comparison": summarize_comparison(samples, "before", "after",
                                                        include_planned=has_plan)})
    return {"schema": "ssis.iupac-paired/1", "evidence": "historical_reanalysis",
            "source_metadata": {k: v for k, v in document.items() if k != "measurements"},
            "measurements": rows}


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="re-evaluate stored historical measurement TOON or JSON")
    args = parser.parse_args(argv)
    if args.replay is not None:
        structure = load_vendored("ssis_json_structure", "vendor/json_structure.py")
        document = structure.parse_json_or_toon(args.replay.read_text(encoding="utf-8"))
        print(json.dumps(replay_iupac(document),
                         indent=2, allow_nan=False))
        return
    facts = environment()
    old_anchor = reference("anchor_matcher")
    old_stream = reference("streaming_matcher", old_anchor)
    rng = random.Random(20261104)
    text = ''.join(rng.choice('ACGT') for _ in range(20000))
    options = dict(iupac=True, strand='both', max_gap=2, max_matches=10000)
    rows = []
    for name, before, after in (
        ('whole', lambda: old_anchor.find_matches(text, 'ACR', 'YGT', **options),
         lambda: anchor_matcher.find_matches(text, 'ACR', 'YGT', **options)),
        ('chunks_1024', lambda: list(old_stream.match_chunks(
            (text[i:i+1024] for i in range(0, len(text), 1024)), 'ACR', 'YGT', **options)),
         lambda: list(streaming_matcher.match_chunks(
            (text[i:i+1024] for i in range(0, len(text), 1024)), 'ACR', 'YGT', **options))),
    ):
        if before() != after():
            raise SystemExit(f"output mismatch: {name}")
        samples = []
        calls = {"before": before, "after": after}
        for turn in range(9):
            order = _probe.planned_order(tuple(calls), turn)
            sample, results = _probe.measure_sample(str(turn + 1), order, calls)
            if results["before"] != results["after"]:
                raise SystemExit(f"output mismatch: {name} sample {turn + 1}")
            samples.append(sample)
        rows.append({"case": name, "output_equal": True, "order_evidence": "recorded",
                     "samples": samples,
                     "comparison": summarize_comparison(samples, "before", "after")})
    print(json.dumps({"schema": "ssis.iupac-paired/1", "evidence": "new_measurement",
                      "baseline": BASELINE, "environment": facts,
                      "seed": 20261104, "sequence_length": len(text), "repeats": 9,
                      "conditions": options, "anchors": ["ACR", "YGT"],
                      "warmup_calls_per_method": 1, "measurements": rows},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main(sys.argv[1:])

"""Check all ambiguity pairs against an independent set-based oracle."""
import unittest

from ssislib.anchor_matcher import find_matches
from ssislib.streaming_matcher import match_chunks

BASES = dict(zip('ACGTRYSWKMBDHVN',
                 ('A', 'C', 'G', 'T', 'AG', 'CT', 'CG', 'AT', 'GT', 'AC',
                  'CGT', 'AGT', 'ACT', 'ACG', 'ACGT')))


class IupacMaskTests(unittest.TestCase):
    def test_all_symbol_pairs_in_both_anchor_positions_and_chunk_boundary(self):
        for observed, bases in BASES.items():
            for anchor, allowed in BASES.items():
                compatible = bool(set(bases) & set(allowed))
                for text, left, right in ((observed + 'T', anchor, 'T'),
                                          ('A' + observed, 'A', anchor)):
                    with self.subTest(text=text, left=left, right=right):
                        report = find_matches(text, left, right, iupac=True)
                        self.assertEqual(len(report['matches']), int(compatible))
                        events = list(match_chunks(iter(text), left, right, iupac=True))
                        self.assertEqual([e['match'] for e in events[:-1]], report['matches'])
                        self.assertEqual(events[-1]['match_count'], int(compatible))
                        literal = find_matches(text, left, right)
                        self.assertEqual(bool(literal['matches']), text == left + right)


    def test_historical_measurement_toon_preserves_original_and_replay(self):
        import contextlib
        import hashlib
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from ssislib import load_vendored
        from scripts.benchmark_iupac_masks import main
        codec = load_vendored("ssis_json_structure", "vendor/json_structure.py")
        source = Path(__file__).resolve().parents[1] / "docs/iupac-mask-measurement.toon"
        values = codec.parse_toon(source.read_text(encoding="utf-8"))
        original = (json.dumps(values, indent=2, ensure_ascii=True) + "\n").encode()
        self.assertEqual(hashlib.sha256(original).hexdigest(),
                         "a256f1906f76b5a14bcd841b85b7fe0511f0470fa312a2932b87882b1c3303b3")
        with TemporaryDirectory() as tmp:
            json_file = Path(tmp) / "measurement.json"
            json_file.write_bytes(original)
            results = []
            for path in (source, json_file):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main(["--replay", str(path)])
                results.append(out.getvalue().encode())
            self.assertEqual(results[0], results[1])
            self.assertEqual(hashlib.sha256(results[0]).hexdigest(),
                             "d9af04b7ef07b171722ae260ee51d21aa793e2c5c6a736a9919017c381dd65be")
            for malformed in ('{"repeats": 9, "repeats": 8}', "measurements[2]:\n  - case: whole\n"):
                bad = Path(tmp) / "bad.toon"
                bad.write_text(malformed, encoding="utf-8")
                with self.assertRaises(ValueError):
                    main(["--replay", str(bad)])

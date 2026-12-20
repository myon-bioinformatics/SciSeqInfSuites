"""Explicit, fresh-cache benchmark of the existing observed-structure report.

No new renderer, coordinate codec, network policy or mandatory CI network call.
Run with the same pinned sibling PYTHONPATH as structure_report.py.
"""
import argparse, json, math, struct
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from structure_report import acquire_pdb, build_report, observed_structure_graph
from ssislib.structure_cache import load_structure_record


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def measure_structure_selection(text, *, format='cif', model=None, cutoff=4.0,
                                top=300, distance_bin=0.1, samples=6):
    """Measure standalone selection with one fresh pre-measurement observation."""
    from tools.benchmark_evaluation import environment

    conditions = environment()
    result = _measure_structure_selection(text, format=format, model=model, cutoff=cutoff,
                                          top=top, distance_bin=distance_bin, samples=samples)
    return dict(result, environment=conditions)


def _measure_structure_selection(text, *, format='cif', model=None, cutoff=4.0,
                                 top=300, distance_bin=0.1, samples=6):
    """Compare stateless graph queries with retaining one parsed structure.

    Timings exclude allocation tracing, transport and rendering. Memory is
    newly traced Python allocation, not RSS or browser/Worker heap. The input
    string and imports exist before tracing; parsed retention is reported
    separately from the allocations of a query using that retained structure.
    """
    import gc
    import sys
    import tracemalloc
    from ssislib.result_summary import integer
    from ssislib.structure_tools import geometry, parse_structure
    from ssislib import load_vendored
    from tools.benchmark_evaluation import summarize_comparison

    probe = load_vendored("ssis_xprobe", "vendor/xprobe.py")

    integer(samples, 'samples', 1)
    _require(not tracemalloc.is_tracing(), 'selection measurement requires inactive tracemalloc')

    def allocated(call):
        gc.collect()
        tracemalloc.start()
        try:
            result = call()
            gc.collect()
            retained, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, dict(retained_after_call_bytes=retained, peak_allocated_bytes=peak)

    parsed, parsing = allocated(lambda: parse_structure(text, format=format))
    options = dict(model=model, cutoff=cutoff, top=top, distance_bin=distance_bin)
    whole = geometry(parsed, **options)
    # The furthest occupied bin can contain contacts omitted by the global top.
    occupied = [i for i, count in enumerate(whole['distance_histogram']['counts']) if count]
    labels = {key: count for key, count in whole['contact_types'].items() if key != 'geometry-contact'}
    queries = {'distance_bin': dict(bin_index=occupied[-1] if occupied else 0),
               'contact_label': dict(labels=[max(labels, key=labels.get) if labels else 'geometry-contact'])}
    selections = {}
    for name, query in queries.items():
        calls = {'text': lambda: geometry(text, format=format, **options, **query),
                 'parsed': lambda: geometry(parsed, **options, **query)}
        expected = calls['parsed']()
        rows = []
        for turn in range(samples):
            row, results = probe.measure_sample(str(turn), probe.planned_order(tuple(calls), turn), calls)
            _require(results['text'] == results['parsed'] == expected,
                     'selection reports differ: ' + name)
            rows.append(row)
        memory = {}
        for method, call in calls.items():
            report, memory[method] = allocated(call)
            _require(report == expected, 'traced selection differs: ' + name)
        selections[name] = dict(query=query, listed_contacts=expected['listed_contacts'],
                                returned_contacts=len(expected['contacts']),
                                omitted_contacts=expected['omitted_contacts'],
                                report_sha256=sha256(_json_bytes(expected)).hexdigest(),
                                output_equal=True, samples=rows, memory=memory,
                                comparison=summarize_comparison(rows, 'text', 'parsed'))
    return dict(schema='ssis-structure-selection-measurement/1',
                source_sha256=parsed['source_sha256'], atom_count=len(parsed['atoms']),
                source_utf8_bytes=len(text.encode('utf-8')), source_python_bytes=sys.getsizeof(text),
                options=options, parsed_structure_memory=parsing, selections=selections,
                samples_per_selection=samples,
                timing_scope='untraced native calls; no transport, rendering or parse-cache setup',
                memory_scope='new Python allocations only; retained bytes after gc with result alive; '
                             'input string and imports excluded; cached parsed structure measured separately; '
                             'not RSS, JS/Worker heap or process totals')


def _cache_bytes(directory):
    return sum(p.stat().st_size for p in directory.glob('*.ccz'))


def _float_bits(atoms):
    return b''.join(struct.pack('>ddd', a.x, a.y, a.z) for a in atoms)


def _marker_positions(figure):
    result = {}
    for trace in figure['data']:
        if trace.get('mode') != 'markers':
            continue
        ids = trace['ids']
        _require(trace['type'] == 'scatter3d' and
                 len(ids) == len(trace['x']) == len(trace['y']) == len(trace['z']),
                 'invalid atom marker trace')
        for i, point in zip(ids, zip(trace['x'], trace['y'], trace['z'])):
            _require(i not in result, 'duplicate marker ID')
            result[i] = point
    return result


def _guide_paths(figure):
    return [t['meta'] for t in figure['data'] if t.get('meta', {}).get('kind')]


def _validate_preview(graph, manifest, figure, approx_figure, points, max_error):
    """Match molecular identities and guides; delegate the numerical metric."""
    from pythlib.coordinate_frames import coordinate_error

    ids = manifest['point_ids']
    atoms = [a for a in graph['nodes'] if a['type'] == 'Atom']
    authoritative = {a['id']: tuple(a[k] for k in 'xyz') for a in atoms}
    _require(len(atoms) == len(authoritative) and ids == list(authoritative)
             and _marker_positions(figure) == authoritative,
             'original marker coordinates or IDs changed')
    approximate = dict(zip(ids, map(tuple, points)))
    _require(len(points) == len(ids) and _marker_positions(approx_figure) == approximate
             and _guide_paths(figure) == _guide_paths(approx_figure)
             and all(t.get('ids') or t.get('meta', {}).get('kind') for t in approx_figure['data']),
             'approximate figure changed identities, guides or included contacts')
    errors = coordinate_error([authoritative[i] for i in ids], points, max_error=max_error)
    reported = manifest['error']
    _require(all(math.isclose(errors[k], reported[k], rel_tol=1e-12, abs_tol=1e-12)
                 for k in ('max_distance', 'rms_distance'))
             and len(reported['point_distances']) == len(ids)
             and all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                     for x, y in zip(errors['point_distances'], reported['point_distances'])),
             'restored preview error disagrees with manifest or threshold')
    return errors


def _storage_sizes(output, *, source_bytes, parsed_atoms, tnr1_bytes,
                   preview_atoms, tni1_bytes, manifest_bytes):
    preview_ccz = _cache_bytes(output/'preview')
    return dict(source_utf8=source_bytes, source_ccz=_cache_bytes(output/'source'),
                tnr1_packet=tnr1_bytes, parsed_xyz_binary64=24*parsed_atoms,
                parsed_ccz_total=_cache_bytes(output/'parsed'),
                preview_xyz_binary64=24*preview_atoms, tni1_packet=tni1_bytes,
                preview_ccz=preview_ccz, preview_manifest=manifest_bytes,
                preview_packet_and_manifest=tni1_bytes+manifest_bytes,
                preview_ccz_and_manifest=preview_ccz+manifest_bytes)


def _measure_manifest_storage(raw, manifest, *, coordinate_packet,
                              coordinate_ccz_bytes, source_sha256):
    """Compare byte-exact manifest representations; delegate CCZ and codecs."""
    from cccc import measure_binary_cache
    from talkcompress import (pack_numeric_rows, unpack_numeric_rows,
                              pack_numeric_dictionary_rows, unpack_numeric_dictionary_rows)

    def entry(data):
        return dict(sha256=sha256(data).hexdigest(), bytes=len(data))

    original = entry(raw)
    coordinate = entry(coordinate_packet)
    candidates = []

    def measure(method, parts):
        receipt = dict(schema='ssis-manifest-storage-comparison/1', method=method,
                       source_sha256=source_sha256, manifest=original,
                       coordinate_packet=coordinate,
                       parts={role: entry(data) for role, data in parts.items()})
        wire = _json_bytes(receipt)
        if method == 'raw-json':
            payload_bytes, receipt_bytes = len(raw), len(wire)
        else:
            stored = measure_binary_cache(parts, receipt=wire)
            payload_bytes, receipt_bytes = stored['ccz_bytes'], stored['receipt_bytes']
        candidates.append(dict(method=method, payload_bytes=payload_bytes,
                               receipt_bytes=receipt_bytes, receipt=receipt,
                               total_bytes=coordinate_ccz_bytes+payload_bytes+receipt_bytes))

    measure('raw-json', {'manifest': raw})
    measure('whole-ccz', {'manifest': raw})
    metadata = dict(manifest, error=dict(manifest['error'], point_distances=None))
    rows = [[v] for v in manifest['error']['point_distances']]
    plain = pack_numeric_rows(rows, columns=1)
    width, restored = unpack_numeric_rows(plain)
    _require(width == 1 and pack_numeric_rows(restored, columns=width) == plain,
             'manifest numeric row roundtrip mismatch')

    def reconstruct(values):
        return _json_bytes(dict(metadata, error=dict(metadata['error'],
                                                     point_distances=[row[0] for row in values])))

    split_status = 'non-byte-exact-json'
    if reconstruct(restored) == raw:
        meta = _json_bytes(metadata)
        measure('split-tnr1', {'metadata': meta, 'errors_tnr1': plain})
        dictionary, indices = pack_numeric_dictionary_rows(rows, columns=1)
        width, restored = unpack_numeric_dictionary_rows(dictionary, indices)
        _require(width == 1 and pack_numeric_rows(restored, columns=width) == plain
                 and reconstruct(restored) == raw, 'manifest dictionary roundtrip mismatch')
        measure('split-dictionary', {'metadata': meta, 'dictionary_tnr1': dictionary,
                                     'indices_tnb1': indices})
        split_status = 'verified'
    selected = min(candidates, key=lambda candidate: candidate['total_bytes'])
    return dict(schema='ssis-manifest-storage-comparison/1',
                raw_sha256=original['sha256'], raw_bytes=original['bytes'],
                coordinate_ccz_bytes=coordinate_ccz_bytes, split_status=split_status,
                candidates=candidates, preferred=selected['method'],
                selected_total_bytes=selected['total_bytes'])


def verify_saved_structure(directory, *, expected_source_sha256):
    """Read-only scientific verification of a separately verified, expanded artifact.

    Caller verifies archive identity/member integrity before expansion. No
    network, renderer, browser measurement, input cache population or repair here.
    The storage comparison delegates private staging to CaChereCyCle.
    CCZ1 restoration, numeric codecs and error metrics remain provider APIs.
    """
    from cccc import BinaryCache
    from talkcompress import pack_numeric_rows, unpack_numeric_rows, unpack_integer_rows
    from pythlib.coordinate_frames import restore_coordinate_frame
    from ssislib.structured_readers import strict_json

    root = Path(directory)

    def read(name):
        return strict_json((root/name).read_text(encoding='utf-8'))

    benchmark = read('benchmark.json')
    manifest_raw = (root/'preview.json').read_bytes()
    manifest = strict_json(manifest_raw.decode('utf-8'))
    stored_graph = read('graph.json')
    _require(benchmark['schema'] == 'ssis-structure-benchmark/1'
             and benchmark['source_sha256'] == expected_source_sha256
             and stored_graph['source_sha256'] == expected_source_sha256,
             'benchmark source identity mismatch')
    sizes = benchmark['sizes_bytes']
    source_key = sha256(benchmark['source'].encode()).hexdigest()
    source = BinaryCache(root/'source', max_bytes=8*1024*1024).restore_verified(
        source_key, sha256=expected_source_sha256, size=sizes['source_utf8'])
    record = dict(schema='structure-download/1', id=benchmark['id'],
                  format=benchmark['format'], source=benchmark['source'],
                  text=source.decode('utf-8'), sha256=expected_source_sha256)
    original, observations, _ = load_structure_record(record)
    packets = []

    def unpack(packet):
        packets.append(packet)
        return unpack_numeric_rows(packet)

    restored, repeated, hit = load_structure_record(
        record, cache=BinaryCache(root/'parsed', max_bytes=16*1024*1024),
        pack_rows=pack_numeric_rows, unpack_rows=unpack, require_cache_hit=True)
    _require(hit and len(packets) == 1 and original == restored and observations == repeated
             and _float_bits(original['atoms']) == _float_bits(restored['atoms'])
             and benchmark['parsed_atoms'] == len(original['atoms'])
             and benchmark['exact_max_error_angstrom'] == benchmark['exact_rms_error_angstrom'] == 0.,
             'parsed structure roundtrip mismatch')
    graph, paths = observed_structure_graph(original, observations, model=benchmark['model'])
    _require(json.loads(_json_bytes(graph)) == stored_graph
             and json.loads(_json_bytes(paths)) == read('backbone.json'),
             'authoritative graph or guides disagree with source')
    # The graph JSON must also preserve the exact binary64 coordinate bits.
    graph_bits = lambda g: b''.join(struct.pack('>ddd', *(a[k] for k in 'xyz'))
                                  for a in g['nodes'] if a['type'] == 'Atom')
    _require(graph_bits(graph) == graph_bits(stored_graph), 'graph coordinate bits changed')
    _require(manifest['unit'] == 'angstrom'
             and manifest['coordinate_status'] == 'approximate-preview'
             and manifest['step'] == benchmark['step_angstrom']
             and manifest['max_allowed_error'] == benchmark['max_allowed_error_angstrom'],
             'preview frame contract mismatch')
    digest = manifest['packet_sha256']
    packet = BinaryCache(root/'preview').restore_verified(
        digest, sha256=digest, size=manifest['packet_bytes'])
    _require((root/'preview.tni').read_bytes() == packet, 'preview packet changed')
    width, rows = unpack_integer_rows(packet)
    _require(width == manifest['rank'] and len(rows) == len(manifest['point_ids'])
             == benchmark['preview_atoms'], 'preview packet shape changed')
    points = restore_coordinate_frame(manifest['origin'], manifest['basis'], rows, step=manifest['step'])
    errors = _validate_preview(graph, manifest, read('figure.json'), read('preview-figure.json'),
                               points, benchmark['max_allowed_error_angstrom'])
    _require(all(math.isclose(errors[key], benchmark[field], rel_tol=1e-12, abs_tol=1e-12)
                 for key, field in (('max_distance', 'preview_max_error_angstrom'),
                                    ('rms_distance', 'preview_rms_error_angstrom'))),
             'benchmark preview error mismatch')
    measured = _storage_sizes(root, source_bytes=len(source), parsed_atoms=len(original['atoms']),
                              tnr1_bytes=len(packets[0]), preview_atoms=len(points),
                              tni1_bytes=len(packet), manifest_bytes=(root/'preview.json').stat().st_size)
    names = ('graph.json', 'backbone.json', 'figure.json', 'preview-figure.json',
             'preview.json', 'preview.tni', 'structure.html')
    _require(measured == sizes and
             {name: (root/name).stat().st_size for name in names} == benchmark['artifacts_bytes'],
             'benchmark storage measurements mismatch')
    return dict(schema='ssis-structure-verification/1', status='verified',
                source_sha256=expected_source_sha256, parsed_atoms=len(original['atoms']),
                preview_atoms=len(points), exact_max_error_angstrom=0.,
                exact_rms_error_angstrom=0., preview_max_error_angstrom=errors['max_distance'],
                preview_rms_error_angstrom=errors['rms_distance'], sizes_bytes=measured,
                manifest_storage=_measure_manifest_storage(
                    manifest_raw, manifest, coordinate_packet=packet,
                    coordinate_ccz_bytes=measured['preview_ccz'],
                    source_sha256=expected_source_sha256),
                browser_render_status='not measured or verified by this scientific adapter')


def benchmark(identifier, output, *, format='cif', step=.01, max_error=.01):
    """Measure one cold/warm pair; require a new output/cache directory."""
    from cccc import BinaryCache
    from talkcompress import pack_numeric_rows, unpack_numeric_rows, unpack_integer_rows
    from pythlib.coordinate_frames import restore_coordinate_frame

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    source_dir = output / 'source'
    parsed_dir = output / 'parsed'
    preview_dir = output / 'preview'
    source_cache = BinaryCache(source_dir, max_bytes=8*1024*1024)
    parsed_cache = BinaryCache(parsed_dir, max_bytes=16*1024*1024)
    preview_cache = BinaryCache(preview_dir)
    seconds, packet_sizes = {}, {}
    from tools.benchmark_evaluation import environment

    conditions = environment()

    def timed(name, operation):
        start = perf_counter()
        value = operation()
        seconds[name] = perf_counter() - start
        return value

    record = timed('acquire_cold_with_ccz_write',
                   lambda: acquire_pdb(identifier, source_cache, format=format))
    repeated = timed('acquire_offline_ccz_read',
                     lambda: acquire_pdb(identifier, source_cache, format=format, offline=True))
    raw = record['text'].encode('utf-8')
    key = sha256(record['source'].encode()).hexdigest()
    _require(record == repeated and source_cache[key] == raw
             and sha256(raw).hexdigest() == record['sha256'], 'source roundtrip mismatch')

    def pack_rows(rows, *, columns):
        packet = timed('tnr1_pack', lambda: pack_numeric_rows(rows, columns=columns))
        packet_sizes['tnr1_packet'] = len(packet)
        return packet

    def unpack_rows(packet):
        return timed('tnr1_unpack', lambda: unpack_numeric_rows(packet))

    codecs = dict(pack_rows=pack_rows, unpack_rows=unpack_rows)
    original, observations, miss = timed('parsed_cache_cold', lambda: load_structure_record(
        record, cache=parsed_cache, **codecs))
    restored, repeated_observations, hit = timed('parsed_cache_warm',
        lambda: load_structure_record(repeated, cache=parsed_cache, **codecs))
    bits = _float_bits(original['atoms'])
    _require(not miss and hit and original == restored and observations == repeated_observations
             and bits == _float_bits(restored['atoms']), 'parsed cache roundtrip mismatch')

    # Reuse the molecule viewer's provider entry points with the observed
    # graph's cutoff. Keep the benchmark bounded and avoid persistent caches.
    from ssislib.structure_tools import element_composition, geometry, structure_analysis
    options = dict(cutoff=3.0, distance_bin=0.1, top=300)
    separate = timed('composition_geometry_separate', lambda: {
        'composition': element_composition(record['text'], format=format),
        'geometry': geometry(record['text'], format=format, **options)})
    shared = timed('composition_geometry_shared', lambda: structure_analysis(
        record['text'], format=format, **options))
    _require(shared == separate and shared['composition']['source_sha256'] == record['sha256']
             and shared['geometry']['source_sha256'] == record['sha256'],
             'shared analysis disagrees with separate reports or source')
    report_geometry = shared['geometry']
    analysis = dict(element_counts=shared['composition']['element_counts'],
                    atom_count=shared['composition']['atom_count'],
                    cutoff_angstrom=options['cutoff'], top=options['top'],
                    contact_count=report_geometry['contact_count'],
                    listed_contacts=len(report_geometry['contacts']),
                    omitted_contacts=report_geometry['omitted_contacts'],
                    source_sha256=record['sha256'])
    del separate, shared, report_geometry
    selection = _measure_structure_selection(record['text'], format=format)

    exact = timed('report_exact_warm', lambda: build_report(record, parsed_cache=parsed_cache))
    report = timed('report_with_preview_warm', lambda: build_report(
        repeated, parsed_cache=parsed_cache, preview_options=dict(step=step, max_error=max_error)))
    _require(exact[:4] == report[:4], 'preview changed authoritative graph, guides or figure')
    graph, paths, figure, _, page, preview = report
    manifest, packet, approx_figure = preview
    ids = manifest['point_ids']
    digest = manifest['packet_sha256']
    timed('preview_ccz_write', lambda: preview_cache.__setitem__(digest, packet))
    saved = timed('preview_ccz_read', lambda: preview_cache[digest])
    _require(saved == packet and sha256(saved).hexdigest() == digest, 'preview packet changed')
    width, rows = timed('tni1_unpack', lambda: unpack_integer_rows(saved))
    _require(width == manifest['rank'] and len(rows) == len(ids), 'preview packet shape changed')
    points = timed('preview_frame_restore', lambda: restore_coordinate_frame(
        manifest['origin'], manifest['basis'], rows, step=manifest['step']))
    errors = _validate_preview(graph, manifest, figure, approx_figure, points, max_error)
    maximum, rms = errors['max_distance'], errors['rms_distance']
    _require('provider["renderFigure"]' in page and 'coordinate-preview' in page, 'missing Plotly module mounts')

    artifacts = {'graph.json': _json_bytes(graph), 'backbone.json': _json_bytes(paths),
                 'figure.json': _json_bytes(figure), 'preview-figure.json': _json_bytes(approx_figure),
                 'preview.json': _json_bytes(manifest), 'preview.tni': packet,
                 'structure.html': page.encode('utf-8')}
    for name, content in artifacts.items():
        (output/name).write_bytes(content)
    sizes = _storage_sizes(output, source_bytes=len(raw), parsed_atoms=len(original['atoms']),
                           tnr1_bytes=packet_sizes['tnr1_packet'], preview_atoms=len(ids),
                           tni1_bytes=len(packet), manifest_bytes=len(artifacts['preview.json']))
    result = dict(schema='ssis-structure-benchmark/1', id=record['id'], format=format,
                  source=record['source'], source_sha256=record['sha256'], model=graph['model'],
                  parsed_atoms=len(original['atoms']), preview_atoms=len(ids),
                  basis='identity', step_angstrom=step, max_allowed_error_angstrom=max_error,
                  exact_max_error_angstrom=0., exact_rms_error_angstrom=0.,
                  preview_max_error_angstrom=maximum, preview_rms_error_angstrom=rms,
                  sizes_bytes=sizes, seconds=seconds, analysis=analysis, selection=selection,
                  artifacts_bytes={name: len(content) for name,content in artifacts.items()},
                  environment=conditions, samples=1,
                  browser_render_seconds=None, browser_render_status='not measured')
    (output/'benchmark.json').write_bytes(_json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pdb')
    mode.add_argument('--verify-directory', type=Path, help='separately verified and expanded artifact')
    parser.add_argument('--expected-source-sha256')
    parser.add_argument('--format', choices=('cif', 'pdb'), default='cif')
    parser.add_argument('--out', type=Path, help='new directory, including fresh caches')
    parser.add_argument('--preview-step', type=float, default=.01)
    parser.add_argument('--preview-max-error', type=float, default=.01)
    args = parser.parse_args()
    if args.verify_directory is not None:
        if args.expected_source_sha256 is None or args.out is not None:
            parser.error('--verify-directory requires --expected-source-sha256 and no --out')
        result = verify_saved_structure(args.verify_directory,
                                        expected_source_sha256=args.expected_source_sha256)
    else:
        if args.out is None or args.expected_source_sha256 is not None:
            parser.error('--pdb requires --out and no --expected-source-sha256')
        result = benchmark(args.pdb, args.out, format=args.format,
                           step=args.preview_step, max_error=args.preview_max_error)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()

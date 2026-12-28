"""Opt-in integration test with the real sibling APIs and synthetic PDB."""
import hashlib
from html import unescape
import json
import re
import unittest

from structure_report import (build_report, acquire_pdb, build_dna_report,
                              build_protein_report, protein_schematic_figure)


def pdb_line(i, atom, res, chain, number, x, y):
    return (f'ATOM  {i:5d} {atom:^4s} {res:>3s} {chain}{number:4d}    '
            f'{x:8.3f}{y:8.3f}{0.:8.3f}{1.:6.2f}{20.:6.2f}          {"C":>2s}')


class StructureReportTest(unittest.TestCase):
    def test_selection_environment_is_forwarded_once_outside_measurements(self):
        import tracemalloc
        from unittest.mock import patch
        from ssislib import load_vendored
        from structure_benchmark import measure_structure_selection
        from tools import benchmark_evaluation

        observed = benchmark_evaluation.environment()
        observed['resources']['memory_available_bytes'] = None
        observed['resources']['swap_total_bytes'] = 0
        probe = load_vendored('ssis_xprobe', 'vendor/xprobe.py')
        timed_call = probe.timed_call
        timing = False
        observed_before_timing = False

        def timed(call):
            nonlocal timing
            self.assertTrue(observed_before_timing)
            timing = True
            try:
                return timed_call(call)
            finally:
                timing = False

        def observe():
            nonlocal observed_before_timing
            self.assertFalse(timing)
            self.assertFalse(tracemalloc.is_tracing())
            observed_before_timing = True
            return observed

        text = '\n'.join([pdb_line(1, 'CA', 'ALA', 'A', 1, 0., 0.),
                          pdb_line(2, 'CA', 'GLY', 'B', 2, 1., 0.)]) + '\n'
        with (patch.object(benchmark_evaluation, 'environment', side_effect=observe) as observation,
              patch.object(probe, 'timed_call', side_effect=timed)):
            measured = measure_structure_selection(text, format='pdb', samples=1)
        observation.assert_called_once_with()
        self.assertIs(measured['environment'], observed)
        self.assertIsNone(measured['environment']['resources']['memory_available_bytes'])
        self.assertEqual(measured['environment']['resources']['swap_total_bytes'], 0)
        self.assertFalse({'python', 'platform'} & measured.keys())

    def test_graph_selection_measurement_preserves_omitted_contacts_and_coordinates(self):
        import sys
        import tracemalloc
        from ssislib.structure_tools import geometry
        from structure_benchmark import measure_structure_selection, _json_bytes

        text = '\n'.join([pdb_line(1, 'CA', 'ALA', 'A', 1, 0., 0.),
                          pdb_line(2, 'CA', 'GLY', 'B', 2, 1., 0.),
                          pdb_line(3, 'CA', 'GLY', 'A', 3, 3.9, 0.)]) + '\n'
        measured = measure_structure_selection(text, format='pdb', top=1, distance_bin=.5, samples=2)
        self.assertEqual(measured['source_sha256'], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(measured['atom_count'], 3)
        self.assertEqual(measured['source_utf8_bytes'], len(text.encode()))
        self.assertEqual(measured['source_python_bytes'], sys.getsizeof(text))
        self.assertIn('input string and imports excluded', measured['memory_scope'])
        self.assertIn('no transport, rendering', measured['timing_scope'])
        memory = [measured['parsed_structure_memory']]
        whole = geometry(text, format='pdb', **measured['options'])
        for name, selection in measured['selections'].items():
            expected = geometry(text, format='pdb', **measured['options'], **selection['query'])
            self.assertEqual(selection['report_sha256'], hashlib.sha256(_json_bytes(expected)).hexdigest())
            self.assertTrue(selection['output_equal'])
            self.assertEqual(selection['listed_contacts'], expected['listed_contacts'])
            self.assertEqual(selection['returned_contacts'], len(expected['contacts']))
            self.assertEqual(selection['omitted_contacts'], expected['omitted_contacts'])
            self.assertEqual([row['order'] for row in selection['samples']],
                             [['text', 'parsed'], ['parsed', 'text']])
            self.assertEqual(selection['comparison']['paired']['matched_pairs'], 2)
            self.assertTrue(all(type(ns) is int and ns >= 0
                                for row in selection['samples'] for ns in row['ns'].values()))
            memory.extend(selection['memory'].values())
            if name == 'distance_bin':
                self.assertEqual(selection['query'], {'bin_index': 7})
                self.assertNotEqual(expected['contacts'], whole['contacts'])
                self.assertEqual(expected['contacts'][0]['atoms'], [0, 2])
                self.assertEqual(expected['atom_references']['2']['x'], 3.9)
                self.assertEqual(expected['atom_references']['0']['model'], '1')
        for row in memory:
            self.assertGreater(row['retained_after_call_bytes'], 0)
            self.assertGreaterEqual(row['peak_allocated_bytes'], row['retained_after_call_bytes'])
        self.assertFalse(tracemalloc.is_tracing())

    def test_graph_selection_measurement_rejects_coordinate_drift_and_cleans_up_tracing(self):
        import tracemalloc
        from unittest.mock import patch
        from ssislib.structure_tools import geometry
        from structure_benchmark import measure_structure_selection

        text = '\n'.join([pdb_line(1, 'CA', 'ALA', 'A', 1, 0., 0.),
                          pdb_line(2, 'CA', 'GLY', 'B', 2, 1., 0.)]) + '\n'

        def changed(structure, **options):
            result = geometry(structure, **options)
            if not isinstance(structure, str) and 'bin_index' in options:
                result['atom_references']['0']['x'] = 100.
            return result

        with patch('ssislib.structure_tools.geometry', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'selection reports differ'):
                measure_structure_selection(text, format='pdb', samples=2)
        with self.assertRaisesRegex(ValueError, 'no supported atomic coordinates'):
            measure_structure_selection('', format='pdb', samples=2)
        self.assertFalse(tracemalloc.is_tracing())
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(ValueError, 'requires inactive tracemalloc'):
                measure_structure_selection(text, format='pdb', samples=2)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()

    def test_four_provider_report(self):
        from pswlib.shared import UI_FONT  # 🧩 #710: UI_FONT lives in pswlib/shared.py
        data = '\n'.join([pdb_line(1, 'CA', 'ALA', 'A', 1, 0., 0.),
                          pdb_line(2, 'CA', 'GLY', 'A', 2, 3.8, 0.),
                          pdb_line(3, "C4'", 'DA', 'E', 1, 0., 5.),
                          pdb_line(4, "C4'", 'DT', 'E', 2, 6., 5.),
                          pdb_line(5, "C4'", 'DT', 'F', 1, 0., 9.),
                          pdb_line(6, "C4'", 'DA', 'F', 2, 6., 9.)]) + '\n'
        record = dict(schema='structure-download/1', id='synthetic', format='pdb',
                      text=data, source='fixture', sha256=hashlib.sha256(data.encode()).hexdigest())
        graph, paths, figure, table, page, preview = build_report(record)
        self.assertIsNone(preview)
        self.assertEqual(graph['source_sha256'], record['sha256'])
        self.assertEqual([p['atom_ids'] for p in paths],
                         [['a0', 'a1'], ['a2', 'a3'], ['a4', 'a5']])
        self.assertIn('Guide points', table)
        mounts = [json.loads(unescape(value)) for value in re.findall(r'data-pswb-args="([^"]+)"', page)]
        self.assertEqual(mounts[0], [figure, {'layout': {'height': 650, 'font': {'family': UI_FONT}}}])
        self.assertEqual(mounts[1][1], {'layout': {'height': 360}})
        self.assertEqual(page.count('class="ui-panel"'), 2)
        self.assertEqual(page.count('provider["renderFigure"]'), 2)
        self.assertIn('./assets/plotly.js', page)
        self.assertNotIn('Plotly.newPlot', page)
        self.assertNotIn('cdn.plot.ly', page)
        self.assertEqual(sum(graph['distance_histogram']['counts']), graph['contact_count'])   # 📏 every contact, before top
        self.assertEqual(len(graph['distance_histogram']['counts']), 30)                        # 3 Å in 0.1 Å bins
        self.assertIn('id="contact-distances"', page)
        self.assertEqual([b['label'] for b in figure['layout']['updatemenus'][0]['buttons']],
                         ['All polymer guides', 'DNA only',
                          'PROTEIN only', 'All atoms + guides'])
        self.assertEqual({t['meta']['chain'] for t in figure['data'] if t.get('meta', {}).get('kind')},
                         {'A', 'E', 'F'})
        with self.assertRaises(ValueError):
            build_report(dict(record, sha256='wrong'))


    def test_offline_cache_hit_and_miss(self):
        from cccc import BinaryCache
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as root:
            cache = BinaryCache(root)
            url = 'https://files.rcsb.org/download/3KMD.cif'
            cache[hashlib.sha256(url.encode()).hexdigest()] = b'data_fixture\n'
            result = acquire_pdb('3KMD', cache, offline=True)
            self.assertEqual(result['text'], 'data_fixture\n')
            with self.assertRaises(ValueError):
                acquire_pdb('1CRN', cache, offline=True)


    def test_explicit_vacuum_and_missingness_gate(self):
        lines = [pdb_line(1, 'CA', 'ALA', 'A', 1, 0., 0.),
                 pdb_line(2, 'CA', 'GLY', 'A', 2, 3.8, 0.)]
        def receipt(text):
            return dict(schema='structure-download/1', id='synthetic',
                        format='pdb', text=text, source='fixture',
                        sha256=hashlib.sha256(text.encode()).hexdigest())
        parameters = dict(schema='vacuum-forcefield/1', sites=[
            dict(atom_id='1', charge_e=0.1, sigma_nm=0.3, epsilon_kj_mol=0.),
            dict(atom_id='2', charge_e=-0.1, sigma_nm=0.3, epsilon_kj_mol=0.),
        ])
        record = receipt('\n'.join(lines) + '\n')
        graph, *_ = build_report(record, parameters=parameters)
        evaluation = graph['vacuum_evaluation']
        self.assertAlmostEqual(evaluation['energy_kj_mol']['total'],
                               -138.935458 * 0.01 / 0.38)
        self.assertIn('observed atoms only', evaluation['observation_scope'])
        partial = receipt('REMARK 465     GLY A   3\n' + record['text'])
        with self.assertRaisesRegex(ValueError, 'missingness'):
            build_report(partial, parameters=parameters)
        graph, *_ = build_report(partial, parameters=parameters, allow_partial=True)
        self.assertIn('vacuum_evaluation', graph)
        zero_line = lines[0][:54] + '  0.00' + lines[0][60:]
        zero = receipt(zero_line + '\n' + lines[1] + '\n')
        graph, paths, *_ = build_report(zero)
        self.assertEqual([p['atom_ids'] for p in paths], [['a1']])
        self.assertEqual(graph['observations']['zero_occupancy_atoms'][0]['source_atom_id'], '1')
        with self.assertRaisesRegex(ValueError, 'occupancy'):
            build_report(zero, parameters=parameters, allow_partial=True)


    def test_parsed_cache_reuses_exact_numeric_rows_without_reparse(self):
        from cccc import BinaryCache
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        source = '\n'.join([pdb_line(1, 'CA', 'ALA', 'A', 1, -0., 0.),
                            pdb_line(2, 'CA', 'GLY', 'A', 2, 3.8, 0.)]) + '\n'
        record = dict(schema='structure-download/1', id='fixture', format='pdb',
                      text=source, source='fixture',
                      sha256=hashlib.sha256(source.encode()).hexdigest())
        with TemporaryDirectory() as root:
            cache = BinaryCache(root)
            initial = build_report(record, parsed_cache=cache)
            with patch('ssislib.structure_cache.parse_structure', side_effect=AssertionError('reparse')), \
                    patch('ssislib.structure_cache.structure_observations', side_effect=AssertionError('rescan')):
                repeated = build_report(record, parsed_cache=cache)
            self.assertEqual(initial, repeated)
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                build_report(dict(record, sha256='wrong'), parsed_cache=cache)


    def test_ideal_dna_preview_preserves_topology_and_integer_packet(self):
        from talkcompress import unpack_integer_rows
        from pythlib.coordinate_frames import restore_coordinate_frame
        from hashlib import sha256
        import math
        model, figure, table, page, preview = build_dna_report(
            'ACGTACGT', preview_options=dict(step=.01,max_error=.01))
        self.assertEqual(model['coordinate_status'],'idealized')
        self.assertEqual(model['sequences_5to3']['B'],'ACGTACGT')
        manifest, packet, approximate = preview
        self.assertEqual(manifest['packet_sha256'],sha256(packet).hexdigest())
        width, rows = unpack_integer_rows(packet)
        self.assertEqual(width,3)
        self.assertEqual(manifest['point_ids'],model['nodes'])
        restored = restore_coordinate_frame(manifest['origin'],manifest['basis'],
                                            rows,step=manifest['step'])
        original = [model['positions'][i] for i in model['nodes']]
        self.assertLessEqual(max(math.dist(a,b) for a,b in zip(original,restored)),.01)
        marks = next(t for t in approximate['data'] if t.get('ids'))
        self.assertEqual(marks['ids'],model['nodes'])
        self.assertEqual(list(zip(marks['x'],marks['y'],marks['z'])),list(map(tuple,restored)))
        def edges(spec):
            return [e for trace in spec['data'] if trace.get('mode')=='lines'
                    for e in trace['meta']['edges']]
        self.assertCountEqual(edges(figure),model['backbone_guides']+model['base_pair_guides'])
        self.assertEqual(edges(figure),edges(approximate))
        self.assertIn('Approximate preview',page)
        self.assertIn('not atomic coordinates',page)
        self.assertIn('Strand',table)
        with self.assertRaisesRegex(ValueError,'exceeds requested max error'):
            build_dna_report('ACGT',preview_options=dict(step=.1,max_error=0))

    def test_coordinate_preview_uses_provider_error_gate_before_packing(self):
        from unittest.mock import patch
        from structure_report import coordinate_preview
        from pythlib.coordinate_frames import approximate_coordinates

        ids = ["a", "b"]
        positions = {"a": [0., 0.], "b": [1., 1.]}
        before = {key: row[:] for key, row in positions.items()}
        with patch("pythlib.coordinate_frames.approximate_coordinates",
                   wraps=approximate_coordinates) as provider:
            with patch("talkcompress.pack_integer_rows") as pack:
                with self.assertRaisesRegex(ValueError, "exceeds requested max error"):
                    coordinate_preview(ids, positions, step=1., rank=1, max_error=0.)
                pack.assert_not_called()
            provider.assert_called_once_with([positions[key] for key in ids],
                                             step=1., basis="identity", rank=1, max_error=0.)
        manifest, packet, restored = coordinate_preview(ids, positions, step=1., rank=1, max_error=1.)
        self.assertEqual(manifest["error"]["max_distance"], 1.)
        self.assertEqual(manifest["max_allowed_error"], 1.)
        self.assertTrue(packet)
        self.assertEqual(restored, {"a": [0., 0.], "b": [1., 0.]})
        self.assertEqual(positions, before)

    def test_observed_preview_leaves_source_and_vacuum_unchanged(self):
        source = '\n'.join([pdb_line(1,'CA','ALA','A',1,.123,0.),
                            pdb_line(2,'CA','GLY','A',2,3.923,0.)])+'\n'
        record = dict(schema='structure-download/1',id='fixture',format='pdb',
                      text=source,source='fixture',sha256=hashlib.sha256(source.encode()).hexdigest())
        params = dict(schema='vacuum-forcefield/1',sites=[
            dict(atom_id='1',charge_e=.1,sigma_nm=.3,epsilon_kj_mol=0.),
            dict(atom_id='2',charge_e=-.1,sigma_nm=.3,epsilon_kj_mol=0.)])
        original = build_report(record,parameters=params)
        observed = build_report(record,parameters=params,preview_options=dict(step=.1))
        self.assertEqual(original[:4],observed[:4])
        manifest, packet, figure = observed[-1]
        self.assertEqual(manifest['point_ids'],['a0','a1'])
        self.assertGreater(manifest['error']['max_distance'],0.)
        self.assertIn('Approximate',figure['layout']['title']['text'])


    def test_protein_template_geometry_and_preview(self):
        import math
        from ssislib.ideal_protein import ideal_protein_backbone, BACKBONE_TEMPLATE
        model,figure,table,page,preview=build_protein_report(
            'AGP',preview_options=dict(step=.01,max_error=.01),littlebit_rank=1)
        self.assertEqual(len(model['nodes']),12)
        self.assertEqual(len(model['template_bonds']),11)
        self.assertEqual(len(model['backbone_guides']),2)
        self.assertEqual(model['coordinate_status'],'idealized')
        self.assertEqual([a['residue'] for a in model['atoms'][::4]],['ALA','GLY','PRO'])
        for i in range(1,4):
            positions=model['positions']
            for first,last,key in (('N','CA','N_CA'),('CA','C','CA_C'),('C','O','C_O')):
                self.assertAlmostEqual(math.dist(positions[f'A:{i}:{first}'],positions[f'A:{i}:{last}']),BACKBONE_TEMPLATE[key])
            if i>1:
                self.assertAlmostEqual(math.dist(positions[f'A:{i-1}:C'],positions[f'A:{i}:N']),BACKBONE_TEMPLATE['C_N'])
        self.assertEqual(model['positions'],ideal_protein_backbone('AGP')['positions'])
        self.assertEqual(preview[0]['point_ids'],model['nodes'])
        self.assertLessEqual(preview[0]['error']['max_distance'],.01)
        self.assertEqual(model['littlebit_preview']['point_ids'],model['nodes'])
        self.assertIn('not a predicted fold',page)
        self.assertIn('LittleBit candidate',page)
        self.assertIn('Side chains',table)
        for bad in ('','AX','agp'):
            with self.assertRaises(ValueError):
                ideal_protein_backbone(bad)
        with self.assertRaises(ValueError):
            ideal_protein_backbone('AGP',phi_deg=[-60.])

    def test_protein_schematic_reuses_template_topology(self):
        from copy import deepcopy
        import json
        from ssislib.ideal_protein import ideal_protein_backbone
        model = ideal_protein_backbone('AGPV')
        original = deepcopy(model)
        spec = protein_schematic_figure(model)
        self.assertEqual(model, original)
        self.assertEqual(json.loads(json.dumps(spec, allow_nan=False)), spec)
        self.assertEqual(spec['layout']['meta']['coordinate_status'], 'schematic')
        marks = next(t for t in spec['data'] if t.get('ids'))
        self.assertEqual(marks['ids'], model['nodes'][:12])
        self.assertEqual(marks['text'], ['N', 'Cα', 'C', 'O'] * 3)
        self.assertEqual([a['text'] for a in spec['layout']['annotations']],
                         ['ALA 1', 'GLY 2', 'PRO 3'])
        meta = spec['layout']['meta']
        bonds = [e for e in model['template_bonds'] if set(e) <= set(marks['ids'])]
        self.assertEqual(meta['template_bonds'], bonds)
        self.assertEqual(len(bonds), 11)
        self.assertIn(['A:1:C', 'A:2:N'], bonds)
        self.assertIn(['A:2:C', 'A:3:N'], bonds)
        self.assertEqual(meta['formal_display_orders'].count(2), 3)
        self.assertEqual(meta['template_bond_details'], [
            d for d in model['template_bond_details'] if set(d['atoms']) <= set(marks['ids'])])
        self.assertEqual([d['atoms'] for d in model['template_bond_details']], model['template_bonds'])
        from pythlib.coordinate_frames import restore_coordinate_frame
        frame = meta['display_frame']
        self.assertEqual(frame['basis'], [[1., 0.], [0., 1.]])
        self.assertEqual(restore_coordinate_frame(**frame), [list(p) for p in zip(marks['x'], marks['y'])])
        display = [e for t in spec['data'] if t.get('mode') == 'lines'
                   for e in t['meta']['edges']]
        self.assertEqual(len(display), 14)
        self.assertCountEqual(display, [e for e, order in zip(bonds, meta['formal_display_orders'])
                                        for _ in range(order)])
        self.assertEqual(marks['type'], 'scatter')
        self.assertEqual(marks['x'][:4], [0., 1., 2., 2.5])
        self.assertNotEqual(list(zip(marks['x'], marks['y'])),
                            [model['positions'][i][:2] for i in marks['ids']])
        tail = protein_schematic_figure(model, start=4)
        self.assertEqual(tail['layout']['meta']['residue_count'], 1)
        self.assertEqual(tail['layout']['meta']['template_bonds'], model['template_bonds'][-4:-1])
        for kwargs in ({'start': 0}, {'start': 5}, {'count': 0},
                       {'start': 4, 'count': 2}, {'count': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                protein_schematic_figure(model, **kwargs)
        _, _, _, page, _ = build_protein_report('AGP')
        self.assertIn('protein-schematic', page)
        self.assertIn('schematic layout, not a projection', page)

    def test_p53_full_sequence_as_initial_backbone(self):
        from pathlib import Path
        from ssislib.ideal_protein import ideal_protein_backbone,read_protein_fasta
        sequence=read_protein_fasta(Path(__file__).with_name('p53-canonical.fasta'))
        self.assertEqual(len(sequence),393)
        model=ideal_protein_backbone(sequence)
        self.assertEqual(model['sequence_sha256'],'e3ca60f18e3b6e98986ad6749215ee3b7a3abc09c191675213d1f243c035c9a3')
        self.assertEqual(len(model['nodes']),1572)
        self.assertEqual(len(model['template_bonds']),1571)
        self.assertEqual(len(model['backbone_guides']),392)

    def test_missing_carbonyl_is_candidate_only(self):
        import math
        from copy import deepcopy
        from ssislib.ideal_protein import ideal_protein_backbone,propose_missing_backbone_oxygen
        model=ideal_protein_backbone('AG')
        graph=dict(schema='structure-graph/1',unit='angstrom',model='1',
                   source_sha256='fixture',nodes=[])
        for atom in model['atoms']:
            if atom['id']=='A:1:O':
                continue
            graph['nodes'].append(dict(atom,type='Atom',model='1',source_atom_id=atom['id'],
                                       altloc='',hetero=False,**dict(zip('xyz',model['positions'][atom['id']]))))
        observations=dict(schema='structure-observations/1',source_sha256='fixture',
                          zero_occupancy_atoms=[],unknown_occupancy_atoms=[])
        request=[dict(chain='A',residue_id='1',residue='ALA')]
        original=deepcopy(graph)
        candidate=propose_missing_backbone_oxygen(graph,observations,request)['candidates'][0]
        self.assertEqual(candidate['status'],'candidate')
        self.assertEqual(graph,original)
        self.assertLess(math.dist(candidate['position_angstrom'],model['positions']['A:1:O']),1e-10)
        self.assertEqual(propose_missing_backbone_oxygen(graph,observations,
                         [dict(chain='A',residue_id='2',residue='GLY')])['candidates'][0]['status'],'unresolved')
        next_n=next(a for a in graph['nodes'] if a['id']=='A:2:N')
        observations['zero_occupancy_atoms']=[next_n]
        self.assertEqual(propose_missing_backbone_oxygen(graph,observations,request)['candidates'][0]['reason'],'unresolved-anchor')


    def test_protein_backbone_cli_matches_api(self):
        import json
        import subprocess
        import sys
        from pathlib import Path
        from ssislib.ideal_protein import ideal_protein_backbone
        root=Path(__file__).resolve().parents[1]
        run=subprocess.run([sys.executable,'-S',str(root/'ssis.py'),'protein-backbone','AGP'],
                           cwd=root,capture_output=True,text=True,check=True,timeout=20)
        self.assertEqual(json.loads(run.stdout),ideal_protein_backbone('AGP'))


    def test_ccd_bank_cached_all_twenty_and_sidechain_report(self):
        # Synthetic geometry for transport and topology only, never a
        # substitute for the live CCD reference conformations.
        from ssislib.protein_templates import (residue_topology, acquire_template_bank,
                                             ideal_protein_heavy)
        from ssislib.ideal_protein import ideal_protein_backbone
        from ssislib.protein_residues import CANONICAL, RESIDUES
        from cccc import BinaryCache
        from tempfile import TemporaryDirectory
        from copy import deepcopy
        import math
        sequence='ACDEFGHIKLMNPQRSTVWY'
        by_residue={RESIDUES[c].name3.upper():c for c in CANONICAL}
        sources={}
        for code in sequence:
            residue=RESIDUES[code].name3.upper()
            names,bonds=residue_topology(code)
            backbone=ideal_protein_backbone(code)
            pos={name:backbone['positions']['A:1:'+name] for name in ('N','CA','C','O')}
            side=sorted(names-set(pos))
            for i,name in enumerate(side):
                theta=math.tau*i/len(side)
                pos[name]=[pos['CA'][0],1.4*math.cos(theta),1.4*math.sin(theta)]
            fields=['comp_id','atom_id','type_symbol','pdbx_stereo_config']+[
                'pdbx_model_Cartn_'+axis+'_ideal' for axis in 'xyz']
            lines=['data_'+residue,'loop_']+['_chem_comp_atom.'+f for f in fields]
            for name in sorted(names):
                lines.append(' '.join([residue,name,name[0],'N',*(str(v) for v in pos[name])]))
            lines+=['#','loop_']+['_chem_comp_bond.'+f for f in
                       ('comp_id','atom_id_1','atom_id_2','value_order','pdbx_aromatic_flag')]
            lines += [' '.join([residue,a,b,'DOUB' if {a,b}=={'C','O'} else 'SING',
                                'Y' if code=='W' and {a,b}=={'CE2','CZ2'} else 'N'])
                      for a,b in sorted(bonds)]
            sources[residue]=('\n'.join(lines)+'\n#\n').encode()
        requests=[]
        def transport(url,**kwargs):
            residue=url.rsplit('/',1)[1].removesuffix('.cif')
            requests.append(residue)
            return sources[residue]
        with TemporaryDirectory() as root:
            cache=BinaryCache(root)
            bank=acquire_template_bank(cache=cache,transport=transport)
            self.assertCountEqual(requests,by_residue)
            self.assertEqual(bank,acquire_template_bank(cache=cache,offline=True))
            self.assertEqual(len(requests),20)
            with TemporaryDirectory() as empty:
                with self.assertRaisesRegex(ValueError,'offline CCD cache miss'):
                    acquire_template_bank(cache=BinaryCache(empty),offline=True)
        original=ideal_protein_backbone(sequence)
        model,figure,table,page,preview=build_protein_report(
            sequence,ccd_bank=bank,preview_options=dict(step=.01,max_error=.01))
        self.assertEqual(model['schema'],'ideal-protein-heavy/1')
        self.assertEqual(model['nodes'][:len(original['nodes'])],original['nodes'])
        self.assertEqual({i:model['positions'][i] for i in original['nodes']},original['positions'])
        self.assertEqual(len(model['nodes']),167)
        self.assertEqual(len(set(model['nodes'])),len(model['nodes']))
        self.assertEqual(len(model['template_bonds']),len(model['template_bond_details']))
        self.assertIn(['A:13:CD','A:13:N'],model['template_bonds'])
        aromatic=[b for b in model['template_bond_details'] if b['aromatic']]
        self.assertEqual(len(aromatic),1)
        self.assertEqual(set(aromatic[0]['atoms']),{'A:19:CE2','A:19:CZ2'})
        self.assertEqual(preview[0]['point_ids'],model['nodes'])
        marks=next(t for t in figure['data'] if t.get('ids'))
        self.assertEqual(marks['ids'],model['nodes'])
        self.assertIn('protein-schematic',page)
        self.assertIn('Modeled side-chain heavy atoms',table)
        self.assertTrue(all(d['anchor_max_error_angstrom']<1e-10 for d in model['placement_diagnostics']))
        tampered=deepcopy(bank)
        tampered['templates']['A']['atoms']['CB']['stereo']='R'
        with self.assertRaisesRegex(ValueError,'digest mismatch'):
            ideal_protein_heavy('A',tampered)
        from pathlib import Path
        from ssislib.ideal_protein import read_protein_fasta
        p53=read_protein_fasta(Path(__file__).with_name('p53-canonical.fasta'))
        built=ideal_protein_heavy(p53,bank)
        self.assertEqual(len(built['nodes']),sum(len(residue_topology(c)[0]) for c in p53))
        self.assertEqual(len(built['sequence']),393)
        self.assertEqual(len(built['ccd_sources']),len(set(p53)))

class StructureBenchmarkTest(unittest.TestCase):
    def test_manifest_storage_uses_complete_ccz_and_fallback(self):
        import json
        from cccc import measure_binary_cache
        from structure_benchmark import _json_bytes, _measure_manifest_storage
        from ssislib import load_vendored
        from unittest.mock import patch

        source_sha = 'a'*64
        coordinate = b'coordinate'
        options = dict(coordinate_packet=coordinate, coordinate_ccz_bytes=100,
                       source_sha256=source_sha)
        manifest = dict(point_ids=['a'], error=dict(point_distances=[0.]))
        raw = _json_bytes(manifest)
        result = _measure_manifest_storage(raw, manifest, **options)
        candidates = result['candidates']
        self.assertEqual([r['method'] for r in candidates],
                         ['raw-json', 'whole-ccz', 'split-tnr1', 'split-dictionary'])
        self.assertEqual(result['split_status'], 'verified')
        self.assertEqual(result['raw_sha256'], hashlib.sha256(raw).hexdigest())
        for candidate in candidates:
            receipt = candidate['receipt']
            self.assertEqual(receipt['source_sha256'], source_sha)
            self.assertEqual(receipt['manifest'],
                             dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
            self.assertEqual(receipt['coordinate_packet'],
                             dict(sha256=hashlib.sha256(coordinate).hexdigest(), bytes=len(coordinate)))
            self.assertEqual(candidate['receipt_bytes'], len(_json_bytes(receipt)))
            self.assertEqual(candidate['total_bytes'],
                             100+candidate['payload_bytes']+candidate['receipt_bytes'])
        self.assertEqual(candidates[0]['payload_bytes'], len(raw))
        actual = measure_binary_cache({'manifest':raw}, receipt=_json_bytes(candidates[1]['receipt']))
        self.assertEqual(candidates[1]['payload_bytes'], actual['ccz_bytes'])
        self.assertEqual(result['preferred'], min(candidates, key=lambda c:c['total_bytes'])['method'])

        run_cases = load_vendored('ssis_xprobe', 'vendor/xprobe.py').run_cases

        def choose(offset):
            # Inject complete costs: same JSON receipt as the actual candidate,
            # no dependence on zlib versions to create an exact one-byte edge.
            def measured(parts, *, receipt):
                document = json.loads(receipt)
                base = dict(document, method='raw-json', parts={'manifest':document['manifest']})
                baseline = len(raw)+len(_json_bytes(base))
                target = baseline+(offset if document['method']=='whole-ccz' else 10000)
                return dict(ccz_bytes=target-len(receipt), receipt_bytes=len(receipt))
            with patch('cccc.measure_binary_cache', side_effect=measured):
                return _measure_manifest_storage(raw, manifest, **options)['preferred']

        selection = run_cases(choose, [
            dict(name='one-byte-better', value=-1, expected='whole-ccz'),
            dict(name='tie', value=0, expected='raw-json'),
            dict(name='one-byte-worse', value=1, expected='raw-json')])
        self.assertTrue(selection['passed'], selection)

        def status(data):
            comparison = _measure_manifest_storage(data, json.loads(data), **options)
            if comparison['split_status'] != 'verified':
                self.assertEqual([r['method'] for r in comparison['candidates']],
                                 ['raw-json','whole-ccz'])
            return comparison['split_status']

        formats = run_cases(status, [
            dict(name='canonical-floats', value=b'{"error":{"point_distances":[0.0,-0.0]}}\n',
                 expected='verified'),
            dict(name='noncanonical-space', value=b'{ "error": {"point_distances": [0.0]} }\n',
                 expected='non-byte-exact-json'),
            dict(name='integer-lexeme', value=b'{"error":{"point_distances":[0]}}\n',
                 expected='non-byte-exact-json')])
        self.assertTrue(formats['passed'], formats)

    def test_cold_warm_benchmark_with_real_providers(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from ssislib.acquisition import Client
        from structure_benchmark import benchmark, verify_saved_structure
        from ssislib import load_vendored
        from tools import benchmark_evaluation
        run_cases = load_vendored('ssis_xprobe', 'vendor/xprobe.py').run_cases
        import json

        observed = benchmark_evaluation.environment()

        # Deterministic synthetic input, not a substitute for a live 3KMD run.
        data = ('\n'.join([pdb_line(1,'CA','ALA','A',1,.123,-0.),
                           pdb_line(2,'CA','GLY','A',2,3.923,0.),
                           pdb_line(3,"C4'",'DA','E',1,0.,5.),
                           pdb_line(4,"C4'",'DT','E',2,6.,5.)])+'\n').encode()
        calls = []

        def transport(url, **kwargs):
            calls.append(url)
            return data

        def client(**kwargs):
            kwargs.setdefault('transport', transport)
            return Client(**kwargs)

        from time import perf_counter

        with TemporaryDirectory() as root, patch('ssislib.acquisition.Client', side_effect=client):
            out = Path(root)/'benchmark'
            with patch.object(benchmark_evaluation, 'environment', return_value=observed) as observation:
                def clock():
                    observation.assert_called_once_with()
                    return perf_counter()

                with patch('structure_benchmark.perf_counter', side_effect=clock):
                    result = benchmark('0SYN',out,format='pdb')
            observation.assert_called_once_with()
            self.assertIs(result['environment'], observed)
            self.assertNotIn('environment', result['selection'])
            self.assertFalse({'python', 'platform'} & result.keys())
            self.assertFalse({'python', 'platform'} & result['selection'].keys())
            self.assertEqual(calls, ['https://files.rcsb.org/download/0SYN.pdb'])
            self.assertEqual(result['source_sha256'],hashlib.sha256(data).hexdigest())
            self.assertEqual(result['parsed_atoms'],4)
            self.assertEqual(result['preview_atoms'],4)
            self.assertEqual(result['analysis']['atom_count'], 4)
            self.assertEqual(result['analysis']['source_sha256'], result['source_sha256'])
            self.assertLessEqual(result['analysis']['listed_contacts'], 300)
            self.assertIn('composition_geometry_separate', result['seconds'])
            self.assertIn('composition_geometry_shared', result['seconds'])
            self.assertEqual(result['selection']['source_sha256'], result['source_sha256'])
            self.assertEqual(result['selection']['atom_count'], result['parsed_atoms'])
            self.assertEqual(result['sizes_bytes']['source_utf8'],len(data))
            self.assertEqual(result['sizes_bytes']['parsed_xyz_binary64'],96)
            self.assertEqual(result['exact_max_error_angstrom'],0.)
            self.assertEqual(result['exact_rms_error_angstrom'],0.)
            self.assertGreater(result['preview_max_error_angstrom'],0.)
            self.assertLessEqual(result['preview_max_error_angstrom'],.01)
            self.assertLessEqual(result['preview_rms_error_angstrom'],
                                 result['preview_max_error_angstrom'])
            self.assertTrue(all(t >= 0 for t in result['seconds'].values()))
            self.assertIsNone(result['browser_render_seconds'])
            self.assertEqual(json.loads((out/'benchmark.json').read_text(encoding='utf-8')),result)
            self.assertEqual((out/'preview.tni').stat().st_size,result['sizes_bytes']['tni1_packet'])
            self.assertTrue((out/'structure.html').is_file())
            expected = result['source_sha256']
            before = {p.relative_to(out): p.read_bytes() for p in out.rglob('*') if p.is_file()}
            verified = verify_saved_structure(out, expected_source_sha256=expected)
            self.assertEqual(verified['status'], 'verified')
            self.assertEqual(verified['sizes_bytes'], result['sizes_bytes'])
            self.assertEqual(verified['preview_atoms'], result['preview_atoms'])
            self.assertEqual(verified['preview_max_error_angstrom'], result['preview_max_error_angstrom'])
            storage = verified['manifest_storage']
            self.assertEqual(storage['raw_sha256'], hashlib.sha256(before[Path('preview.json')]).hexdigest())
            self.assertEqual(storage['raw_bytes'], result['sizes_bytes']['preview_manifest'])
            self.assertEqual(storage['coordinate_ccz_bytes'], result['sizes_bytes']['preview_ccz'])
            self.assertEqual(storage['split_status'], 'verified')
            self.assertEqual(storage['candidates'][0]['total_bytes'],
                             result['sizes_bytes']['preview_ccz_and_manifest']
                             +storage['candidates'][0]['receipt_bytes'])
            chosen = min(storage['candidates'], key=lambda candidate: candidate['total_bytes'])
            self.assertEqual(storage['preferred'], chosen['method'])
            self.assertEqual(storage['selected_total_bytes'], chosen['total_bytes'])
            self.assertEqual(before, {p.relative_to(out): p.read_bytes()
                                      for p in out.rglob('*') if p.is_file()})

            def probe(name):
                if name == 'source':
                    return verify_saved_structure(out, expected_source_sha256='0'*64)
                if name == 'missing-cache':
                    saved = out/'parsed-backup'
                    (out/'parsed').rename(saved)
                    try:
                        return verify_saved_structure(out, expected_source_sha256=expected)
                    finally:
                        self.assertFalse((out/'parsed').exists())
                        saved.rename(out/'parsed')
                file = out/('preview.json' if name in ('identity', 'point-error') else 'benchmark.json')
                raw = file.read_bytes()
                value = json.loads(raw)
                if name == 'identity':
                    value['point_ids'][0] = value['point_ids'][1]
                elif name == 'point-error':
                    value['error']['point_distances'][0] += 1.
                else:
                    value['sizes_bytes']['preview_ccz_and_manifest'] += 1
                try:
                    file.write_text(json.dumps(value), encoding='utf-8')
                    return verify_saved_structure(out, expected_source_sha256=expected)
                finally:
                    file.write_bytes(raw)

            negative = run_cases(probe, [
                dict(name=name, value=name, raises=ValueError)
                for name in ('source', 'missing-cache', 'identity', 'point-error', 'size')
            ])
            self.assertTrue(negative['passed'], negative)
            self.assertEqual(calls, ['https://files.rcsb.org/download/0SYN.pdb'])
            with self.assertRaises(FileExistsError):
                benchmark('0SYN',out,format='pdb')
            with self.assertRaisesRegex(ValueError,'exceeds requested max error'):
                benchmark('0SYN',Path(root)/'rejected',format='pdb',max_error=0.)
            self.assertFalse((Path(root)/'rejected'/'benchmark.json').exists())

class StructureBrowserContractTest(unittest.TestCase):
    def test_trace_identity_and_coordinates_are_checked(self):
        from copy import deepcopy
        from structure_browser import validate_traces
        trace = dict(type='scatter3d', mode='markers', ids=['a0'],
                     x=[.12], y=[0.], z=[1.])
        validate_traces([trace], [deepcopy(trace)])
        for key, bad in [('ids',['a1']), ('x',[.13]), ('type','scatter')]:
            observed = dict(trace, **{key:bad})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                validate_traces([trace], [observed])
        with self.assertRaisesRegex(ValueError,'count'):
            validate_traces([trace], [])


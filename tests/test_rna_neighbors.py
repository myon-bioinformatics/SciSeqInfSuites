import json
from io import StringIO
from pathlib import Path
import subprocess
import sys
import unittest

from ssislib import load_vendored
from ssislib.rna_neighbors import neighbors
from ssislib.structure_tools import geometry, parse_structure

FIX = Path(__file__).parent / 'fixtures'
# 📜 The coordinate mapping fixture is a TOON original (Ironmate parse_toon; the CLI reads it with json_or_toon).
parse_toon = load_vendored('ssis_json_structure', 'vendor/json_structure.py').parse_toon


class TestNeighbors(unittest.TestCase):
    def test_focus_partners_and_column_offsets(self):
        with (FIX / 'tRNA5.sto').open() as f:
            graph = neighbors(f, 'tRNA1', 31)
        self.assertEqual([n['name'] for n in graph['nodes']], ['G30', 'A31', 'C32', 'U39'])
        self.assertEqual((graph['pair_status'], graph['partner_column']), ('consensus-pair', 40))
        self.assertIsNone(graph['coordinates'])

    def test_crossing_pairs_gap_and_absent_track(self):
        def inspect(seq, track, pos):
            annotation = f'#=GC SS_cons {track}\n' if track else ''
            return neighbors(StringIO(f'# STOCKHOLM 1.0\nr {seq}\n{annotation}//\n'), 'r', pos)
        self.assertEqual(inspect('ACGU', '<A>a', 4)['partner_column'], 2)
        self.assertEqual(inspect('AC-U', '<A>a', 1)['pair_status'], 'partner-gap')
        self.assertEqual(inspect('A', None, 1)['pair_status'], 'track-unavailable')
        for track in ('<<<', '.>.', '..?'):
            with self.subTest(track=track), self.assertRaises(ValueError):
                inspect('ACG', track, 1)

    def test_real_contact_via_cli(self):
        command = [sys.executable, '-S', str(FIX.parents[1] / 'ssis.py'), 'base-neighbors',
                   str(FIX / 'tRNA5.sto'), '--record', 'tRNA1', '--position', '19',
                   '--structure', str(FIX / '1ehz-g19-c56.pdb'), '--mapping', str(FIX / '1ehz-g19-c56-map.toon')]
        result = json.loads(subprocess.check_output(command))
        edge, = [e for e in result['edges'] if e['kind'] == 'spatial-contact']
        self.assertEqual((edge['target'], edge['atom_names'], edge['distance_angstrom']),
                         ('56', ['N2', 'O2'], 2.8174))
        result = json.loads(subprocess.check_output(command + ['--cutoff', '2']))
        self.assertEqual(result['coordinates']['mapped_positions'], 2)
        self.assertFalse(any(e['kind'] == 'spatial-contact' for e in result['edges']))

    def test_existing_1ehz_excerpt_shares_geometry_edge_candidates(self):
        source=(FIX / '1ehz-g19-c56.pdb').read_text()
        parsed=parse_structure(source,format='pdb')
        result=geometry(parsed,labels=['rna-wc-edge-candidate'],distance_bin=0.1)
        refs=result['atom_references']
        actual={tuple(sorted(int(refs[str(i)]['id']) for i in c['atoms'])):c['distance_angstrom']
                for c in result['contacts']}
        self.assertEqual(actual,{(404,1226):3.029884,(405,1224):2.927331,(407,1223):2.81737})
        self.assertEqual(result['listed_contacts'],3)
        self.assertEqual(result['source_sha256'],parsed['source_sha256'])
        self.assertNotIn('hydrogen-bond-candidate',result['contact_types'])
        # The existing base-neighbors API remains the owner of sequence/alignment
        # context. Its closest base contact must agree with the geometry result.
        mapping=parse_toon((FIX / '1ehz-g19-c56-map.toon').read_bytes())
        with (FIX / 'tRNA5.sto').open() as f:
            graph=neighbors(f,'tRNA1',19,structure=parsed,mapping=mapping)
        edge,=[e for e in graph['edges'] if e['kind']=='spatial-contact']
        self.assertEqual(tuple(sorted(map(int,edge['atom_ids']))),(407,1223))
        self.assertEqual(edge['distance_angstrom'],round(actual[(407,1223)],4))

    def test_invalid_coordinate_mappings(self):
        structure = parse_structure((FIX / '1ehz-g19-c56.pdb').read_text(), format='pdb')
        for change in ('wrong-chain', 'wrong-base', 'duplicate', 'unmapped-focus'):
            mapping = parse_toon((FIX / '1ehz-g19-c56-map.toon').read_bytes())
            if change == 'wrong-chain':
                mapping['chain'] = 'B'
            elif change == 'wrong-base':
                mapping['residues'][0]['component'] = 'C'
            elif change == 'duplicate':
                mapping['residues'].append(mapping['residues'][0])
            else:
                mapping['residues'].pop(0)
            with self.subTest(change=change), (FIX / 'tRNA5.sto').open() as f, self.assertRaises(ValueError):
                neighbors(f, 'tRNA1', 19, structure=structure, mapping=mapping)

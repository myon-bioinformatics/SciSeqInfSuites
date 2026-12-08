import hashlib
import unittest
from ssislib.structure_tools import parse_structure, structure_connections, structure_observations


class ObservationsTests(unittest.TestCase):
    def test_pdb_evidence_and_zero_occupancy(self):
        line = f'ATOM  {1:5d} {"CA":>4s} {"ALA":3s} A{1:4d}    {1:8.3f}{2:8.3f}{3:8.3f}{0:6.2f}{10:6.2f}          {"C":>2s}'
        source = '\n'.join(['REMARK 465     GLY A   2', 'REMARK 470     ALA  A   1    CB',
                            'SEQRES   1 A    2  ALA GLY', line])
        report = structure_observations(source, format='pdb')
        self.assertEqual(report['source_sha256'], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(report['declaration_counts'], {'465': 1, '470': 1})
        self.assertEqual(report['zero_occupancy_atoms'][0]['source_atom_id'], '1')
        self.assertEqual(len(report['seqres_records']), 1)
        self.assertEqual(parse_structure(source, format='pdb')['atoms'][0].x, 1.)
        with self.assertRaises(ValueError):
            structure_observations(source.replace('  0.00', '  1.50'), format='pdb')

    def test_mmcif_categories_and_unknown_occupancy(self):
        source = """data_example
loop_
_atom_site.id
_atom_site.occupancy
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.auth_atom_id
1 0 A 1 CA
2 ? A 2 CA
#
loop_
_pdbx_unobs_or_zero_occ_residues.id
_pdbx_unobs_or_zero_occ_residues.occupancy_flag
_pdbx_unobs_or_zero_occ_residues.auth_seq_id
1 1 3
#
loop_
_pdbx_unobs_or_zero_occ_atoms.id
_pdbx_unobs_or_zero_occ_atoms.occupancy_flag
_pdbx_unobs_or_zero_occ_atoms.auth_atom_id
1 0 CB
#
"""
        report = structure_observations(source)
        self.assertEqual(report['declaration_counts'], {'unobserved': 1, 'zero-occupancy': 1})
        self.assertEqual(report['zero_occupancy_atoms'][0]['source_atom_id'], '1')
        self.assertEqual(report['unknown_occupancy_atoms'][0]['source_atom_id'], '2')
        self.assertEqual(report['declarations'][0]['fields']['_pdbx_unobs_or_zero_occ_residues.auth_seq_id'], '3')

    def test_deposited_mmcif_connections_preserve_all_fields_and_rows(self):
        source = """data_demo
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.pdbx_dist_value
_struct_conn.details
1 disulf A B 2.05 'declared disulfide, not proved'
2 saltbr A A 3.25 'declared salt bridge'
#
loop_
_struct_conn_type.id
_struct_conn_type.criteria
disulf 'recorded from the deposit'
#
"""
        report = structure_connections(source)
        self.assertEqual(report['source_sha256'], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(report['record_counts'], {'_struct_conn': 2, '_struct_conn_type': 1})
        self.assertEqual(len(report['records']), 3)
        self.assertEqual(report['records'][0]['fields']['_struct_conn.pdbx_dist_value'], '2.05')
        self.assertEqual(report['records'][1]['fields']['_struct_conn.details'], 'declared salt bridge')
        self.assertEqual(report['records'][2]['fields']['_struct_conn_type.criteria'], 'recorded from the deposit')
        self.assertNotIn('contacts', report)   # never confuse deposition with geometry

    def test_deposited_pdb_connection_records_are_verbatim_and_not_inferred(self):
        source = 'HEADER    MOCK\\nSSBOND  1 CYS A    1    CYS B    2\\nLINK        O   HOH A  10                 ZN   ZN B  11\\nCONECT    1    2\\nATOM  ...\\n'
        report = structure_connections(source, format='pdb')
        self.assertEqual(report['record_counts'], {'CONECT': 1, 'LINK': 1, 'SSBOND': 1})
        self.assertEqual([row['line'] for row in report['records']], [2, 3, 4])
        self.assertEqual(report['records'][-1]['raw'], 'CONECT    1    2')
        self.assertNotIn('bond_type', report['records'][-1])
        self.assertEqual(structure_connections('HEADER    MOCK\\n', format='pdb')['records'], [])
        with self.assertRaisesRegex(ValueError, 'format must be cif or pdb'):
            structure_connections(source, format='xyz')
        with self.assertRaisesRegex(TypeError, 'text must be a string'):
            structure_connections(None)

    def test_deposited_annotations_are_not_truncated(self):
        lines = ['data_demo', 'loop_', '_struct_conn.id', '_struct_conn.conn_type_id']
        lines.extend(f'{i} covale' for i in range(350))
        report = structure_connections('\\n'.join(lines))
        self.assertEqual(report['record_counts'], {'_struct_conn': 350})
        self.assertEqual(len(report['records']), 350)

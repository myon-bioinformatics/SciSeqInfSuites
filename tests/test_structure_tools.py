import hashlib, math, unittest
from dataclasses import replace
from unittest.mock import patch
from ssislib.structure_tools import Atom, parse_structure, geometry, structure_graph, element_composition, structure_analysis

CIF='''data_demo
_title
;multiline metadata
not atom coordinates
;
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
ATOM 1 S SG CYS A 1 0 0 0 . 1
ATOM 2 S SG CYS B 2 2.05 0 0 . 1
ATOM 3 S SG CYS B 2 0 0 0 . 2
#
'''


class StructureTests(unittest.TestCase):
    def test_element_composition_counts_coordinate_records_not_contacts(self):
        mixed=CIF.replace('ATOM 2 S SG','ATOM 2 o SG')
        parsed=parse_structure(mixed)
        all_records=element_composition(mixed)
        self.assertEqual(all_records,element_composition(parsed))
        self.assertEqual(all_records['element_counts'],{'O':1,'S':2})
        self.assertEqual(all_records['atom_count'],3)
        self.assertEqual(all_records['source_sha256'],parsed['source_sha256'])
        chosen=element_composition(mixed,model='1')
        self.assertEqual(chosen['element_counts'],{'O':1,'S':1})
        self.assertEqual(chosen['atom_count'],2)
        self.assertEqual(chosen['model'],'1')
        self.assertEqual(chosen['atom_count'],geometry(mixed,model='1')['atom_count'])
        pdb=f'HETATM{1:5d} {"ZN":>4s} {"LIG":3s} A{1:4d}    {0:8.3f}{0:8.3f}{0:8.3f}{1:6.2f}{10:6.2f}          {"Zn":>2s}'
        self.assertEqual(element_composition(pdb,format='pdb')['element_counts'],{'ZN':1})
        with self.assertRaisesRegex(ValueError,'unknown coordinate model'):
            element_composition(mixed,model='missing')
        with self.assertRaisesRegex(ValueError,'atom limit exceeded'):
            element_composition(mixed,max_atoms=1)
        with self.assertRaisesRegex(ValueError,'format must be cif or pdb'):
            element_composition(mixed,format='xyz')

    def test_structure_analysis_shares_one_parse_and_preserves_reports(self):
        pdb = ('ATOM      1  NZ  LYS A   1       0.000   1.250   2.500  1.00  0.00           N  \n'
               'ATOM      2  OD1 ASP B   2       3.000   1.250   2.500  1.00  0.00           O  \n'
               'ATOM      3  CB  ALA A   3       0.000   4.300   2.500  1.00  0.00           C  \n')
        for text, fmt in ((CIF, 'cif'), (pdb, 'pdb')):
            for model in (None, '1'):
                for options in ({'top': 1, 'distance_bin': 0.1},
                                {'top': 1, 'distance_bin': 0.1, 'bin_index': 30},
                                {'top': 1, 'distance_bin': 0.1, 'labels': ['salt-bridge-candidate']}):
                    with self.subTest(format=fmt, model=model, options=options):
                        expected = {'composition': element_composition(text, format=fmt, model=model),
                                    'geometry': geometry(text, format=fmt, model=model, **options)}
                        with patch('ssislib.structure_tools.parse_structure', wraps=parse_structure) as parse:
                            actual = structure_analysis(text, format=fmt, model=model, **options)
                            parse.assert_called_once_with(text, format=fmt, max_atoms=20000)
                        self.assertEqual(actual, expected)
                        self.assertEqual(actual['composition']['source_sha256'], hashlib.sha256(text.encode()).hexdigest())
                        self.assertEqual(actual['geometry']['source_sha256'], actual['composition']['source_sha256'])
                        self.assertLessEqual(len(actual['geometry']['contacts']), 1)
                        parsed = parse_structure(text, format=fmt)
                        with patch('ssislib.structure_tools.parse_structure', side_effect=AssertionError('unexpected parse')):
                            self.assertEqual(structure_analysis(parsed, model=model, **options), expected)
        for kwargs, message in (({'max_atoms': 1}, 'atom limit exceeded'),
                                ({'max_contacts': 0}, 'max_contacts'),
                                ({'model': 'missing'}, 'unknown coordinate model'),
                                ({'format': 'xyz'}, 'format must be cif or pdb')):
            with self.assertRaisesRegex(ValueError, message):
                structure_analysis(CIF, **kwargs)

    def test_structure_analysis_opt_in_deposited_connections_uses_one_source_call(self):
        from ssislib.structure_tools import structure_connections

        class CountedText(str):
            scans = encodings = 0

            def splitlines(self, *args, **kwargs):
                self.scans += 1
                return super().splitlines(*args, **kwargs)

            def encode(self, *args, **kwargs):
                self.encodings += 1
                return super().encode(*args, **kwargs)

        atom = ('ATOM      1  NZ  LYS A   1       0.000   1.250   2.500  1.00  0.00           N  \n'
                'ATOM      2  OD1 ASP B   2       3.000   1.250   2.500  1.00  0.00           O  \n')
        records = 'SSBOND  1 CYS A    1    CYS B    2\n' + ('CONECT    1    2\n' * 305)
        pdb = 'HEADER    MOCK\nLINK        O   HOH A  10                 ZN   ZN B  11\n' + atom + records
        cif = CIF.replace('loop_\n_atom_site.group_PDB',
                          'loop_\n_struct_conn_type.id\n_struct_conn_type.criteria\n'
                          'disulf "declared disulfide"\n#\nloop_\n_atom_site.group_PDB', 1) + ('\nloop_\n_struct_conn.id\n_struct_conn.conn_type_id\n'
                     + '\n'.join(f'{index} disulf' for index in range(305)) + '\n#\n')
        for text, fmt, model in ((pdb, 'pdb', '1'), (cif, 'cif', '1')):
            with self.subTest(format=fmt):
                separate_source = CountedText(text)
                separate = structure_analysis(separate_source, format=fmt, model=model,
                                              distance_bin=0.1, top=1)
                separate['connections'] = structure_connections(separate_source, format=fmt)
                self.assertEqual((separate_source.scans, separate_source.encodings), (2, 2))
                combined_source = CountedText(text)
                with patch('ssislib.structure_tools.hashlib.sha256', wraps=hashlib.sha256) as digest:
                    analysis = structure_analysis(combined_source, format=fmt, model=model,
                                                  distance_bin=0.1, top=1, include_connections=True)
                    digest.assert_called_once()
                self.assertEqual((combined_source.scans, combined_source.encodings), (1, 1))
                self.assertEqual(analysis, separate)
                self.assertEqual(analysis['composition'],
                                 element_composition(text, format=fmt, model=model))
                self.assertEqual(analysis['geometry'],
                                 geometry(text, format=fmt, model=model, distance_bin=0.1, top=1))
                self.assertEqual({report['source_sha256'] for report in analysis.values()},
                                 {hashlib.sha256(text.encode()).hexdigest()})
                self.assertGreater(len(analysis['connections']['records']), 300)
                self.assertLessEqual(len(analysis['geometry']['contacts']), 1)
                self.assertNotIn('connections', structure_analysis(text, format=fmt, top=1))
        self.assertEqual(structure_analysis(cif, include_connections=True),
                         structure_analysis(cif, format='cif', include_connections=True))
        mixed = CIF + '\nloop_\n_struct_conn.id\n_struct_conn_type.criteria\n1 covale\n#\n'
        self.assertNotIn('connections', structure_analysis(mixed))
        with self.assertRaisesRegex(ValueError, 'mixed selected CIF loop'):
            structure_connections(mixed)
        with self.assertRaisesRegex(ValueError, 'mixed selected CIF loop'):
            structure_analysis(mixed, include_connections=True)
        with self.assertRaisesRegex(ValueError, 'no supported atomic coordinates'):
            structure_analysis(records, format='pdb', include_connections=True)
        with self.assertRaisesRegex(ValueError, 'atom limit exceeded'):
            structure_analysis(cif, include_connections=True, max_atoms=1)
        with self.assertRaisesRegex(ValueError, 'original structure text'):
            structure_analysis(parse_structure(CIF), include_connections=True)
        for bad in (1, None, 'true'):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, 'boolean'):
                structure_analysis(CIF, include_connections=bad)

    def test_deposited_connection_ends_resolve_only_when_unambiguous(self):
        from ssislib.structure_tools import structure_connections
        loop = ('loop_\n_struct_conn.id\n_struct_conn.conn_type_id\n'
                '_struct_conn.ptnr1_label_asym_id\n_struct_conn.ptnr1_label_comp_id\n'
                '_struct_conn.ptnr1_label_seq_id\n_struct_conn.ptnr1_label_atom_id\n'
                '_struct_conn.ptnr2_auth_asym_id\n_struct_conn.ptnr2_auth_comp_id\n'
                '_struct_conn.ptnr2_auth_seq_id\n_struct_conn.ptnr2_label_atom_id\n'
                '_struct_conn.pdbx_dist_value\n'
                'disulf1 disulf A CYS 1 SG B CYS 2 SG 2.004\n'
                'disulf2 disulf A CYS 1 SG Z CYS 9 SG ?\n#\n')
        records = structure_connections(CIF + loop)['records']
        # Partner 1 resolves to the deposited atom; partner 2 matches two
        # models, so it stays unresolved instead of picking one.
        self.assertEqual(records[0]['ends'][0]['id'], '1')
        self.assertEqual((records[0]['ends'][0]['x'], records[0]['ends'][0]['element']), (0.0, 'S'))
        self.assertIsNone(records[0]['ends'][1])
        self.assertEqual(records[1]['ends'][0]['id'], '1')
        self.assertIsNone(records[1]['ends'][1])
        self.assertEqual(records[0]['fields']['_struct_conn.pdbx_dist_value'], '2.004')
        # Selecting one model in the combined report resolves both ends.
        combined = structure_analysis(CIF + loop, model='1', include_connections=True)
        self.assertEqual([end['id'] for end in combined['connections']['records'][0]['ends']],
                         ['1', '2'])
        # Records without coordinates still return, with unresolved ends.
        bare = structure_connections(loop)
        self.assertEqual(bare['records'][0]['ends'], [None, None])

    def test_cif_models_distance_candidates_and_evidence(self):
        structure=parse_structure(CIF)
        doc=geometry(structure,cutoff=3)
        self.assertEqual(doc['atom_count'],3)
        self.assertEqual(doc['contact_count'],1)
        self.assertEqual(doc['contacts'][0]['distance_angstrom'],2.05)
        self.assertIn('disulfide-candidate',doc['contacts'][0]['labels'])
        self.assertEqual(len(doc['models']),2)
        self.assertEqual(doc['residue_contact_pairs'],1)

    def test_geometry_accepts_source_text_and_selects_model(self):
        parsed=parse_structure(CIF)
        options={'cutoff':3,'top':1,'distance_bin':0.5,'labels':['disulfide-candidate']}
        self.assertEqual(geometry(CIF,format='cif',**options),geometry(parsed,**options))
        self.assertEqual(geometry(CIF,bin_index=4,**options),geometry(parsed,bin_index=4,**options))
        selected={**parsed,'atoms':[a for a in parsed['atoms'] if a.model=='1']}
        self.assertEqual(geometry(CIF,model='1',**options),geometry(selected,**options))
        self.assertEqual(geometry(parsed,model='1',**options),geometry(selected,**options))
        with self.assertRaisesRegex(ValueError,'unknown coordinate model'):
            geometry(CIF,model='missing')
        with self.assertRaisesRegex(ValueError,'atom limit exceeded'):
            geometry(CIF,max_atoms=1)
        with self.assertRaisesRegex(ValueError,'format must be cif or pdb'):
            geometry(CIF,format='xyz')
        with self.assertRaisesRegex(ValueError,'require structure text'):
            geometry(parsed,format='cif')

    def test_pdb_fixed_columns_and_invalid_coordinates(self):
        line=f'ATOM  {1:5d} {"SG":>4s} {"CYS":3s} A{1:4d}    {0:8.3f}{0:8.3f}{0:8.3f}{1:6.2f}{10:6.2f}          {"S":>2s}'
        structure=parse_structure(line,format='pdb')
        self.assertEqual(geometry(line,format='pdb'),geometry(structure))
        self.assertEqual(structure['atoms'][0].name,'SG')
        self.assertEqual(structure['atoms'][0].element,'S')
        with self.assertRaises(ValueError): parse_structure('ATOM  1',format='pdb')
        with self.assertRaises(ValueError): parse_structure(CIF.replace('2.05','nan'))
        with self.assertRaises(ValueError): parse_structure(CIF,max_atoms=1)
        with self.assertRaises(ValueError): parse_structure(CIF.replace(' . 2',' .'))

    def test_geometry_matches_bruteforce_and_bounds(self):
        atoms=[Atom(str(i),'CA','C','ALA',str(i%2),str(i),'1','',i*1.1,(i%3)*1.2,0) for i in range(15)]
        structure={'atoms':atoms,'source_sha256':'synthetic'}
        expected=sum(math.dist((a.x,a.y,a.z),(b.x,b.y,b.z))<=3 for i,a in enumerate(atoms) for b in atoms[:i])
        doc=geometry(structure,cutoff=3,top=2)
        self.assertEqual(doc['contact_count'],expected)
        self.assertEqual(doc['omitted_contacts'],expected-2)
        with self.assertRaises(ValueError): geometry(structure,max_contacts=1)
        atoms[0]=replace(atoms[0],altloc='A');atoms[1]=replace(atoms[1],altloc='B')
        filtered=geometry(structure,cutoff=3)
        self.assertEqual(filtered['contact_count'],expected-1)

    def test_grid_neighbor_iteration_matches_bruteforce_across_models_and_negative_cells(self):
        # 27-cell traversal order must not change either the selected shortest top
        # contacts or the histogram/label-filter semantics at negative coordinates.
        atoms = [
            Atom(str(i + 1), 'CA', 'C', 'ALA', 'A' if i % 2 else 'B',
                 str(i // 3), '1' if i % 3 else '2',
                 'A' if i % 7 == 0 else ('B' if i % 11 == 0 else ''),
                 ((i * 37) % 97 - 48) / 5, ((i * 59) % 79 - 39) / 5,
                 ((i * 13) % 71 - 35) / 5)
            for i in range(170)
        ]
        structure = {'atoms': atoms, 'source_sha256': 'grid-fixture'}
        cutoff, bin_width, top = 3.0, 0.25, 5
        pairs = []
        for i, atom in enumerate(atoms):
            for j, other in enumerate(atoms[:i]):
                if atom.model != other.model or atom.residue_key == other.residue_key:
                    continue
                if atom.altloc and other.altloc and atom.altloc != other.altloc:
                    continue
                distance = math.dist((atom.x, atom.y, atom.z),
                                     (other.x, other.y, other.z))
                if distance <= cutoff:
                    pairs.append((round(distance, 6), j, i))
        pairs.sort()
        self.assertTrue(any(atoms[i].chain != atoms[j].chain for _, j, i in pairs))
        self.assertTrue(any(atoms[i].x < 0 for _, _, i in pairs))
        expected_histogram = [0] * 12
        for distance, _, _ in pairs:
            index = min(len(expected_histogram) - 1,
                        math.floor(round(distance / bin_width, 9)))
            expected_histogram[index] += 1

        actual = geometry(structure, cutoff=cutoff, top=top, distance_bin=bin_width)
        self.assertEqual(actual['contact_count'], len(pairs))
        self.assertEqual(actual['distance_histogram']['counts'], expected_histogram)
        self.assertEqual(actual['omitted_contacts'], max(0, len(pairs) - top))
        self.assertEqual([(c['distance_angstrom'], *c['atoms']) for c in actual['contacts']],
                         pairs[:top])
        for candidate in actual['contacts']:
            for index in candidate['atoms']:
                atom = atoms[index]
                reference = actual['atom_references'][str(index)]
                self.assertEqual((reference['x'], reference['y'], reference['z']),
                                 (atom.x, atom.y, atom.z))

        chosen_bin = next(k for k, count in enumerate(expected_histogram) if count)
        selected_pairs = [entry for entry in pairs
                          if min(11, math.floor(round(entry[0] / bin_width, 9))) == chosen_bin]
        selected = geometry(structure, cutoff=cutoff, top=top, distance_bin=bin_width,
                            bin_index=chosen_bin)
        self.assertEqual(selected['listed_contacts'], len(selected_pairs))
        self.assertEqual([(c['distance_angstrom'], *c['atoms']) for c in selected['contacts']],
                         selected_pairs[:top])
        interfaces = [entry for entry in pairs if atoms[entry[1]].chain != atoms[entry[2]].chain]
        typed = geometry(structure, cutoff=cutoff, top=top, distance_bin=bin_width,
                         labels=['interface-contact'])
        self.assertEqual(typed['listed_contacts'], len(interfaces))
        self.assertEqual([(c['distance_angstrom'], *c['atoms']) for c in typed['contacts']],
                         interfaces[:top])
        self.assertEqual(typed['distance_histogram']['counts'], expected_histogram)

    def test_distance_histogram_counts_every_contact_before_top(self):
        atoms=[Atom(str(i),'CA','C','ALA',str(i%2),str(i),'1','',i*1.1,(i%3)*1.2,0) for i in range(15)]
        structure={'atoms':atoms,'source_sha256':'synthetic'}
        distances=[math.dist((a.x,a.y,a.z),(b.x,b.y,b.z)) for i,a in enumerate(atoms) for b in atoms[:i]]
        distances=[round(d,6) for d in distances if d<=3]
        doc=geometry(structure,cutoff=3,top=1,distance_bin=0.5)
        histogram=doc['distance_histogram']
        self.assertEqual(histogram['bin_angstrom'],0.5)
        self.assertEqual(len(histogram['counts']),6)
        self.assertEqual(sum(histogram['counts']),doc['contact_count'])
        self.assertEqual(histogram['counts'],[sum(min(5,int(d//0.5))==i for d in distances) for i in range(6)])
        self.assertNotIn('distance_histogram',geometry(structure,cutoff=3))      # unchanged unless asked
        edge=[Atom('1','C','C','ALA','A','1','1','',0,0,0),Atom('2','C','C','ALA','A','2','1','',0.3,0,0),
              Atom('3','C','C','ALA','B','3','1','',4.3,0,0)]
        counts=geometry({'atoms':edge,'source_sha256':'edge'},cutoff=4,distance_bin=0.1)['distance_histogram']['counts']
        self.assertEqual((len(counts),counts[3],counts[39],sum(counts)),(40,1,1,2))   # 0.3 -> [0.3,0.4); 4.0 == cutoff -> last
        for bad in (0,-1,5,float('nan'),True,0.0001):
            with self.assertRaises(ValueError): geometry(structure,cutoff=3,distance_bin=bad)

    def test_bounded_contacts_preserve_tie_order_and_all_counts(self):
        atoms=[Atom(str(i),'CA','C','ALA',str(i%2),str(i),'1','',i,0,0) for i in range(12)]
        structure={'atoms':atoms,'source_sha256':'ties'}
        for wanted in (None,('interface-contact',)):
            full=geometry(structure,cutoff=3,top=100,distance_bin=0.5,labels=wanted)
            for top in (1,3,12):
                doc=geometry(structure,cutoff=3,top=top,distance_bin=0.5,labels=wanted)
                self.assertEqual(doc['contacts'],full['contacts'][:top])
                self.assertEqual(doc['omitted_contacts'],len(full['contacts'])-top)
                for key in ('contact_count','contact_types','interfaces','distance_histogram','residue_contact_pairs'):
                    self.assertEqual(doc[key],full[key])
                self.assertEqual(set(doc['atom_references']),{str(i) for c in doc['contacts'] for i in c['atoms']})
            self.assertEqual([c['atoms'] for c in full['contacts'][:3]],[[0,1],[1,2],[2,3]])
        with self.assertRaisesRegex(ValueError,'contact limit exceeded'):
            geometry(structure,cutoff=3,top=1,max_contacts=2,distance_bin=0.5)

    def test_labels_list_only_those_candidates_and_keep_every_count(self):
        atoms=[Atom('1','NZ','N','LYS','A','1','1','',0,0,0),Atom('2','OD1','O','ASP','B','2','1','',3.0,0,0),
               Atom('3','CA','C','ALA','A','3','1','',0,1.0,0),Atom('4','CA','C','GLY','A','4','1','',0,2.2,0)]
        structure={'atoms':atoms,'source_sha256':'salt'}
        every=geometry(structure,cutoff=4,distance_bin=0.5)
        listed=geometry(structure,cutoff=4,distance_bin=0.5,labels=('salt-bridge-candidate','disulfide-candidate'),top=5)
        self.assertEqual([c['labels'] for c in listed['contacts']],[['geometry-contact','salt-bridge-candidate','interface-contact']])
        self.assertEqual(set(listed['atom_references']),{'0','1'})
        for key in ('contact_count','contact_types','interfaces','distance_histogram','residue_contact_pairs'):
            self.assertEqual(listed[key],every[key],key)                     # counts never depend on the listing
        self.assertEqual((listed['listed_labels'],listed['listed_contacts'],listed['omitted_contacts']),
                         (['salt-bridge-candidate','disulfide-candidate'],1,0))
        self.assertNotIn('listed_labels',every)
        for bad in ((),('salt-bridge',),['geometry-contact','nope']):
            with self.assertRaises(ValueError): geometry(structure,labels=bad)

    def test_ionic_and_coordination_candidates_use_sparse_atom_typing(self):
        from ssislib.structure_tools import _charge_site
        lys=Atom('1','NZ','N','LYS','A','1','1','',0,0,0)
        asp=Atom('2','OD1','O','ASP','B','2','1','',3,0,0)
        mg=Atom('3','MG','MG','MG','B','3','1','',0,0,0,True)
        cl=Atom('4','CL','CL','CL','B','4','1','',3,0,0,True)
        oxygen=replace(asp,residue='HOH',name='O')
        cases=[
            (lys,asp,{'salt-bridge-candidate'}),
            (mg,asp,{'ionic-contact-candidate','metal-coordination-candidate'}),
            (mg,cl,{'ionic-contact-candidate'}),
            (lys,cl,{'ionic-contact-candidate'}),
            (mg,oxygen,{'metal-coordination-candidate'}),
            (mg,replace(asp,x=3.001),{'ionic-contact-candidate'}),
            (mg,replace(asp,x=4.001),set()),
            (mg,replace(asp,x=0),set()),
            (mg,replace(cl,element='C'),set()),
            (mg,replace(cl,hetero=False),set()),
            (mg,replace(cl,residue='LIG'),set()),
            (mg,replace(cl,name='C1'),set()),
            (mg,replace(lys,x=3),{'metal-coordination-candidate'}),
            (lys,replace(asp,element='C'),set()),
            (replace(mg,model='2'),asp,set()),
            (replace(mg,altloc='A'),replace(asp,altloc='B'),set()),
            (replace(mg,name='CA',element='C',residue='ALA',hetero=False),asp,set()),
        ]
        selected_labels={'salt-bridge-candidate','ionic-contact-candidate','metal-coordination-candidate'}
        for first,second,expected in cases:
            for atoms in ([first,second],[second,first]):
                with self.subTest(first=first,second=second,reverse=atoms[0]==second):
                    structure={'atoms':atoms,'source_sha256':'fixture'}
                    with patch('ssislib.structure_tools._charge_site', wraps=_charge_site) as typed:
                        all_contacts=geometry(structure,cutoff=5,top=1,distance_bin=1)
                        self.assertEqual(typed.call_count,len(atoms))
                    observed={label for c in all_contacts['contacts'] for label in c['labels']} & selected_labels
                    self.assertEqual(observed,expected)
                    for label in selected_labels:
                        listed=geometry(structure,cutoff=5,top=1,distance_bin=1,labels=[label])
                        self.assertEqual(listed['listed_contacts'],int(label in expected))
                        self.assertEqual(listed['distance_histogram'],all_contacts['distance_histogram'])
                        self.assertEqual(listed['contact_count'],all_contacts['contact_count'])
                        self.assertEqual(listed['contact_types'],all_contacts['contact_types'])
                        if label in expected:
                            self.assertEqual(listed['contacts'],all_contacts['contacts'])
                            self.assertEqual(listed['atom_references'],all_contacts['atom_references'])
        for element,charge in [('NA',1),('K',1),('MG',2),('CA',2),('ZN',2),('MN',2),('CL',-1)]:
            ion=replace(mg,name=element,element=element,residue=element)
            self.assertEqual(_charge_site(ion),(charge,'ion'))
        self.assertIsNone(_charge_site(replace(lys,residue='HIS',name='NE2')))

    def test_ionic_candidates_from_original_pdb_and_cif(self):
        pdb=('HETATM    1 MG    MG A   1       0.000   0.000   0.000  1.00  0.00          MG  \n'
             'HETATM    2 CL    CL B   2       3.000   0.000   0.000  1.00  0.00          CL  \n')
        cif=CIF.replace('ATOM 1 S SG CYS A 1 0 0 0 . 1','HETATM 1 MG MG MG A 1 0 0 0 . 1').replace(
            'ATOM 2 S SG CYS B 2 2.05 0 0 . 1','HETATM 2 CL CL CL B 2 3 0 0 . 1')
        for source,fmt in ((pdb,'pdb'),(cif,'cif')):
            with self.subTest(format=fmt):
                report=structure_analysis(source,format=fmt,include_connections=True,model='1',
                                          cutoff=4,top=1,distance_bin=0.1,labels=['ionic-contact-candidate'])
                geometry_report=report['geometry']
                self.assertEqual(geometry_report['listed_contacts'],1)
                self.assertEqual(geometry_report['contacts'][0]['distance_angstrom'],3.)
                self.assertEqual({a['element'] for a in geometry_report['atom_references'].values()},{'MG','CL'})
                self.assertEqual({r['source_sha256'] for r in report.values()},{hashlib.sha256(source.encode()).hexdigest()})
                self.assertEqual(report['connections']['records'],[])

    def test_phosphate_charge_sites_and_boundaries(self):
        from ssislib.structure_tools import _charge_site
        lys=Atom('1','NZ','N','LYS','A','1','1','',0,0,0)
        phosphate=Atom('2','OP1','O','DG','B','2','1','',4,0,0)
        zn=Atom('3','ZN','ZN','ZN','A','3','1','',0,0,0,True)
        label='phosphate-contact-candidate'
        for comp in ('DA','DC','DG','DT','DI','A','C','G','U','I'):
            for name in ('OP1','OP2','O1P','O2P'):
                atom=replace(phosphate,residue=comp,name=name)
                with self.subTest(comp=comp,name=name):
                    self.assertEqual(_charge_site(atom),(-1,'phosphate'))
                    for donor in (lys,zn):
                        result=geometry({'atoms':[donor,atom],'source_sha256':'fixture'},labels=[label],cutoff=5)
                        self.assertEqual(result['listed_contacts'],1)
                        self.assertIn('ionic-contact-candidate',result['contacts'][0]['labels'])
                        self.assertNotIn('salt-bridge-candidate',result['contacts'][0]['labels'])
        for atom in (replace(phosphate,x=4.001),replace(phosphate,x=0),
                     replace(phosphate,residue='LIG'),replace(phosphate,hetero=True),
                     replace(phosphate,name="O5'"),replace(phosphate,element='N'),
                     replace(phosphate,model='2'),replace(phosphate,altloc='B')):
            with self.subTest(atom=atom):
                result=geometry({'atoms':[replace(lys,altloc='A'),atom],'source_sha256':'fixture'},
                                labels=[label],cutoff=5)
                self.assertEqual(result['listed_contacts'],0)
        negative=replace(lys,residue='ASP',name='OD1',element='O')
        self.assertEqual(geometry({'atoms':[negative,phosphate],'source_sha256':'fixture'},
                                  labels=[label])['listed_contacts'],0)

    def test_p53_3kmd_deposited_coordinate_excerpt(self):
        # 43 original atom IDs and exact coordinates (reduced atom_site fields).
        # Full 3KMD source: SHA-256 1b5413c9854d6ec4923bedb7ce4fd50d9e8d39f10c42e2c5e3bb8faacdfec87c
        # SSIS run 47324484656 / artifact 15834983015. Excerpt, not full source.
        source='''data_3kmd_contact_excerpt
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
ATOM 219 N NZ LYS A 120 6.362 4.173 -39.914 . 1
ATOM 657 S SG CYS A 176 0.198 -2.979 -14.119 . 1
ATOM 681 N ND1 HIS A 179 3.060 -1.458 -15.424 . 1
ATOM 1159 S SG CYS A 238 0.539 0.952 -14.424 . 1
ATOM 1185 S SG CYS A 242 0.476 -1.358 -17.745 . 1
ATOM 1228 N NH2 ARG A 248 -9.431 -5.200 -22.430 . 1
ATOM 1423 N NH1 ARG A 273 -4.319 3.406 -27.519 . 1
ATOM 1424 N NH2 ARG A 273 -2.573 2.173 -28.318 . 1
ATOM 2228 S SG CYS B 176 -0.772 -11.919 -13.873 . 1
ATOM 2252 N ND1 HIS B 179 -3.637 -13.433 -15.284 . 1
ATOM 2730 S SG CYS B 238 -0.921 -15.740 -14.394 . 1
ATOM 2756 S SG CYS B 242 -1.081 -13.424 -17.490 . 1
ATOM 2796 N NE ARG B 248 6.218 -10.482 -24.908 . 1
ATOM 2994 N NH1 ARG B 273 3.797 -17.587 -27.674 . 1
ATOM 2995 N NH2 ARG B 273 1.955 -16.388 -28.353 . 1
ATOM 3799 S SG CYS D 176 -32.258 -16.247 -13.921 . 1
ATOM 3823 N ND1 HIS D 179 -29.357 -14.864 -15.222 . 1
ATOM 4301 S SG CYS D 238 -32.161 -12.381 -14.280 . 1
ATOM 4327 S SG CYS D 242 -32.076 -14.641 -17.566 . 1
ATOM 4367 N NE ARG D 248 -39.621 -17.057 -24.832 . 1
ATOM 4565 N NH1 ARG D 273 -37.006 -9.895 -27.371 . 1
ATOM 4566 N NH2 ARG D 273 -35.229 -11.135 -28.127 . 1
ATOM 5370 S SG CYS C 176 -33.288 -25.269 -14.313 . 1
ATOM 5394 N ND1 HIS C 179 -36.101 -26.670 -15.813 . 1
ATOM 5872 S SG CYS C 238 -33.622 -29.123 -14.944 . 1
ATOM 5898 S SG CYS C 242 -33.430 -26.661 -17.975 . 1
ATOM 5938 N NE ARG C 248 -25.650 -23.878 -24.923 . 1
ATOM 6136 N NH1 ARG C 273 -28.230 -30.862 -28.014 . 1
ATOM 6137 N NH2 ARG C 273 -29.973 -29.572 -28.789 . 1
ATOM 6389 O OP1 DT E 6 -38.490 -14.017 -26.787 . 1
ATOM 6390 O OP2 DT E 6 -37.764 -12.365 -28.644 . 1
ATOM 6595 O OP2 DT E 16 -5.600 1.118 -28.798 . 1
ATOM 6693 O OP1 DG F 2 9.246 3.131 -41.874 . 1
ATOM 6694 O OP2 DG F 2 7.663 1.916 -40.238 . 1
ATOM 6777 O OP1 DT F 6 5.479 -13.583 -26.890 . 1
ATOM 6778 O OP2 DT F 6 4.922 -15.180 -28.854 . 1
ATOM 6838 O OP1 DC F 9 -12.521 -5.443 -24.170 . 1
ATOM 6982 O OP1 DT F 16 -26.327 -27.163 -27.051 . 1
ATOM 6983 O OP2 DT F 16 -26.939 -28.487 -29.188 . 1
HETATM 7061 ZN ZN ZN A 1 1.034 -1.207 -15.519 . 1
HETATM 7062 ZN ZN ZN B 1 -1.531 -13.658 -15.267 . 1
HETATM 7063 ZN ZN ZN D 1 -31.512 -14.498 -15.286 . 1
HETATM 7064 ZN ZN ZN C 1 -34.089 -26.957 -15.850 . 1
#
'''
        digest=hashlib.sha256(source.encode()).hexdigest()
        self.assertEqual(digest,'96fef3368ae642a5fe9fafd6c76cfcc1bcb0097c99887bc43eb451ccaf613d63')
        expected={
            'phosphate-contact-candidate':{(219,6693),(219,6694),(1228,6838),
                (1423,6595),(1424,6595),(2796,6777),(2994,6778),(2995,6778),
                (4367,6389),(4565,6390),(4566,6390),(5938,6982),(6136,6983),(6137,6983)},
            'metal-coordination-candidate':{(657,7061),(681,7061),(1159,7061),(1185,7061),
                (2228,7062),(2252,7062),(2730,7062),(2756,7062),
                (3799,7063),(3823,7063),(4301,7063),(4327,7063),
                (5370,7064),(5394,7064),(5872,7064),(5898,7064)},
        }
        parsed=parse_structure(source)
        self.assertEqual(len(parsed['atoms']),43)
        whole=geometry(parsed,distance_bin=0.1,top=300)
        for label,pairs in expected.items():
            with self.subTest(label=label):
                report=geometry(parsed,labels=[label],distance_bin=0.1,top=300)
                refs=report['atom_references']
                actual={tuple(sorted(int(refs[str(i)]['id']) for i in c['atoms']))
                        for c in report['contacts']}
                self.assertEqual(actual,pairs)
                self.assertEqual(report['listed_contacts'],len(pairs))
                self.assertEqual(report['source_sha256'],digest)
                self.assertEqual(report['contact_count'],whole['contact_count'])
                self.assertEqual(report['distance_histogram'],whole['distance_histogram'])
                for contact in report['contacts']:
                    first,second=(refs[str(i)] for i in contact['atoms'])
                    distance=math.dist(tuple(first[k] for k in ('x','y','z')),
                                       tuple(second[k] for k in ('x','y','z')))
                    self.assertEqual(contact['distance_angstrom'],round(distance,6))
        self.assertEqual(whole['contact_types']['ionic-contact-candidate'],14)

    def test_rna_edge_atom_types_distance_and_isolation(self):
        first=Atom('1','N6','N','A','A','1','1','A',0,0,0)
        second=Atom('2','O4','O','U','A','2','1','A',2.4,0,0)
        wc='rna-wc-edge-candidate'; wobble='rna-wobble-edge-candidate'
        for distance,expected in ((0,0),(2.399,0),(2.4,1),(3.5,1),(3.501,0)):
            for atoms in ([first,replace(second,x=distance)],[replace(second,x=distance),first]):
                with self.subTest(distance=distance,order=atoms[0].id):
                    report=geometry({'atoms':atoms,'source_sha256':'fixture'},cutoff=4,labels=[wc])
                    self.assertEqual(report['listed_contacts'],expected)
                    self.assertNotIn('hydrogen-bond-candidate',report['contact_types'])
        for bad in (replace(second,residue='DT'),replace(second,residue='PSU'),
                    replace(second,name='O2'),replace(second,element='N'),
                    replace(second,hetero=True),replace(second,model='2'),
                    replace(second,altloc='B')):
            with self.subTest(bad=bad):
                report=geometry({'atoms':[first,bad],'source_sha256':'fixture'},labels=[wc,wobble])
                self.assertEqual(report['listed_contacts'],0)
        donor=replace(first,residue='G',name='N1')
        acceptor=replace(second,name='O2',x=2.9)
        report=geometry({'atoms':[donor,acceptor],'source_sha256':'fixture'},labels=[wobble])
        self.assertEqual(report['listed_contacts'],1)
        self.assertNotIn(wc,report['contact_types'])
        # Preserve a recognized RNA-associated monatomic Mn(II) ion proxy.
        mn=replace(first,name='MN',residue='MN',element='MN',hetero=True)
        phosphate=replace(second,name='OP1',x=2.2)
        report=geometry({'atoms':[mn,phosphate],'source_sha256':'fixture'})
        self.assertTrue({'ionic-contact-candidate','phosphate-contact-candidate',
                         'metal-coordination-candidate'} <= set(report['contacts'][0]['labels']))

    def test_p53_9eww_rna_edge_excerpt(self):
        # Original 9EWW atom IDs, coordinate fields and eight reduced deposited rows.
        # Source SHA-256: 8bb224f632deeb951978c09addd9121c86e4e6d79b595ba95191c956b21b4f87
        # SSIS run 48046691973 / artifact 16162390599; reduced excerpt, not full structure.
        source='''data_9eww_rna_edge_excerpt
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.label_alt_id
_atom_site.pdbx_PDB_model_num
_atom_site.label_seq_id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
ATOM 45 O O4 U A 1 93.994 87.518 63.487 . 1 2 O4 U A
ATOM 75 O O6 G A 2 93.555 91.359 64.482 . 1 3 O6 G A
ATOM 76 N N1 G A 2 95.759 90.861 64.210 . 1 3 N1 G A
ATOM 78 N N2 G A 2 97.994 90.473 63.794 . 1 3 N2 G A
ATOM 633 N N6 A A 19 81.752 105.966 112.741 . 1 20 N6 A A
ATOM 634 N N1 A A 19 81.563 103.977 113.900 . 1 20 N1 A A
ATOM 1235 N N3 U A 38 84.458 103.701 113.873 . 1 39 N3 U A
ATOM 1237 O O4 U A 38 84.565 105.579 112.631 . 1 39 O4 U A
ATOM 1841 O O2 U A 57 85.150 70.252 105.392 . 1 58 O2 U A
ATOM 1842 N N3 U A 57 86.073 71.159 107.253 . 1 58 N3 U A
ATOM 2194 O O6 G A 68 88.514 71.662 105.804 . 1 69 O6 G A
ATOM 2195 N N1 G A 68 87.612 70.671 103.966 . 1 69 N1 G A
ATOM 3145 O O2 C A 98 98.019 92.343 61.706 . 1 99 O2 C A
ATOM 3146 N N3 C A 98 95.793 92.662 61.945 . 1 99 N3 C A
ATOM 3148 N N4 C A 98 93.542 93.004 62.156 . 1 99 N4 C A
ATOM 3179 N N4 C A 99 93.462 89.890 60.851 . 1 100 N4 C A
#
loop_
_struct_conn.id
_struct_conn.conn_type_id
_struct_conn.ptnr1_auth_asym_id
_struct_conn.ptnr1_auth_comp_id
_struct_conn.ptnr1_auth_seq_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_auth_asym_id
_struct_conn.ptnr2_auth_comp_id
_struct_conn.ptnr2_auth_seq_id
_struct_conn.ptnr2_label_atom_id
_struct_conn.details
hydrog1 hydrog A U 1 O4 A C 99 N4 'U-C MISPAIR'
hydrog2 hydrog A G 2 N1 A C 98 N3 'WATSON-CRICK'
hydrog3 hydrog A G 2 N2 A C 98 O2 'WATSON-CRICK'
hydrog4 hydrog A G 2 O6 A C 98 N4 'WATSON-CRICK'
hydrog32 hydrog A A 19 N1 A U 38 N3 'WATSON-CRICK'
hydrog33 hydrog A A 19 N6 A U 38 O4 'WATSON-CRICK'
hydrog69 hydrog A U 57 N3 A G 68 O6 'TYPE_28_PAIR'
hydrog70 hydrog A U 57 O2 A G 68 N1 'TYPE_28_PAIR'
#
'''
        digest=hashlib.sha256(source.encode()).hexdigest()
        self.assertEqual(digest,'3489ac5b620ab5cb36e2dc12d4f02728d83829ccfb62ac34729a32c688182b79')
        whole=structure_analysis(source,include_connections=True,distance_bin=0.1,top=300)
        self.assertEqual(whole['composition']['atom_count'],16)
        self.assertEqual(whole['connections']['record_counts'],{'_struct_conn':8})
        self.assertEqual(whole['connections']['records'][0]['fields']['_struct_conn.details'],'U-C MISPAIR')
        self.assertNotIn('hydrogen-bond-candidate',whole['geometry']['contact_types'])
        expected={
            'rna-wc-edge-candidate':{(75,3148):2.848942,(76,3146):2.893956,(78,3145):2.803082,
                                     (633,1237):2.841626,(634,1235):2.908252},
            'rna-wobble-edge-candidate':{(1841,2195):2.875844,(1842,2194):2.882896},
        }
        parsed=parse_structure(source)
        for label,pairs in expected.items():
            with self.subTest(label=label):
                report=geometry(parsed,labels=[label],distance_bin=0.1,top=300)
                refs=report['atom_references']
                actual={tuple(sorted(int(refs[str(i)]['id']) for i in contact['atoms'])):
                        contact['distance_angstrom'] for contact in report['contacts']}
                self.assertEqual(actual,pairs)
                self.assertEqual(report['listed_contacts'],len(pairs))
                self.assertEqual(report['source_sha256'],digest)
                self.assertEqual(report['distance_histogram'],whole['geometry']['distance_histogram'])
                self.assertEqual(report['contact_count'],whole['geometry']['contact_count'])
                self.assertEqual(report['contact_types'],whole['geometry']['contact_types'])
                limited=geometry(parsed,labels=[label],distance_bin=0.1,top=1)
                self.assertEqual(limited['contacts'],report['contacts'][:1])
                self.assertEqual(limited['omitted_contacts'],len(pairs)-1)
        self.assertEqual({report['source_sha256'] for report in whole.values()},{digest})

    def test_bin_index_lists_exactly_what_that_bin_counted(self):
        atoms=[Atom(str(i),'CA','C','ALA',str(i%2),str(i),'1','',i*1.1,(i%3)*1.2,0) for i in range(15)]
        structure={'atoms':atoms,'source_sha256':'bins'}
        counts=geometry(structure,cutoff=3,distance_bin=0.5)['distance_histogram']['counts']
        for i,count in enumerate(counts):
            doc=geometry(structure,cutoff=3,distance_bin=0.5,bin_index=i,top=1000)
            self.assertEqual((doc['listed_contacts'],len(doc['contacts']),doc['listed_bin']),(count,count,[i*0.5,(i+1)*0.5]))
            self.assertTrue(all(i*0.5<=c['distance_angstrom']<=(i+1)*0.5 for c in doc['contacts']))
            self.assertEqual(doc['distance_histogram']['counts'],counts)                 # the histogram stays whole
        both=geometry(structure,cutoff=3,distance_bin=0.5,bin_index=5,labels=('interface-contact',),top=1000)
        self.assertTrue(all('interface-contact' in c['labels'] for c in both['contacts']))
        for bad in (dict(bin_index=0),dict(distance_bin=0.5,bin_index=6),dict(distance_bin=0.5,bin_index=-1),
                    dict(distance_bin=0.5,bin_index=True)):
            with self.assertRaises(ValueError): geometry(structure,cutoff=3,**bad)

    def test_structure_graph_carries_the_histogram_of_its_model(self):
        atoms=[Atom('1','C','C','ALA','A','1','1','',0,0,0),Atom('2','C','C','ALA','A','2','1','',1.5,0,0),
               Atom('3','C','C','ALA','A','1','2','',0,0,0),Atom('4','C','C','ALA','A','2','2','',2.5,0,0)]
        structure={'atoms':atoms,'source_sha256':'models'}
        graph=structure_graph(structure,model='2',cutoff=3,distance_bin=1)
        self.assertEqual((graph['contact_count'],graph['distance_histogram']['counts']),(1,[0,0,1]))   # model 2 only
        self.assertNotIn('distance_histogram',structure_graph(structure,model='1',cutoff=3))

    def test_hydrogen_index_preserves_residue_model_altloc_and_best_angle(self):
        # Only explicit H in the donor's residue and model may supply an angle.
        # Each negative fixture has the same N/O geometry; decoys must not
        # turn that ordinary contact into a hydrogen bond candidate.
        donor=Atom('1','N','N','ALA','A','1','1','A',0,0,0)
        acceptor=Atom('2','O','O','GLY','A','2','1','A',2.8,0,0)
        good=Atom('3','H','H','ALA','A','1','1','A',1,0,0)
        decoys=[
            replace(good,model='2'),
            replace(good,chain='B'),
            replace(good,residue_id='3'),
            replace(good,altloc='B'),
            replace(good,element='C'),
            replace(good,x=0.1),
            replace(good,x=-1),
        ]
        for hydrogen in [None,*decoys]:
            with self.subTest(hydrogen=hydrogen):
                atoms=[donor,acceptor]+([] if hydrogen is None else [hydrogen])
                report=geometry({'atoms':atoms,'source_sha256':'fixture'})
                contact=next(c for c in report['contacts'] if c['atoms']==[0,1])
                self.assertIsNone(contact['hydrogen_angle_degrees'])
                self.assertNotIn('hydrogen-bond-candidate',contact['labels'])
        bent=replace(good,id='4',y=0.25)
        for hydrogens in ([bent,good],[good,bent]):
            with self.subTest(hydrogens=hydrogens):
                atoms=[donor,acceptor,*decoys,*hydrogens]
                report=geometry({'atoms':atoms,'source_sha256':'fixture'},
                                labels=['hydrogen-bond-candidate'],top=1,distance_bin=0.1)
                self.assertEqual(report['contacts'][0]['atoms'],[0,1])
                self.assertEqual(report['contacts'][0]['hydrogen_angle_degrees'],180)
                self.assertEqual(report['atom_references']['0']['id'],'1')
                self.assertEqual(report['atom_references']['1']['id'],'2')

    def test_explicit_hydrogen_angle_candidate(self):
        atoms=[Atom('1','N','N','ALA','A','1','1','',0,0,0),
               Atom('2','H','H','ALA','A','1','1','',1,0,0),
               Atom('3','O','O','ALA','A','2','1','',2.8,0,0)]
        report=geometry({'atoms':atoms,'source_sha256':'fixture'})
        heavy=next(c for c in report['contacts'] if c['atoms']==[0,2])
        self.assertEqual(heavy['hydrogen_angle_degrees'],180)
        self.assertIn('hydrogen-bond-candidate',heavy['labels'])
        self.assertEqual(report['atom_references']['0']['id'],'1')

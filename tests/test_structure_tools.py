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
        for element,charge in [('NA',1),('K',1),('MG',2),('CA',2),('CL',-1)]:
            ion=replace(mg,name=element,element=element,residue=element)
            self.assertEqual(_charge_site(ion),(charge,True))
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

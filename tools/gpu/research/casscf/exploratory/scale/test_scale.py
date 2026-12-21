"""Recheck the records without a GPU or the 12.8 GiB CAS(14,14) file."""
import json
import tempfile
from pathlib import Path
import unittest

from capacity import HERE
from diagnostics import read_log, energy_vector
from csf_counts import estimate, validate_counts


class ScaleTests(unittest.TestCase):
    def test_inputs(self):
        for name, (electrons, roots, first, last) in {
            'naphthalene': (68, 3, 30, 39),
            'stilbene14': (96, 3, 42, 55),
        }.items():
            f = HERE / 'inputs' / (name + '.json')
            m, h, c = json.loads(f.read_text())['bagel']
            self.assertEqual(c['nstate'], roots)
            self.assertEqual(sum({'C': 6, 'H': 1}[a['atom']] for a in m['geometry']), electrons)
            self.assertEqual(2 * c['nclosed'] + c['nact'], electrons)
            self.assertEqual((c['nclosed'] + 1, c['nclosed'] + c['nact']), (first, last))
            self.assertEqual(h['thresh'], 1e-10 if name == 'naphthalene' else 1e-8)
            self.assertEqual(c['thresh'], 1e-8)

    def test_invalid_snapshot(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch)
            (folder / 'exit.txt').write_text('1')
            with self.assertRaisesRegex(ValueError, 'Failed process'):
                read_log(folder)
        for values in ('1 2', '1 2 inf', '1 nan 3'):
            with self.assertRaises(ValueError):
                energy_vector(values, 3)

    def test_table_counts(self):
        data = json.loads((HERE / 'memory.json').read_text())
        self.assertEqual(validate_counts(), data['checks'])
        for row in data['tables']:
            x = estimate(row['norb'], 1)
            for key in ['u_nnz', 'ordered_e_nnz']:
                self.assertEqual(row[key], x[key])
        self.assertEqual(estimate(10, 13), data['naphthalene'])
        self.assertEqual(estimate(14, 3), data['stilbene'])
        self.assertEqual(data['stilbene']['bytes']['bgcsf_file'], 13745036064)
        self.assertGreater(data['stilbene']['GiB']['gpu_sigma_b_w_plus_ordered'], 24)

    def test_capacity_probe(self):
        d = HERE / 'results'
        cap = json.loads((d / 'stilbene_capacity.json').read_text())
        self.assertTrue(cap['fallback'])
        self.assertFalse(cap['converged'])
        self.assertEqual(cap['table_generation']['bytes'], estimate(14, 3)['bytes']['bgcsf_file'])


if __name__ == '__main__':
    unittest.main()

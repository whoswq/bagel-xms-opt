"""Regression tests for exact benchmark control and geometry reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check import SOURCE, read, verify_spec
from matched import spec
from settings import template, write
from wide.report import input_for


class Matched(unittest.TestCase):
    def test_only_problem_size_and_roots_changed(self):
        benchmark = template('dz')
        job = read(SOURCE)
        self.assertEqual(job, spec())
        self.assertEqual(job, template('dz14'))
        self.assertEqual(job['bagel'][:2], benchmark['bagel'][:2])
        self.assertEqual(len(verify_spec(job)), 4)
        self.assertEqual(job['bagel'][2]['targets'], benchmark['bagel'][2]['targets'])

    def test_reject_drift(self):
        for parts,new in [
            ((0,'geometry',0,'xyz',0),0.671), ((0,'gpu','ozaki2_exchange_moduli'),12),
            ((1,'thresh'),1.e-8), ((2,'targets',1,'plane',1),6),
            ((3,'maxiter'),300), ((3,'nstate'),5),
            ((3,'casscf_opt','orbital_extrapolation'),True)
        ]:
            with self.subTest(parts=parts):
                job=spec()
                node=job['bagel']
                for k in parts[:-1]:
                    node=node[k]
                node[parts[-1]]=new
                with self.assertRaises(ValueError):
                    verify_spec(job)

    def test_old_and_matched_inputs_are_not_interchangeable(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            job=spec()
            cas=job['bagel'][-1]
            cas['csf_table']=str(folder/cas['csf_table'])
            write(folder/'input.json',job)
            self.assertEqual(input_for(folder,source=SOURCE),spec()['bagel'][-1])
            with self.assertRaises(ValueError):
                input_for(folder,tight=True)


if __name__=='__main__':
    unittest.main()

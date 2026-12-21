"""Deterministic checks for matching wavefunctions across two nested CAS spaces."""
import itertools
from types import SimpleNamespace
import unittest

import numpy as np

from compare import Snapshot, characterize, differences


class TestStates(unittest.TestCase):
    def test_energy_and_gap_tolerances(self):
        ref = SimpleNamespace(states=3, energy=np.array([-996.,-995.8,-995.75]))
        run = SimpleNamespace(states=3, energy=ref.energy+[0.,5.e-13,4.e-11])
        stats = differences(run,ref)
        self.assertEqual(stats['failed'],0)
        self.assertEqual(stats['tolerance_Eh'], 1.e-9)
        run.energy = ref.energy + [0., 7.e-10, -7.e-10]
        self.assertEqual(differences(run, ref)['failed'], 1)
        mixed = stats['mixed_1e_minus_12']
        self.assertEqual(mixed['abs_fallback_keys'],['gap10'])
        self.assertEqual(mixed['failed_keys'],['gap20','gap21'])

    def test_embed_closed(self):
        # Promote one doubly occupied orbital to the active space. In the
        # small basis it is present in every string and precedes the old CAS.
        old = np.array([[0,1],[0,2]])
        new = np.array(list(itertools.combinations(range(4),2)))
        small = np.zeros((3,2,2))
        small[0,0,0] = small[1,1,1] = 1.
        small[2,0,1] = small[2,1,0] = 1./np.sqrt(2)
        large = np.zeros((3,6,6))
        large[:,:2,:2] = small
        a = Snapshot(np.eye(5)[:,:4],small,(old,old)).normalized(1)
        b = Snapshot(np.eye(5),large,(new,new)).normalized(1)
        for left,right in [(a,b),(b,a)]:
            result = characterize(left,right,1)
            np.testing.assert_allclose(result['abs_overlap'],np.eye(3),atol=1.e-14)
            np.testing.assert_allclose(result['right_in_left_CAS'],np.ones(3),atol=1.e-14)
            np.testing.assert_allclose(result['left_in_right_CAS'],np.ones(3),atol=1.e-14)
        b.ci[1].fill(0.)
        b.ci[1,2,2] = 1.
        result = characterize(a,b,1)
        np.testing.assert_allclose(result['right_in_left_CAS'],[1.,0.,1.],atol=1.e-14)
        np.testing.assert_allclose(result['S12_singular'],[1.,0.],atol=1.e-14)

    def test_signed_svd(self):
        # The unsigned 2x2 matrix here has rank one. Both true singular
        # values must be one because only the basis of the span changes.
        states = np.array([np.diag(x) for x in np.eye(3)])
        bits = np.arange(3).reshape(-1,1)
        x = Snapshot(np.eye(4),states,(bits,bits)).normalized(1)
        change = np.array([[1.,1.],[-1.,1.]])/np.sqrt(2.)
        rotated = states.copy()
        rotated[1:] = np.einsum('ij,jab->iab',change,states[1:])
        y = Snapshot(np.eye(4),rotated,(bits,bits)).normalized(1)
        result = characterize(x,y,1)
        np.testing.assert_allclose(result['S12_singular'],np.ones(2),atol=1.e-14)
        np.testing.assert_allclose(np.array(result['abs_overlap'])[1:,1:],abs(change),atol=1.e-14)


if __name__ == '__main__':
    unittest.main()

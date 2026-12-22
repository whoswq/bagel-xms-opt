import math
from unittest import TestCase

from tools.gpu.bench.accuracy import energy, measure, operator, states, vectors


class Accuracy(TestCase):
    def test_thresholds(self):
        self.assertEqual(energy(0., 1.e-9)['accuracy'], 'within_target')
        self.assertEqual(energy(0., math.nextafter(1.e-9, math.inf))['accuracy'], 'over_target')
        self.assertEqual(energy(-100., -100.+5.e-9)['accuracy'], 'over_target')
        self.assertEqual(measure(1000., 1.)['accuracy'], 'investigate')
        self.assertEqual(energy(0., 1.e-6)['accuracy'], 'investigate')
        for x in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                energy(0., x)

    def test_gaps(self):
        diff = dict(states([0., 1., 2.], [8.e-10, 1.-8.e-10, 2.]))
        self.assertEqual(len(diff), 6)
        self.assertEqual(diff['E1-E0']['accuracy'], 'over_target')
        self.assertEqual(diff['E1']['accuracy'], 'within_target')

    def test_vectors(self):
        small = list(vectors([0.]*3, [8.e-9, 8.e-9, 0.]))[0]
        self.assertEqual(small['accuracy'], 'over_target')
        self.assertEqual(list(vectors([10.,0.,0.], [10.+2.e-8,0.,0.]))[0]['accuracy'], 'within_target')
        a = [1.,0.,0., -2.,0.,0.]
        b = [1.,0.,0., 2.,0.,0.]
        self.assertEqual([x['phase'] for x in vectors(a,b,True)], [-1, -1])
        self.assertEqual([x['error'] for x in vectors(a,b,True)], [2., 0.])
        self.assertEqual([x['error'] for x in vectors(a,b)], [0., 4.])

    def test_frobenius(self):
        diff = operator([([0.], [6.e-12], [2]), ([0.], [6.e-12], [1])])
        self.assertEqual(diff['count'], 3)
        self.assertEqual(diff['accuracy'], 'over_target')
        self.assertAlmostEqual(diff['ratio'], math.sqrt(3)*.6)
        with self.assertRaises(ValueError):
            operator([([0.], [], [1])])

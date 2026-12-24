"""Sparse table layout fixtures for memory-only CI preflight."""
from pathlib import Path
import struct
import tempfile
import unittest

from tools.gpu.research.caspt2.csf_capacity import estimate, HEADER


class Capacity(unittest.TestCase):
    def layout(self, n=2, rows=3, det=4, edges=8):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/'fixture.bgcsf'
        with path.open('wb') as stream:
            stream.write(HEADER.pack(b'BGCSF01\n', n, n//2, n//2, det, rows, edges))
            stream.seek(8*rows, 1)
            stream.write(struct.pack('<Q', det))
            stream.truncate(stream.tell()+12*det+8*(n*n*rows+1)+12*edges)
        return path

    def test_minimum(self):
        path = self.layout()
        report = estimate(path, 2, 79)
        self.assertTrue(report['ci_workspace']['fits_chunk'])
        self.assertFalse(estimate(path, 2, 78)['ci_workspace']['fits_chunk'])
        self.assertEqual(report['host_bytes']['table'], 80+88+200)
        self.assertEqual(report['host_bytes']['z_symmetric_csr'], 136)
        self.assertEqual(report['host_bytes']['z_unfused_team'], 240)
        self.assertEqual(report['device_bytes']['rdm_cached_fixed'], 200+5*96)
        self.assertTrue(all(report['device_index_checks'].values()))

    def test_streamed_offset_width(self):
        for edges, offsets in ((2**32-1, 56), (2**32, 104)):
            report = estimate(self.layout(edges=edges), 2)
            self.assertEqual(report['device_bytes']['ci_rows_fixed'], offsets+12*edges+8*3*7)

    def test_word_count_exceeds_index_range(self):
        path = self.layout(14, 2760615, 11778624, 685917766)
        report = estimate(path, 3, rdm_tile=2688)
        host = report['host_bytes']
        self.assertEqual(host['state_rdm_roots'], 8*2760615*3)
        self.assertEqual(host['state_rdm_window'], 8*2760615*(2+3*196))
        self.assertEqual(host['state_rdm_bra_transpose'], 8*2760615*196)
        self.assertLess(host['state_rdm_roots']+host['state_rdm_window'], host['state_rdm_cache'])
        examples = report['projection_examples_bytes']
        self.assertEqual(examples['ci_rows_two_rhs_fock_direct4'], 16225910816)
        self.assertEqual(examples['rdm_streamed_three_panels'], 17348750480)
        self.assertEqual(report['ci_workspace']['dense_min_words'], 2733028156)
        self.assertEqual(report['ci_workspace']['min_words'], 35946897)
        self.assertFalse(report['ci_workspace']['dense_fits_signed_int'])
        self.assertEqual(report['ci_workspace']['mode'], 'streamed')
        self.assertEqual(report['ci_workspace']['planned_words'], 317519828)
        self.assertEqual(report['ci_workspace']['outer'], 204104)
        self.assertEqual(report['ci_workspace']['singles'], 612317)
        self.assertEqual(estimate(path, 3, 35946897)['ci_workspace']['slab'], 1)
        self.assertFalse(estimate(path, 3, 35946896)['ci_workspace']['fits_chunk'])
        self.assertEqual(estimate(path, 3, 2733028156)['ci_workspace']['mode'], 'full')
        self.assertEqual(report['device_bytes']['z_streamed_resident_bound'], 4920845224)
        self.assertEqual(report['device_bytes']['z_streamed_final'], 8658215328)
        self.assertTrue(all(report['streamed_dimension_checks'].values()))
        self.assertTrue(report['ci_workspace']['blas_extents_fit'])
        self.assertFalse(any(report['device_index_checks'].values()))

    def test_malformed(self):
        path = self.layout()
        with self.assertRaises(ValueError):
            estimate(path, 0)
        with self.assertRaises(ValueError):
            estimate(path, 1, 2**61)
        with self.assertRaises(ValueError):
            estimate(path, 1, rdm_tile=4)
        with path.open('ab') as stream:
            stream.write(b'x')
        with self.assertRaises(ValueError):
            estimate(path, 2)

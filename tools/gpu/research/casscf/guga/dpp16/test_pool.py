"""Reservation lifecycle tests, using a temporary cgroup.events fixture."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pool


class PoolTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        env = patch.dict(os.environ, GUGA_POOL_BYTES='4000000000', GUGA_POOL_DIR=work.name)
        env.start()
        self.addCleanup(env.stop)

    def test_active_and_released(self):
        events = self.work/'cgroup.events'
        events.write_text('populated 1\n')
        self.assertEqual(pool.reserve(3_000_000_000),3_000_000_000)
        pool.activate(self.work,3_000_000_000)
        self.assertEqual(pool.reserve(3_000_000_000),1_000_000_000)
        with self.assertRaises(ValueError):
            pool.reserve(3_000_000_000)
        events.write_text('populated 0\n')
        self.assertEqual(pool.reserve(3_000_000_000),3_000_000_000)

    def test_consistency(self):
        pool.reserve(1_000_000_000)
        with self.assertRaises(ValueError):
            pool.activate(self.work,2_000_000_000)
        os.environ['GUGA_POOL_BYTES']='5000000000'
        with self.assertRaises(ValueError):
            pool.reserve(1_000_000_000)

    def test_no_incomplete_configuration(self):
        del os.environ['GUGA_POOL_DIR']
        with self.assertRaises(ValueError):
            pool.reserve(1_000_000_000)
        del os.environ['GUGA_POOL_BYTES']
        self.assertEqual(pool.reserve(1_000_000_000),1_000_000_000)


if __name__ == '__main__':
    unittest.main()

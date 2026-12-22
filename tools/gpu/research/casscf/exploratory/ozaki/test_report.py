"""Offline checks for the archived scan and malformed data."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import report


here = Path(os.environ.get("BAGEL_OZAKI_ARCHIVE", "."))


class TestReport(unittest.TestCase):
    @unittest.skipUnless(os.getenv("BAGEL_OZAKI_ARCHIVE"), "set BAGEL_OZAKI_ARCHIVE for historical scan")
    def test_archived(self):
        data = report.summarize(here)
        self.assertEqual(json.loads((here/'results.json').read_text()), json.loads(json.dumps(data)))
        self.assertEqual(40, len(data['results']))
        self.assertEqual(0, data['counters']['20']['failed'])
        self.assertGreater(data['counters']['12']['failed'], 0)
        for key in ('response_counters', 'projected_counters', 'df_counters', 'hvp_counters'):
            self.assertEqual(set(report.HVP_LABELS), set(data[key]))
            self.assertTrue(all(r['count'] == 2 for r in data[key].values()))

    def test_bad_scan(self):
        original = ["BEGIN spectral " + " ".join(map(str, report.STAGES["white"]["spectral"]))]
        original.extend(f"RESULT spectral {mod} 1 1 0 1 1 1" for mod in report.MODES)
        original.extend(["DONE white", "Z"])
        self.assertEqual(len(report.parse(original, "white")), len(report.MODES))
        line = next(s for s in original if s.startswith('RESULT '))
        for invalid in (original[:-1], original + ['shell error'],
                        [s for s in original if s != line],
                        [line if s.startswith('RESULT ') else s for s in original],
                        [s.replace(line.split()[5], 'nan') if s == line else s for s in original]):
            with self.assertRaises(ValueError):
                report.parse(invalid, 'white')

    @unittest.skipUnless(os.getenv("BAGEL_OZAKI_ARCHIVE"), "set BAGEL_OZAKI_ARCHIVE for historical scan")
    def test_hvp_mismatch(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output/'hvp.txt').write_text((here/'hvp.txt').read_text())
            data = json.loads((here/'hvp.json').read_text())
            data['mode']['comparisons']['13']['failed'] ^= 1
            (output/'hvp.json').write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                report.hvp_summary(output, 'hvp', '')


if __name__ == '__main__':
    unittest.main()

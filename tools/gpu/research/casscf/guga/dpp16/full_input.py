"""Recreate the pre-integration probe's dispatch settings."""
from pathlib import Path
import json

source = Path(__file__).resolve().parents[6] / 'examples/gpu/dpp16/input.json'
spec = json.loads(source.read_text())
spec['bagel'][0]['gpu'].update(csf=False, reuse_cas_df=False)
with Path('full.json').open('x') as dst:
    json.dump(spec, dst, indent=2)
    dst.write('\n')

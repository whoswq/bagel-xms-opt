"""Copy the canonical long-run input without generating a BGCSF01 table."""
from pathlib import Path
import shutil

source = Path(__file__).resolve().parents[6] / 'examples/gpu/dpp16/input.json'
with source.open('rb') as src, Path('full.json').open('xb') as dst:
    shutil.copyfileobj(src, dst)

"""Resolve portable CASSCF study inputs only inside their local run directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys


def table_path(name, root=None):
    path = Path(name)
    if not path.is_absolute():
        if os.environ.get('BAGEL_CSF_TABLES'):
            tables = Path(os.environ['BAGEL_CSF_TABLES'])
        else:
            workspace = os.environ.get('BAGEL_WORK') or root
            if not workspace:
                raise ValueError('Set BAGEL_CSF_TABLES or BAGEL_WORK to locate the CSF table')
            tables = Path(workspace) / 'cas-all-1219/tables'
        path = tables / path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve(strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--copy-seed', action='store_true')
    args = parser.parse_args()
    spec = json.load(sys.stdin)
    cas = spec['bagel'][-1]
    cas['csf_table'] = str(table_path(cas['csf_table']))
    if args.copy_seed and 'abcd_mo' in cas:
        with Path(cas['abcd_mo']).open('rb') as src, Path('seed.bin').open('xb') as dst:
            shutil.copyfileobj(src, dst)
    print(json.dumps(spec, indent=2))


if __name__ == '__main__':
    main()

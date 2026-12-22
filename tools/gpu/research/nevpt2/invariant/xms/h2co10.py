"""One CASCI(10,10) XMS run on formaldehyde SA-CASSCF(8,8) orbitals."""

import argparse
import json
import os
from pathlib import Path
import re

from benchmark import export, field, parse_smith, reference, require, run, save, smith


def prepare(folder, parent, bagel, probe):
    require(json.loads((parent / 'reference.json').read_text()) == reference('h2co8'),
            'expected the matched formaldehyde SA-CASSCF(8,8) reference')
    folder.mkdir(parents=True)
    (folder / 'start.archive').symlink_to((parent / 'ref.archive').resolve(strict=True))
    cas = reference('h2co10')['bagel'][2]
    cas.update(algorithm='noopt')
    job = dict(bagel=[dict(title='load_ref', file='start'), cas, dict(title='save_ref', file='ref')])
    save(folder / 'reference.json', job)
    save(folder / 'smith.json', smith())
    run(folder, 'reference', bagel, 'reference.json')
    mo = run(folder, 'mo.0', probe, 'ref', 'export')
    save(folder / 'metadata.json', export(folder, mo, 'h2co10'))
    run(folder, 'xms.0', probe, 'ref', 'smith.json')


def summarize(folder):
    def load(name):
        return json.loads((folder / name).read_text())

    log = (folder / 'reference.log').read_text()
    require('No orbital optimization will be performed!' in log and 'METHOD: LOAD_REF' in log,
            'expected fixed orbitals from the archive')
    rows = re.findall(r'^\s*\d+ +([01]) +\* +\S+ +(\S+)', log, re.M)[-2:]
    require([i for i, _ in rows] == ['0', '1'] and all(0 <= float(r) <= 1.e-11 for _, r in rows),
            'CASCI convergence failure')
    xms_log = (folder / 'xms.0.log').read_text()
    xms = parse_smith(xms_log)
    xms['rdm_and_denominator_s'] = float(re.search(r'RDM \+ denominator evaluation\s+(\S+)', xms_log)[1])
    xms['gap_Eh'] = xms['energies_Eh'][1] - xms['energies_Eh'][0]
    transform = float(field((folder / 'mo.0.log').read_text(), 'MO_EXPORT')[4])
    result = dict(orbital_source=reference('h2co8'), input=load('reference.json'),
                  reference=load('metadata.json'), casci_residuals=[float(r) for _, r in rows],
                  smith=load('smith.json'),
                  cpu_threads=1, affinity=sorted(os.sched_getaffinity(0)), xms=xms, transform_s=transform)
    save(folder / 'results.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bagel', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True, help='h2co8.py reference directory')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BAGEL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    prepare(args.out, args.parent, args.bagel.resolve(strict=True), args.probe.resolve(strict=True))
    summarize(args.out)

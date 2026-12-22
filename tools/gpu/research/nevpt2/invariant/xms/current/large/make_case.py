"""Verify and bundle a fresh CASCI(10,10) expansion on SA2-CASSCF(8,8) orbitals."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import struct
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import (ROOT, build_info, check_spectrum, execute, field, parse_reference,
                        reference, require, save, smith)
from benchmark import parse_smith
import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify(args):
    source = args.source
    record = read(source/'results.json')
    prior = (source/'start.archive').resolve(strict=True).parent
    require(read(prior/'reference.json') == record['orbital_source'] == reference('h2co8'),
            'unrecognized parent CASSCF job')
    parse_reference((prior/'reference.log').read_text(), 'h2co8')
    cas = reference('h2co10')['bagel'][2]
    cas.update(algorithm='noopt')
    require(record['input']['bagel'][1] == cas and record['smith'] == smith() and
            max(record['casci_residuals']) <= 1.e-11 and
            record['affinity'] == sorted(os.sched_getaffinity(0)), 'wrong CASCI job')
    data = record['reference']
    with np.load(source/'input.npz', allow_pickle=False) as arrays:
        require(arrays['ci'].shape == (63504, 2) and arrays['h'].shape == (38, 38)
                and arrays['eri'].shape == (38,)*4 and arrays['nclosed'] == 3 and arrays['nact'] == 10
                and np.array_equal(arrays['nelec'], [5, 5]) and np.array_equal(arrays['cas_energies'], data['cas_Eh'])
                and np.linalg.norm(arrays['ci'].T @ arrays['ci']-np.eye(2)) < 1.e-10
                and data['cas_check_max_abs_Eh'] < 1.e-9 and data['cas_gap_check_abs_Eh'] < 1.e-9,
                'invalid export')
    profile = parse_smith((source/'xms.0.log').read_text())
    require(all(record['xms'][k] == v for k, v in profile.items()), 'XMS result changed')
    return record


def populate(args, record):
    target = args.out/'ci10'
    target.mkdir()
    for filename in ('ref.archive', 'input.npz'):
        shutil.copy2(args.source/filename, target/filename)
    e0, e1 = record['xms']['energies_Eh']
    (target/'expected').write_text(f'{e0} {e1}\n')
    for mode in ('cpu', 'cpu-csf', 'gpu-det', 'gpu-csf', 'audit-csf'):
        config = args.package/'h2co8'/(mode+'.json')
        options = read(config)['smith']
        expected = smith()['smith']
        if mode.endswith('csf'):
            expected.update(ci_basis='csf', csf_table='cas.bgcsf')
        if not mode.startswith('cpu'):
            expected['smith_opt'].update(gpu_df=True, gpu_residual=True, gpu_subspace=True,
                    gpu_rdm=mode.endswith('csf'), gpu_verify=mode.startswith('audit'), ozaki='off')
        require(options == expected, 'unexpected XMS configuration')
        shutil.copy2(config, target/config.name)
    subprocess.run([sys.executable, '-B', ROOT/'tools/csf_table/generate_bgcsf.py',
                    '--norb', '10', '--nelec', '10', '--out', target/'cas.bgcsf'], check=True)
    with (target/'cas.bgcsf').open('rb') as stream:
        header = struct.unpack('<8s6Q', stream.read(56))
    require(header[:-1] == (b'BGCSF01\n', 10, 5, 5, 63504, 19404), 'unexpected CSF dimensions')
    script = (args.package/'run.sh').read_text()
    runner = args.out/'run10.sh'
    require('set -- lih water h2co h2co8;' in script and 'lih|water|h2co|h2co8)' in script,
            'review changed package entry point')
    runner.write_text(script.replace('set -- lih water h2co h2co8;', 'set -- ci10;')
                      .replace('lih|water|h2co|h2co8)', 'ci10)'))
    runner.chmod(0o755)
    with tarfile.open(args.out/'ci10.tar.gz', 'w:gz', compresslevel=6) as archive:
        archive.add(target, arcname='ci10')
        archive.add(runner, arcname='run10.sh')
    print('Prepared', args.out/'ci10.tar.gz', flush=True)
    return dict(ndet=header[4], ncsf=header[5], nnz=header[6])


def repeat_cpu(args, record):
    folder = args.out/'ci10'
    probe = args.build/'xms_probe'
    samples = [record['xms']]
    transforms = [record['transform_s']]
    for i in range(1, args.repeat):
        log, _ = execute(folder, f'xms.{i}', probe, 'ref', 'cpu.json')
        sample = parse_smith(log)
        sample['rdm_and_denominator_s'] = float(re.search(r'RDM \+ denominator evaluation\s+(\S+)', log)[1])
        sample['gap_Eh'] = sample['energies_Eh'][1]-sample['energies_Eh'][0]
        samples.append(sample)
        mo, _ = execute(folder, f'mo.{i}', probe, 'ref', 'export')
        transforms.append(float(field(mo, 'MO_EXPORT')[4]))
    spread = check_spectrum([s['energies_Eh'] for s in samples])
    return dict(samples=samples, transforms_s=transforms, max_energy_or_gap_spread_Eh=spread,
                median_s=dict(xms=median(r['seconds'] for r in samples),
                              rdm_and_denominator=median(r['rdm_and_denominator_s'] for r in samples),
                              dense_transform=median(transforms)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'source', 'package', 'out'):
        parser.add_argument('--'+key, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    require(len(os.sched_getaffinity(0)) == 1 and args.repeat > 0, 'pin one CPU core and repeat')
    os.environ['BAGEL_SHARE'] = str(ROOT/'src/basis')
    info = build_info(args.build)
    record = verify(args)
    args.out.mkdir()
    dimensions = populate(args, record)
    data = repeat_cpu(args, record)
    print(data['median_s'], flush=True)
    save(args.out/'results.json', dict(build=info, case='ci10', source=record, dimensions=dimensions,
                                       repeat=args.repeat, **data))

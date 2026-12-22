"""Exercise the transition RDM4 consumer with the existing two-state LiH fixture."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools.gpu.bench.accuracy import compare
from tools.gpu.bench.cases import ROOT, SUITE
from tools.gpu.bench.methods import mrci
from tools.gpu.bench.timings import require


def check(binary, out, cuda):
    source = ROOT / 'tools/gpu/research/caspt2/response/examples/lih-cas-chain.json'
    mol, hf, forces = json.loads(source.read_text())['bagel']
    cas, = forces['method']
    if not cuda:
        cas['casscf_opt'].pop('gpu')
    observations = []
    for name in ('full', 'default'):
        work = out/name
        work.mkdir()
        blocks = [mol, hf, cas]
        mrci.attach(blocks, cas, SUITE['methods']['mrci'], 'gpu' if cuda else 'cpu', False)
        if name == 'full':
            blocks[-1]['smith_opt'] = dict(blocks[-1]['smith_opt'], sssr_offdiag_rdm4='full')
        (work/'input.json').write_text(json.dumps(dict(bagel=blocks), indent=2)+'\n')
        with (work/'run.log').open('w') as log:
            subprocess.run([binary, 'input.json'], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
        text = (work/'run.log').read_text()
        require('EXCEPTION RAISED' not in text and 'full rdm4 only for diagonal' not in text,
                'MRCI requires full off-diagonal RDM4')
        result = dict(coverage={}, work={}, stages_s={}, energies={}, vectors={})
        mrci.parse(text, result, cas, blocks)
        observations.append(result)
    diffs = list(compare(*observations))
    require(diffs, 'Missing MRCI energies')
    print(json.dumps(dict(runs=observations, differences=diffs), indent=2))
    require(all(row['accuracy'] != 'investigate' for row in diffs), 'Investigate MRCI energy differences')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--cuda', action='store_true', help='Test a GPU CASSCF reference with CPU MRCI')
    parser.add_argument('--output', type=Path, help='Fresh diagnostic folder')
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True)
        check(args.binary.resolve(strict=True), args.output, args.cuda)
    else:
        with TemporaryDirectory() as tmp:
            check(args.binary.resolve(strict=True), Path(tmp), args.cuda)

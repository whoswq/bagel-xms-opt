"""Exercise determinant input, frozen ranges, thresholds and CPU fallback."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bench import launch, read_log, parse_result, compare, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cpu', type=Path)
    parser.add_argument('--cuda', type=Path)
    args = parser.parse_args()
    original = json.loads((HERE.parents[4] / 'test/h2o_svp_nevpt2.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for case, changes in enumerate([{}, dict(frozen=False, nfrozenvirt=3, norm_thresh=1.e-5)]):
            jobs = [(b, b, args.cpu) for b in ('reference', 'blocked', 'projected')]
            jobs.append(('cuda', 'projected', args.cpu))
            if args.cuda:
                jobs.append(('cuda', 'cuda', args.cuda))
            ref = None
            for j, (requested, actual, exe) in enumerate(jobs):
                stem = f'water-{case}-{j}'
                spec = json.loads(json.dumps(original))
                spec['bagel'][-1].update(**changes,
                    nevpt2_opt=dict(backend=requested, profile=True, tile=7, gpu_gram=actual == 'cuda',
                                    verify=actual in ('projected', 'cuda')))
                launch(exe.resolve(), folder, stem, spec)
                text, _ = read_log(folder, stem)
                row = parse_result(text, actual, 0, verify=True)
                if actual == 'cuda':
                    require('NEVPT2_CUDA_GRAM' in text and 'NEVPT2_GRAM_FALLBACK' not in text and
                            'checks' in row, 'GPU Gram verification missing')
                require(('NEVPT2_FALLBACK' in text) == (requested != actual), 'unexpected fallback')
                if ref is None:
                    ref = row
                    if not case:
                        require(abs(ref['total'] - (-76.0205249506)) < 1.e-9, 'water regression')
                errors = []
                stats = compare({('reference', 0): {0: ref}, ('test', 0): {0: row}}, ['test'], [0], 1, errors)
                require(not errors, str(errors))
                print(stem, requested, actual, f"{row['total']:.15f}", stats['sectors']['max_abs_Eh'])


if __name__ == '__main__':
    main()

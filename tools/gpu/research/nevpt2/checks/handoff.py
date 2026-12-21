"""Compare packed handoff and original SC-NEVPT2 on identical in-memory CASSCF roots."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import compare, launch, link_table, parse_result, preparation, read_log, require, save


def run(args, name, state, frozen):
    gpu = args.cuda
    job, cas = preparation(name, gpu)
    job['bagel'].pop()
    folder = args.work/name
    folder.mkdir(parents=True, exist_ok=True)
    link_table(folder, args.tables, cas['csf_table'])
    backend = 'cuda' if gpu else 'projected'
    # The second PT2 block keeps host AO integrals available to the original
    # solver. State, orbitals and CI vectors are identical for both calls.
    for mode in (backend, 'reference'):
        options = dict(backend=mode, profile=True)
        if mode == backend:
            options.update(reuse_df=True, verify=True, gpu_gram=gpu, ozaki='prefer' if gpu else 'off')
        job['bagel'].append(dict(title='nevpt2', istate=state, ci_basis='csf',
                                 csf_table=cas['csf_table'], frozen=frozen, nfrozenvirt=3,
                                 nevpt2_opt=options))
    launch(args.exe.resolve(), folder, 'same', job)
    log, _ = read_log(folder, 'same')
    store = 'device' if gpu else 'cpu'
    require('SCF iteration converged.' in log and 'Second-order optimization converged.' in log,
            'preparation failed')
    require(f'NEVPT2_HANDOFF store={store}' in log and ' host_ao=1 ' in log, 'missing packed store')
    require('NEVPT2_GRAM_FALLBACK' not in log, 'Gram fallback')
    chunks = log.split('=== DF-NEVPT2 calculation ===')
    # verify constructs a reference object that prints an extra banner.
    require(log.count('NEVPT2_RESULT ') == 2, 'missing PT2 outputs')
    ref = parse_result(chunks[-1], 'reference', state)
    row = parse_result(''.join(chunks[:-1]), backend, state, True)
    require(ref['ref'] == row['ref'], 'different CASSCF roots')
    errors = []
    stats = compare({('reference', 0): {state: ref}, ('candidate', 0): {state: row}},
                    ['candidate'], [state], 1, errors)
    require(not errors, str(errors))
    return dict(backend=backend, state=state, frozen=frozen, nfrozenvirt=3,
                reference=ref, candidate=row, accuracy=stats)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('exe', type=Path)
    ap.add_argument('--cuda', action='store_true')
    ap.add_argument('--tables', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    args = ap.parse_args()
    results = {name: run(args, name, state, frozen)
               for name, state, frozen in [('fulvene', 1, False), ('watertz', 0, True)]}
    save(args.work/'checks.json', results)
    print(json.dumps({k: v['accuracy'] for k, v in results.items()}, indent=2))

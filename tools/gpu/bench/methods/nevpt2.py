"""The continuous SC-NEVPT2 benchmark targets one explicit root."""
import math

from ..timings import records, require

SECTORS = ('(+0)', '(+1)', '(-1)', '(+2)', '(-2)', "(+1)'", "(-1)'", "(+0)'")


def attach(blocks, cas, cfg, backend, reuse_df):
    options = dict(cfg[backend], profile=True)
    if backend == 'gpu':
        options['reuse_df'] = reuse_df
        if blocks[0]['gpu'].get('precision') == 'fp64':
            options['ozaki'] = 'off'
    blocks.append(dict(title='nevpt2', istate=cfg['istate'], ci_basis=cas['ci_basis'],
                       csf_table=cas['csf_table'], nevpt2_opt=options))


def parse(text, result, cas, blocks):
    row, = records(text, 'NEVPT2_RESULT')
    require(row['state'] == blocks[-1]['istate'], 'wrong SC-NEVPT2 state')
    result['coverage']['sc-nevpt2'] = row['backend']
    require(row['backend'] in ('reference', 'blocked', 'projected', 'cuda'), 'Unknown SC-NEVPT2 backend')
    result['work']['nevpt2'] = {k: row[k] for k in ('state', 'nclosed', 'nact', 'nvirt', 'naux') if k in row}
    for key in ('seconds', 'rdm', 'fock', 'df', 'active', 'external', 'primed'):
        require(0 <= row[key] < math.inf, f'Invalid NEVPT2 timer {key}')
        if row['backend'] == 'reference':
            # The reference implementation only times all eight sectors together.
            if key == 'primed':
                continue
            if key == 'external':
                result['stages_s']['NEVPT2.all_sectors'] = [row[key]]
                continue
        result['stages_s']['NEVPT2.'+key] = [row[key]]
    result['energies']['sc-nevpt2'] = [row['total']]
    result['energies']['correlation'] = [row['corr']]
    sectors = list(map(float, str(row['sectors']).split(',')))
    require(len(sectors) == 8 and all(map(math.isfinite, sectors)), 'Invalid perturbation sectors')
    for sector, value in zip(SECTORS, sectors):
        result['energies']['sector_' + sector] = [value]

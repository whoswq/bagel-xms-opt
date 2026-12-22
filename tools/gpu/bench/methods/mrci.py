"""Reference acceleration and SMITH MRCI are reported separately."""
import re

from ..timings import records, ordered, require


def attach(blocks, cas, cfg, backend, reuse_df):
    blocks.append(dict(title='smith', **cfg))


def parse(text, result, cas, blocks):
    roots = cas['nstate']
    states = ordered(text, 'MRCI_STATE', roots)
    require(all(r['converged'] == 1 and 0 <= r['residual'] < r['threshold'] for r in states),
            'MRCI residuals')
    result['coverage']['mrci_solver'] = 'cpu'
    profile, = records(text, 'MRCI_PROFILE')
    require(profile['actions'] > 0 and profile['iterations'] > 0 and profile['action_s'] >= 0,
            'Invalid MRCI solver profile')
    result['work'].update(mrci_states=states, mrci_iterations=profile['iterations'],
                          mrci_actions=profile['actions'])
    result['stages_s']['MRCI.action'] = [profile['action_s']]
    result['energies']['mrci'] = [r['E'] for r in states]
    result['energies']['mrci+Q'] = [r['E'] for r in ordered(text, 'MRCI_Q', roots)]
    if blocks[-1].get('qrot'):
        rows = ordered(text, 'MRCI_QROT', roots)
        skipped = list(map(int, re.findall(r'Qrot skipped for state\s+(\d+)', text)))
        if skipped:
            result['coverage']['mrci_qrot_skipped'] = skipped
            result['work']['mrci_qrot_partial'] = [r for r in rows if r['state'] not in skipped]
            return
        for key in ('d2', 'd4'):
            result['energies']['mrci+Qrot.'+key] = [r[key] for r in rows]

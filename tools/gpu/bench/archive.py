"""Read-only compatibility for job inputs recorded before precision profiles."""
from copy import deepcopy
import re

from .timings import require


def archived_input(spec, plan):
    """Read pre-profile metadata without exposing the archived switches to prepare or run."""
    old = plan['precision']
    fixed = re.fullmatch(r'ozaki(14|18)(?:/(14|18)/(14|18)|-(?:cas)?iter14)?', old)
    require(old in ('fast', 'fp64') or (fixed and (not old.endswith('iter14') or fixed[1] == '18')),
            'Unknown archived precision')
    # Only compare the static model after verifying the old controls. Never
    # use a modified input for launching a job or interpreting its results.
    spec = deepcopy(spec)
    blocks = spec['bagel']
    gpu = blocks[0].get('gpu')
    if gpu is None:
        return spec
    require(gpu.pop('reference_metric') is (old != 'fp64'), 'Wrong archived metric option')
    if old == 'fp64':
        require(gpu['precision'] == 'fp64', 'Wrong archived FP64 request')
    else:
        setup = int(fixed[1]) if fixed else 20
        require(gpu.pop('ozaki2') is True and gpu.pop('ozaki2_metric_moduli') == setup and
                gpu.pop('ozaki2_exchange_moduli') == setup and 'precision' not in gpu,
                'Wrong archived metric or exchange moduli')
        gpu['precision'] = 'fast'
    if fixed:
        require(gpu.pop('ozaki2_fixed_moduli') == setup, 'Wrong archived setup moduli')
        if old.endswith('-iter14'):
            require(gpu.pop('iteration_moduli') == 14, 'Wrong archived iteration moduli')
    if plan['method'] == 'rhf':
        return spec
    final = blocks[-1]
    nested = final['title'] == 'forces'
    cas = final['method'][0] if nested else blocks[3]
    if fixed:
        orbital, response = int(fixed[2] or setup), int(fixed[3] or setup)
        options = cas['casscf_opt'].get('gpu', {})
        if old.endswith('-casiter14'):
            require(options.pop('iteration_moduli') == 14, 'Wrong archived CASSCF iteration moduli')
        if setup != orbital:
            require(options.pop('ozaki2_fixed_moduli') == orbital, 'Wrong archived CASSCF moduli')
        if nested and orbital != response:
            require(options.pop('response_moduli') == response, 'Wrong archived response moduli')
        if not options:
            cas['casscf_opt'].pop('gpu', None)
        if plan['method'] == 'xms-caspt2':
            smith = (cas if nested else final)['smith_opt']
            require(smith.pop('ozaki') == 'auto' and smith.pop('ozaki_moduli') == response,
                    'Wrong archived CASPT2 moduli')
        if plan['method'] == 'sc-nevpt2':
            require(final['nevpt2_opt'].pop('ozaki_moduli') == response, 'Wrong archived NEVPT2 moduli')
    if plan['method'] == 'sc-nevpt2':
        require(final['nevpt2_opt'].pop('ozaki') == ('off' if old == 'fp64' else 'auto'),
                'Wrong archived NEVPT2 precision')
    return spec

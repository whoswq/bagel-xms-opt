"""Try alternative strip widths and local warp groupings in a split probe."""


def transform(code: str, *, width: int = 6, grouped: bool = True) -> str:
    marker = '#include "live.cuh"'
    setup = '    sigma.setup_graph('
    if (code.count(marker) != 1 or code.count(setup) != 1 or
            code.count('template<class Operator=FastSigma>') != 1 or width not in (5, 6, 8)):
        raise ValueError('Expected FastSigma with a supported strip width')
    code = code.replace(marker, marker + '\n#include "trials/kernels/group.cuh"')
    code = code.replace('FastSigma', 'GroupSigma')
    settings = f'''    sigma.policy.width={width};
    sigma.policy.sort={str(grouped).lower()};
    std::printf("  GUGA_GROUP width=%d sorted=%d\\n",sigma.policy.width,int(sigma.policy.sort));
'''
    return code.replace(setup, settings + setup)

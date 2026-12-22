"""One-state working set for a three-state implicit GUGA calculation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from overlay import generate, replace_once


def streamed():
    # Force the production per-root operator even on a large GPU. Enable
    # recycling and compact maps only when requested by the trial recipe.
    code = generate('auto')
    code = replace_once(code, '    dav.recycle=per_root;', '    dav.recycle=false;')
    code = replace_once(code, 'bool compact_maps=per_root;', 'bool compact_maps=false;')
    begin = code.index('  // The implicit diagonal caches')
    end = code.index('  const size_t available=MemoryBudget', begin)
    code = code[:begin] + r'''  const size_t est=plan::streamed_bytes(n,rows,ndet,states,ex.nnz,compress.nnz,expand.nnz);
  std::printf("  WIDE_RESERVE need=%zu free=%zu live=%zu\n",est,free,device_traffic().live);
''' + code[end:]
    begin = code.index('  const size_t streamed=plan::streamed_bytes')
    end = code.index('#else', begin)
    return code[:begin] + '''  if (!est || est>available) return {};
  return std::make_unique<DeviceCI<WideSigma>>(n,rows,ndet,states,offsets,columns,values,ex,compress,expand,
                                              config.matrix_budget(available-est),config);
''' + code[end:]


if __name__ == '__main__':
    print(streamed())

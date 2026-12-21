"""Prepare an isolated GEMMul8 3.5.7 tree for the fast INT8 padding experiment.

Use only the double precision, fast INT8 recipe in the accompanying README.
The original source and installed library are never edited.
"""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--gram-block', type=int, choices=(256, 512, 1024),
                        help='also trim padded Gram rows and select the SYRK column block size')
    args = parser.parse_args()
    core = Path('src/oz2/core')
    edits = {}
    for name in ('oz2_core.hpp', 'worksize.hpp'):
        path = core / name
        data = (args.source / path).read_bytes()
        if data.count(b'common::padding(k)') != 2:
            parser.error(f'unsupported GEMMul8 revision in {path}')
        # Adjust the contraction stride in both GEMM and SYRK, keeping
        # the workspace query and kernel allocations identical.
        edits[path] = data.replace(b'common::padding(k)', b'((k + 63) / 64) * 64')
    if args.gram_block:
        # SYRK stores a full padded leading dimension. Shrink only the
        # output region of its constituent INT8 products, never the pitch.
        common = Path('src/oz2/common')
        path = common / 'matmult.hpp'
        data = (args.source / path).read_bytes()
        if any(data.count(b'inline void ' + fn) != 1 for fn in (b'block_ATxB_1(', b'block_ATxB_1_strided_batched(')):
            parser.error(f'unsupported GEMMul8 revision in {path}')
        # Only block_ATxB_1 and its strided-batched variant are used by real SYRK.
        for func in (b'block_ATxB_1(', b'block_ATxB_1_strided_batched('):
            start = data.index(b'inline void ' + func)
            end = data.index(b'\n}', start)
            if b'int(common::padding(size_t(n)))' not in data[start:end]:
                parser.error('Unexpected SYRK layout')
            body = data[start:end].replace(b'int(common::padding(size_t(n)))', b'((n + 15) / 16) * 16')
            data = data[:start] + body + data[end:]
        edits[path] = data
        path = common / 'handle.hpp'
        data = (args.source / path).read_bytes()
        if data.count(b'h.nB = block_size<FUNC>(h.arch, uplo_A, uplo_B);') != 1:
            parser.error(f'unsupported GEMMul8 revision in {path}')
        mark = b'h.nB = block_size<FUNC>(h.arch, uplo_A, uplo_B);'
        edits[path] = data.replace(mark, mark + b'\n    if constexpr (FUNC == Func::syrk) h.nB = %d;' % args.gram_block)
    if args.source.resolve() in args.destination.resolve().parents:
        parser.error('use a separate destination outside the original source')
    args.destination.mkdir()
    for name in ('LICENSE', 'Makefile'):
        shutil.copy2(args.source / name, args.destination / name)
    for name in ('src', 'include', 'make', 'hook'):
        shutil.copytree(args.source / name, args.destination / name)
    for path, data in edits.items():
        (args.destination / path).write_bytes(data)


if __name__ == '__main__':
    main()

"""Generate real singlet and doublet full-CAS tables in BAGEL determinant order.

BGCSF01 uses little-endian numbers. Six uint64 fields follow the eight-byte
magic: norb, nalpha, nbeta, ndet, ncsf and nnz of the excitations. Two CSR
matrices follow, U^T and the vertical stack of E_pq in BAGEL order p+norb*q
(p creates, q annihilates). Each stores row pointers (uint64), column indices
(uint32) and real coefficients (float64).
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate, combinations, product
from math import comb, sqrt
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse


HEADER = struct.Struct("<8s6Q")
MAGIC = b"BGCSF01\n"


@lru_cache(maxsize=None)
def spin_couplings(nsingle, nspin=0):
    """Couple to S = M_S = nspin/2, ordered as in the CSF replay checks."""
    assignments = [spins for spins in product((-1, 1), repeat=nsingle) if sum(spins) == nspin]
    paths = [spins for spins in assignments if min(accumulate(spins, initial=0)) >= 0]
    matrix = np.empty((len(assignments), len(paths)))
    for row, spins in enumerate(assignments):
        for col, path in enumerate(paths):
            j = m = 0  # twice the intermediate spin and its projection
            coeff = 1.0
            for spin, step in zip(spins, path):
                if step == 1:
                    coeff *= sqrt((j + spin * m + 2) / (2 * (j + 1)))
                else:
                    coeff *= -spin * sqrt((j - spin * m) / (2 * (j + 1)))
                if coeff == 0.0:
                    break
                j += step
                m += spin
            matrix[row, col] = coeff
    return matrix


def spin_transform(alpha_strings, beta_strings, norb, nspin):
    """Sparse determinant-to-CSF projection; no dense full-CAS transform."""
    blocks = defaultdict(list)
    for a, alpha in enumerate(alpha_strings):
        for b, beta in enumerate(beta_strings):
            singles = alpha ^ beta
            spins = tuple(1 if (alpha >> i) & 1 else -1 for i in range(norb) if (singles >> i) & 1)
            # Change from orbital-interleaved to alpha-then-beta creator order.
            inversions = sum((beta & ((1 << i) - 1)).bit_count() for i in range(norb) if (alpha >> i) & 1)
            blocks[singles, alpha & beta].append((spins, a * len(beta_strings) + b, (-1) ** inversions))
    rows, cols, values = [], [], []
    offset = 0
    for (singles, _), members in sorted(blocks.items()):
        _, det_rows, phases = zip(*sorted(members))
        coupling = spin_couplings(singles.bit_count(), nspin)
        det, csf = np.nonzero(coupling)
        rows.append(offset + csf)
        cols.append(np.asarray(det_rows)[det])
        values.append(np.asarray(phases)[det] * coupling[det, csf])
        offset += coupling.shape[1]
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(offset, len(alpha_strings) * len(beta_strings)))


def singlet_transform(strings, norb):
    """Projection used by the singlet GUGA replay checks."""
    return spin_transform(strings, strings, norb, 0)


def string_excitation(strings, rank, p, q):
    destination, source, signs = [], [], []
    for i, mask in enumerate(strings):
        if not (mask >> q) & 1:
            continue
        hole = mask ^ (1 << q)
        if (hole >> p) & 1:
            continue
        parity = ((mask & ((1 << q) - 1)).bit_count() + (hole & ((1 << p) - 1)).bit_count()) % 2
        destination.append(rank[hole | (1 << p)])
        source.append(i)
        signs.append(1.0 if parity == 0 else -1.0)
    return sparse.csr_matrix((signs, (destination, source)), shape=(len(strings), len(strings)))


def build_operators(norb, nalpha, nbeta):
    nspin = nalpha - nbeta
    if norb < 1 or not 0 <= nbeta <= nalpha <= norb or nspin not in (0, 1):
        raise ValueError("require norb >= 1, 0 <= nbeta <= nalpha <= norb and nalpha - nbeta in (0, 1)")
    if comb(norb, nalpha) * comb(norb, nbeta) > 2**32:
        raise ValueError("determinant column index exceeds BGCSF01 uint32 range")
    # BAGEL's FCI strings use colex rank, with beta varying fastest.
    def sector(count):
        strings = sorted(sum(1 << i for i in occupied) for occupied in combinations(range(norb), count))
        return strings, {mask: i for i, mask in enumerate(strings)}, sparse.eye(len(strings), format="csr")

    alpha, ra, ia = sector(nalpha)
    beta, rb, ib = sector(nbeta) if nspin else (alpha, ra, ia)
    projection = spin_transform(alpha, beta, norb, nspin)
    expansion = projection.T.tocsr()
    tables = {}
    for q in range(norb):
        for p in range(q, norb):
            a = string_excitation(alpha, ra, p, q)
            b = string_excitation(beta, rb, p, q) if nspin else a
            both = sparse.kron(a, ib, format="csr") + sparse.kron(ia, b, format="csr")
            operator = (projection @ both @ expansion).tocsr()
            # Algebraically zero Clebsch-Gordan sums acquire roundoff.
            operator.data[np.abs(operator.data) <= 64 * np.finfo(float).eps] = 0.0
            operator.eliminate_zeros()
            operator.sort_indices()
            tables[p, q] = operator
            if p != q:
                tables[q, p] = operator.T.tocsr()
    return projection, sparse.vstack([tables[p, q] for q in range(norb) for p in range(norb)], format="csr")


def write_tables(path, norb, nalpha, nbeta):
    projection, operators = build_operators(norb, nalpha, nbeta)
    ncsf, ndet = projection.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Place staging on the output filesystem so replacement is atomic. The
    # published file receives the same umask as a regular generator output.
    with TemporaryDirectory(dir=path.parent) as staging:
        temp_path = Path(staging) / "tables"
        with temp_path.open("wb") as stream:
            stream.write(HEADER.pack(MAGIC, norb, nalpha, nbeta, ndet, ncsf, operators.nnz))
            for matrix in (projection, operators):
                np.asarray(matrix.indptr, dtype="<u8").tofile(stream)
                np.asarray(matrix.indices, dtype="<u4").tofile(stream)
                np.asarray(matrix.data, dtype="<f8").tofile(stream)
        temp_path.replace(path)
    return ndet, ncsf, operators.nnz


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate real singlet or doublet full-CAS BGCSF01 excitation tables for BAGEL."
    )
    parser.add_argument("--norb", type=int, required=True, help="Number of active orbitals")
    parser.add_argument("--nelec", type=int, help="Total active electrons")
    parser.add_argument("--nspin", type=int, choices=(0, 1), help="2S (default 0 with --nelec, 1 for a doublet)")
    parser.add_argument("--nalpha", type=int, default=None, help="Number of alpha electrons")
    parser.add_argument("--nbeta", type=int, default=None, help="Number of beta electrons")
    parser.add_argument("--out", "-o", type=Path, required=True, help="Output .bgcsf file path")
    args = parser.parse_args(argv)
    if args.nelec is not None:
        if args.nalpha is not None or args.nbeta is not None:
            parser.error("Specify either --nelec or both --nalpha and --nbeta")
        nspin = args.nspin or 0
        if (args.nelec - nspin) % 2:
            parser.error("--nelec and --nspin must have the same parity")
        nbeta = (args.nelec - nspin) // 2
        nalpha = nbeta + nspin
    else:
        if args.nalpha is None or args.nbeta is None:
            parser.error("Specify either --nelec or both --nalpha and --nbeta")
        nalpha, nbeta = args.nalpha, args.nbeta
        if args.nspin is not None and args.nspin != nalpha - nbeta:
            parser.error("--nspin must equal nalpha - nbeta")
    try:
        write_tables(args.out, args.norb, nalpha, nbeta)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

"""Recalculate whitening comparisons from full_product column norms.

H is the binary128 sum before rounding and R is its binary64 rounding. Each
unordered AO pair has weight one, including screened zeros. The ox and
oxdz panels contain every pair. The other panels use 32 fixed anchors.
The ox96 summary selects these anchors within ox, without rerunning the
multiplication. The ox1 and ox4 samples were prepared independently using
one and four threads. The four sets share columns and should not be pooled.

In products.csv, *_abs is a Frobenius distance. *_rel divides by the norm
of the named reference, with H as the denominator for rounding and chi_F.
chi_F has || |M| |B| ||_F as numerator. On the two native rows, direct
compares Ozaki II (18 moduli) to that native reference, using the measured
distance. Other direct fields are blank. *_passed and *_failed count columns
at t = 1e-12. *_diagonal_failed counts failures among the n_diagonal
columns with mu = nu. *_abs_fallback counts passes requiring the absolute floor.
*_max_column is the largest Euclidean distance. *_matrix_passed evaluates
the same test on the whole block. *_wins counts nonzero columns with
strictly smaller error than both native results.
"""

import argparse
import csv
import gzip
from math import hypot, isfinite, ulp
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "ox": (142, "all"),
    "ox1": (142, "sample"),
    "ox4": (142, "sample"),
    "oxdz": (85, "all"),
    "nap": (644, "sample"),
    "napdz": (302, "sample"),
    "tpe": (778, "sample"),
}
NATIVE = ["cpu_fp64", "gpu_fp64"]
METHODS = NATIVE + [f"ozaki{k}" for k in range(12, 21, 2)] + ["gpu_compensated"]
FIELDS = (
    ["ref_norm", "high_norm", "rounding_error", "absolute_product_norm"]
    + [m + "_vs_ozaki18" for m in NATIVE]
    + [m + s for m in METHODS for s in ("_norm", "_error", "_high_error")]
)
TOL = 1e-12


def pairs(n, mode):
    if mode == "all":
        for nu in range(n):
            for mu in range(nu + 1):
                yield mu, nu
    elif mode in ("sample", "subset"):
        for anchor in range(1, 33):
            nu = (n - 1) * anchor // 32
            for mu in (nu, nu - 1, nu // 2):
                yield mu, nu
    else:
        raise ValueError(f"unknown mode {mode}")


def validate(row):
    # Allow for decimal export and conversion to Python binary64, relative
    # to the sides of each triangle, even for distances far below 1e-16.
    def triangle(x, y, z, label):
        a, b, c = sorted((x, y, z))
        if c > a + b + 8 * ulp(c):
            raise ValueError(f"{label} triangle violated for {x}, {y}, {z}")

    for key, x in row.items():
        if not isfinite(x) or x < 0:
            raise ValueError(f"invalid {key} = {x}")
    h, r, rounding = row["high_norm"], row["ref_norm"], row["rounding_error"]
    if not row["absolute_product_norm"] and any(row.values()):
        raise ValueError("nonzero measurement on a screened zero column")
    triangle(h, r, rounding, "H, R, zero")
    if rounding > 2.0**-53 * h + 8 * ulp(rounding):
        raise ValueError("rounding exceeds the binary64 unit roundoff bound")
    for m in METHODS:
        y, eh, er = row[m + "_norm"], row[m + "_high_error"], row[m + "_error"]
        triangle(h, y, eh, f"H, {m}, zero")
        triangle(r, y, er, f"R, {m}, zero")
        triangle(eh, er, rounding, f"H, R, {m}")
        # R is componentwise nearest to H among binary64 outputs.
        if rounding > eh + 8 * ulp(rounding):
            raise ValueError(f"{m} closer to H than its nearest binary64 rounding")
    for m in NATIVE:
        direct = row[m + "_vs_ozaki18"]
        for suffix in ("_norm", "_high_error", "_error"):
            triangle(row[m + suffix], row["ozaki18" + suffix], direct, m + suffix + " vs Ozaki18")


def load(path, n, mode):
    values = {key: [] for key in FIELDS}
    with gzip.open(path, "rt", encoding="ascii", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != ["mu", "nu"] + FIELDS:
            raise ValueError(f"{path}: unexpected full_product header")
        for mu, nu in pairs(n, mode):
            fields = next(reader, [])
            if len(fields) != len(FIELDS) + 2 or fields[:2] != [str(mu), str(nu)]:
                raise ValueError(f"{path}: expected complete row for ({mu}, {nu})")
            try:
                row = dict(zip(FIELDS, map(float, fields[2:])))
                validate(row)
            except ValueError as exc:
                raise ValueError(f"{path}: ({mu}, {nu}) {exc}") from exc
            for key, x in row.items():
                values[key].append(x)
        if next(reader, None) is not None:
            raise ValueError(f"{path}: extra rows")
    return values


def subset(n, values):
    # The load step already verified the complete panel in this order.
    index = {pair: j for j, pair in enumerate(pairs(n, "all"))}
    sample = list(pairs(n, "sample"))
    if len(set(sample)) != 96 or sum(mu == nu for mu, nu in sample) != 32:
        raise ValueError("expected 32 diagonal and 64 distinct off-diagonal pairs")
    if not set(sample).issubset(index) or any(len(v) != len(index) for v in values.values()):
        raise ValueError("incomplete coverage of the oxazole panel or its sample")
    return {key: [v[index[pair]] for pair in sample] for key, v in values.items()}


def comparison(prefix, errors, reference, output, diagonal):
    # The symmetric test passes on either absolute or relative tolerance.
    scales = [max(x, y) for x, y in zip(reference, output)]
    failures = [e > TOL * max(1, s) for e, s in zip(errors, scales)]
    failed = sum(failures)
    fallback = sum(TOL * s < e <= TOL for e, s in zip(errors, scales))
    distance, ref_norm = hypot(*errors), hypot(*reference)
    stats = dict(
        abs=distance,
        rel=distance / ref_norm,
        passed=len(errors) - failed,
        failed=failed,
        diagonal_failed=sum(failures[j] for j in diagonal),
        abs_fallback=fallback,
        max_column=max(errors),
        matrix_passed=int(distance <= TOL * max(1, ref_norm, hypot(*output))),
    )
    return {prefix + "_" + k: v for k, v in stats.items()}


def summarize(case, n, mode, values):
    h, r = values["high_norm"], values["ref_norm"]
    diagonal = [j for j, (mu, nu) in enumerate(pairs(n, mode)) if mu == nu]
    hn, rn, rounding = hypot(*h), hypot(*r), hypot(*values["rounding_error"])
    if not hn or not rn:
        raise ValueError(f"{case}: zero reference block")
    common = dict(
        mode=mode, n=n, ncols=len(h), nonzero=sum(x > 0 for x in h), n_diagonal=len(diagonal),
        H_norm=hn, R_norm=rn, rounding_abs=rounding, rounding_rel=rounding / hn,
        chi_F=hypot(*values["absolute_product_norm"]) / hn,
    )
    for m in METHODS:
        y = values[m + "_norm"]
        result = dict(case=case, method=m, **common, Y_norm=hypot(*y))
        for label, ref, suffix in (("H", h, "_high_error"), ("R", r, "_error")):
            errors = values[m + suffix]
            result.update(comparison(label, errors, ref, y, diagonal))
            cpu, gpu = (values[native + suffix] for native in NATIVE)
            result[label + "_wins"] = sum(
                x > 0 and e < min(a, b) for x, e, a, b in zip(ref, errors, cpu, gpu)
            )
        if m in NATIVE:
            result.update(comparison("direct", values[m + "_vs_ozaki18"], y, values["ozaki18_norm"], diagonal))
        if any(isinstance(v, float) and not isfinite(v) for v in result.values()):
            raise ValueError(f"{case}, {m}: nonfinite block statistic")
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs/products")
    parser.add_argument("--output", type=Path, default=ROOT / "results/products.csv")
    args = parser.parse_args()
    rows = []
    for case, (n, mode) in CASES.items():
        values = load(args.inputs / (case + ".csv.gz"), n, mode)
        rows.extend(summarize(case, n, mode, values))
        if case == "ox":
            rows.extend(summarize("ox96", n, "subset", subset(n, values)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(CASES)} panels and wrote {len(rows)} comparisons to {args.output.name}.")


if __name__ == "__main__":
    main()

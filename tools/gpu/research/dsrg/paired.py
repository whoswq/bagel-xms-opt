# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare SA-DSRG-MRPT2c and MS-MR XMS-CASPT2 after a single CSF optimization."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ...bench.cases import CASES, DEFAULT
from ...bench.prepare import job
from ...bench.timings import records, require
from ..caspt2.paired import check_log, inputs
from ..mrci.reference import check_reference, export_xms, orthogonal
from .driver import measure, reference


def decks(name):
    """Keep the standard physical inputs. Both consumers need complete AO DF."""
    spec = job(name, "xms-caspt2", ["energy"], "gpu", precision="fast", reuse_df=False)
    pair = inputs(spec["bagel"])
    mol, hf, guess, cas = pair["reference"][:-1]
    mol["gpu"].update(integrals=False, pipeline=False, resident_scf=False,
                      reuse_cas_df=False, overlap_cas_df=False)
    hf["report_scf"] = True
    cas.setdefault("casscf_opt", {})["profile"] = True
    smith = pair["msmr"][-1]
    smith["ncore"] = CASES[name]["frozen"]
    smith["smith_opt"].update(precision="fp64", device=0)
    return dict(bagel=[mol, hf, guess, cas]), dict(smith=smith)


def compare(dsrg, xms):
    """Compare energy ordering and maximum total squared model-space overlap.

    Rows correspond to DSRG and columns to XMS, both in ascending energy order.
    These overlaps omit the external first-order wavefunctions. An assignment
    inside a degenerate subspace is basis dependent.
    """
    from scipy.optimize import linear_sum_assignment

    d, x = np.asarray(dsrg["energies"]), np.asarray(xms["energy"])
    u, v = np.asarray(dsrg["vectors"]), np.asarray(xms["cas_to_final"])
    n = len(d)
    require(d.shape == x.shape == (n,) and n > 1 and u.shape == v.shape == (n, n)
            and np.isfinite([d, x]).all() and (np.diff([d, x]) >= 0).all(),
            "Expected finite energy-ordered spectra in the same CAS basis")
    orthogonal(u)
    orthogonal(v)
    overlap = (u.T @ v)**2
    rows, cols = linear_sum_assignment(-overlap)
    dg, xg = (np.stack((d, x)) - np.array([[d[0]], [x[0]]]))*27.211386245988
    return dict(dsrg_gap_eV=dg, xms_gap_eV=xg, ranked_delta_eV=dg-xg,
                model_overlap_squared=overlap, matched_xms=cols,
                matched_weights=overlap[rows, cols],
                matched_delta_eV=dg-(xg[cols]-xg[cols[0]]))


def run(name, driver, output, scratch, max_mib, repeat=1):
    import cupy as cp

    output.mkdir(parents=True, exist_ok=False)
    refjob, xjob = decks(name)
    smith = xjob["smith"]
    frozen = smith["ncore"]

    def save(key, value):
        with (output/(key+".json")).open("x") as stream:
            json.dump(value, stream, default=lambda a: a.tolist(), allow_nan=False, indent=2)

    def bridge(stage, mode, arg, spec):
        stage.mkdir()
        save(mode, spec)
        (stage/"input.json").write_text((output/(mode+".json")).read_text())
        log = output/(mode+".log")
        with log.open("x") as stream:
            start = perf_counter()
            subprocess.run([driver, mode, str(arg)], cwd=stage, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
            wall = perf_counter()-start
        return log.read_text(), wall

    # Both representations are written by one prepare invocation. The small
    # archive is consumed by SMITH, the AO buffer by DSRG. Neither is retained.
    with TemporaryDirectory(dir=scratch) as tmp:
        origin = Path(tmp).resolve()
        ref, restart = origin/"ref", origin/"xms"
        text, ref_wall = bridge(ref, "prepare", frozen, refjob)
        check_reference(text)
        tick = perf_counter()
        data = reference(ref/"data.bin", refjob["bagel"], frozen)
        adapter = perf_counter()-tick
        log, xwall = bridge(restart, "xms", ref/"reference", xjob)
        xms = export_xms(restart/"data.bin", smith, log)
        save("xms_result", xms)
        cp.cuda.runtime.deviceSynchronize()
        dsrg = measure(data, "cuda", 0.5, max_mib, None, repeat)
        dtime = dsrg["samples"][0]["seconds"]
        del data
    save("dsrg_result", dsrg)
    e, _ = check_log(log, "msmr", len(dsrg["cas"]), smith, csf_energies=dsrg["cas"])
    require(np.array_equal(e, xms["energy"]), "XMS energies differ from binary output")
    timer, = records(log, "TIMED_XMS")
    xtime = timer["seconds"]
    require(0 < xtime <= xwall and dtime > 0, "Invalid post-CAS timers")
    results = compare(dsrg, xms)
    results.update(case=name, reference_seconds=ref_wall, xms_process_seconds=xwall,
                   dsrg_adapter_seconds=adapter, dsrg_max_mib=max_mib,
                   dsrg_seconds=dtime, xms_seconds=xtime, xms_over_dsrg=xtime/dtime)
    save("comparison", results)
    print(name, "DSRG / s", dtime, "XMS / s", xtime, "XMS/DSRG", xtime/dtime)
    print("DSRG - XMS by energy rank / eV", results["ranked_delta_eV"])
    print("Matched XMS roots", results["matched_xms"], "weights", results["matched_weights"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DEFAULT)
    parser.add_argument("output", type=Path)
    parser.add_argument("--driver", type=Path, required=True, help="CSF bridge built with SMITH")
    parser.add_argument("--scratch", type=Path, help="Temporary AO export and archive, preferably RAM")
    parser.add_argument("--max-mib", type=int, default=2048, help="DSRG workspace budget")
    parser.add_argument("--repeat", type=int, default=1,
                        help="DSRG runs. Only the first is used for the comparison")
    args = parser.parse_args()
    if args.max_mib <= 0 or args.repeat <= 0:
        parser.error("--max-mib and --repeat must be positive")
    run(args.case, args.driver.resolve(strict=True), args.output, args.scratch, args.max_mib, args.repeat)


if __name__ == "__main__":
    main()

"""Break down one accepted XMS E + gradient + coupling job per backend."""
import argparse
import csv
from pathlib import Path
import re

import efn


def dispatch(run, text):
    """Report observed work only. An archive has no RHF or orbital solve."""
    transform = run["smith_transform"]
    fock, = transform["FOCK"] or [{}]
    k2, = transform["K2EXT"] or [{}]
    rdm = run["smith_resident"].get("RDM", [])
    calls = {r["name"]: r["calls"] for r in run["device"]}
    transfer, = run["transfer"] or [{}]
    cov = run["resident_coverage"]
    return dict(rhf_gpu=None if run["shared_reference"] else int("CUDA DF-RHF device=" in text),
                casscf_gpu=None if run["shared_reference"] else int("CUDA_CASSCF FP64" in text),
                fock_gpu=int(fock.get("backend") == "cuda"), df_source=fock.get("source"),
                k2ext_gpu=int(k2.get("backend") == "cuda"), device_factors=k2.get("device_factors"),
                rdm_gpu_panels=sum(r["panels"] for r in rdm if r["backend"] == "cuda") if rdm else None,
                rdm_cpu_panels=sum(r["panels"] for r in rdm if r["backend"] == "cpu") if rdm else None,
                t_gpu_states=len(cov["amplitude_states"]), lambda_gpu_rhs=len(cov["lambda_accepted"]),
                lambda_skipped=cov["lambda_skipped"],
                z_gpu_calls=sum(v for k, v in calls.items() if k == "z" or k.startswith("z_")),
                df3_gpu_batches=calls.get("df3", 0), metric_gpu_batches=calls.get("metric", 0),
                response_h2d_bytes=transfer.get("h2d_bytes"), response_d2h_bytes=transfer.get("d2h_bytes"))


def stages(run, text):
    """Split the logged, non-overlapping timers. Never divide a joint pass by two."""
    t = run["timers_s"]
    outer, = (v for v in efn.fields(text, "CASPT2_PHASE_PROFILE") if v["tag"] == "energy_outer")
    # sourceq is inside the energy timer. The norm and Heff terms follow it.
    pt = sum(t[k][0] for k in ("MO integral evaluation", "RDM + denominator evaluation",
                               "CASPT2 energy evaluation"))
    pt += sum(outer[k] for k in ("normq", "heff_offdiag_sourceq", "heff_dot_transpose"))
    ci = [float(x) for x in re.findall(r"^\s*- CI derivative evaluation[^\n]*?\s+([\d.]+)\s*$", text, re.M)]
    force, nac = ci
    for name in ("CASPT2 lambda equation", "Correlated density matrix evaluation", "dshift",
                 "Fused direct4 + CI derivative contraction", "T1 norm evaluation", "Postprocessing SMITH"):
        a, b = t[name]
        force += a
        nac += b
    shared = sum(t.get("lambda_batch", []))
    for name in ("Yrs evaluation", "Yrs non-Lagrangian terms", "Z-CASSCF solution",
                 "Effective densities", "Gradient integral contraction"):
        if len(t[name]) == 1:
            shared += t[name][0]
        else:
            a, b = t[name]
            force += a
            nac += b
    ref = t["Reference calculation"][0]
    return dict(rhf_s=t.get("METHOD: HF", [None])[0], casscf_s=None if run["shared_reference"] else ref,
                fixed_ci_s=ref if run["shared_reference"] else None,
                pt2_s=round(pt, 3), gradient_s=round(force, 3), coupling_s=round(nac, 3),
                shared_derivative_s=round(shared, 3),
                forces_unitemized_s=round(t["METHOD: FORCES"][0]-ref-pt-force-nac-shared, 3))


def timings(row, mode, folder, include_dispatch=False, include_stages=False):
    run = efn.parse(folder)
    wall = round(run["wall_s"], 6)
    archived = row["reference"] == "fixed" or (row["reference"] == "split" and mode == "cpu")
    if (run["errors"] or run["shared_reference"] != archived or run["thread_counts"] != [row["threads"]]
            or wall != float(row["cpu_s" if mode == "cpu" else "gpu_s"])):
        raise ValueError(f"{folder}: run does not match the accepted report")
    timers = run["timers_s"]
    text = (folder / "run.log").read_text()

    def one(key):
        value, = timers[key]
        return value

    # Use the first profile only. Sequential lambda solves print more profiles.
    energy, _ = text.split(" - CASPT2 energy evaluation ")
    profile, = re.findall(r"^CASPT2_ITER_PROFILE iters=(\d+) total=([\d.]+)s", energy, re.M)
    steps, seconds = int(profile[0]), float(profile[1])
    if steps != sum(x["iters"] for x in run["pt"]):
        raise ValueError(f"{folder}: inconsistent amplitude iteration count")
    z = timers["Z-CASSCF solution"]
    integral = timers["Gradient integral contraction"]
    if len(z) != len(integral) or len(z) not in (1, 2):
        raise ValueError(f"{folder}: inconsistent number of derivative batches")
    lam_force, lam_nac = timers["CASPT2 lambda equation"]
    batch = one("lambda_batch") if "lambda_batch" in timers else 0.
    z_force, z_nac = run["z_stops"]
    ref = one("Reference calculation")
    forces = one("METHOD: FORCES")
    reference = "fixed" if run["shared_reference"] else "full"
    return dict(case=row["case"], backend=mode, reference=reference, threads=row["threads"],
                wall_s=wall, forces_s=forces, reference_s=ref, post_reference_s=round(forces-ref, 2),
                mo_s=one("MO integral evaluation"), rdm_denom_s=one("RDM + denominator evaluation"),
                pt_energy_s=one("CASPT2 energy evaluation"), t_root_iterations=steps,
                t_root_sum_s=seconds, t_mean_ms=round(1000*seconds/steps, 3) if steps else None,
                lambda_batch_s=batch, lambda_force_s=lam_force, lambda_nac_s=lam_nac,
                lambda_total_s=round(batch+lam_force+lam_nac, 3),
                derivative_batches=len(z), z_force_iterations=z_force["iterations"],
                z_nac_iterations=z_nac["iterations"], z_total_s=round(sum(z), 2),
                integral_total_s=round(sum(integral), 2),
                z_force_s=z[0] if len(z) == 2 else None, z_nac_s=z[1] if len(z) == 2 else None,
                integral_force_s=integral[0] if len(z) == 2 else None,
                integral_nac_s=integral[1] if len(z) == 2 else None,
                **(dispatch(run, text) if include_dispatch else {}),
                **(stages(run, text) if include_stages else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="standard_report.py CSV in the experiment root")
    parser.add_argument("out", type=Path)
    parser.add_argument("--dispatch", action="store_true", help="include actual backend and transfer counters")
    parser.add_argument("--stages", action="store_true",
                        help="show all completed GPU samples, including failed comparisons labelled passed=0")
    args = parser.parse_args()
    with args.report.open(newline="") as stream:
        rows = []
        for r in csv.DictReader(stream):
            if r["passed"] != "1" and not (args.stages and r["gpu_s"]):
                continue
            for m in (("auto",) if args.stages else ("cpu", "auto")):
                path = args.report.parent / r["directory"] / f'{r["case"]}-xms-{m}.1'
                entry = timings(r, m, path, args.dispatch, args.stages)
                if args.stages:
                    entry.update(passed=r["passed"], reason=r["reason"])
                rows.append(entry)
    if not rows:
        parser.error("No accepted samples")
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

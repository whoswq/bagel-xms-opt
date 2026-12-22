"""Small research probes for response solvers. The standard suite uses tools.gpu.bench."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "nevpt2/invariant/xms"))
from benchmark import reference, smith


def job(case, method, mode, ztol, batch, restart=False, refine=False, df=False,
        pttol=1.e-10, min_flops=None, castol=1.e-11, citol=1.e-13):
    mol, hf, cas = reference(case)["bagel"][:3]
    chain = mode in ("chain", "host")
    gpu = dict(enabled=mode == "chain", response=mode not in ("cpu", "host"))
    if mode in ("audit", "exhaustive", "limited"):
        gpu["response_verify"] = True
    if mode in ("audit", "exhaustive", "limited", "chain"):
        gpu["response_min_flops"] = 0 if mode == "exhaustive" else 2.e4
    if mode == "limited":
        gpu["response_fraction"] = 1.e-12
    if min_flops is not None and gpu["response"]:
        gpu["response_min_flops"] = min_flops
    config = dict(enabled=True, df_store="packed_whitened" if chain else "native",
                  denominator="native", hessian="df_projected" if chain else "native",
                  adaptive_micro=False, z_operator="df_cached", z_batch=batch, gpu=gpu)
    cas.update(thresh=castol, thresh_fci=citol)
    if refine:
        config.update(z_refine=True, z_restart=64)
    cas.update(casscf_opt=config, zthresh=ztol)
    if method == "xms":
        pt = smith()["smith"]
        pt["thresh"] = pttol
        if df and gpu["response"]:
            pt["smith_opt"].update(gpu_df=True, gpu_verify=gpu.get("response_verify", False))
        cas.update(title="caspt2", smith_opt=pt["smith_opt"], smith=pt)
    grads = [dict(title="force", target=i, ciderivative=True, maxziter=400) for i in (0, 1)]
    grads += [dict(title="nacme", target=i, target2=1-i, nacmtype="full",
                   ciderivative=True, maxziter=400) for i in (0, 1)]
    call = dict(title="forces", grads=grads, export=True, response_diagnostics=True, method=[cas])
    if restart:
        cas.pop("active", None)  # already selected in this reference
        if not chain and method == "xms":
            cas["algorithm"] = "noopt"
        return {"bagel": [dict(title="load_ref", file="../../refs/"+case), call]}
    return {"bagel": [mol, hf, call]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ztol", type=float, default=1.e-13)
    parser.add_argument("--pttol", type=float, default=1.e-10)
    parser.add_argument("--castol", type=float, default=1.e-11)
    parser.add_argument("--citol", type=float, default=1.e-13)
    parser.add_argument("--min-flops", type=float)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--references", action="store_true",
                        help="write the four CPU reference inputs instead of derivative jobs")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--df", action="store_true", help="include the optional SMITH Fock and MO transform")
    parser.add_argument("--batch", choices=("off", "auto", "on"), default="auto")
    parser.add_argument("--cases", nargs="+", default=["lih", "water", "h2co", "h2co8"])
    parser.add_argument("--modes", nargs="+", choices=("cpu","audit","chain","host","auto","limited","exhaustive"),
                        default=["cpu", "audit", "chain", "host", "auto", "limited", "exhaustive"])
    args = parser.parse_args()
    args.out.mkdir()
    for case in args.cases:
        if args.references:
            data = reference(case)
            data["bagel"][-1]["file"] = case
            (args.out / (case+".json")).write_text(json.dumps(data, indent=2)+"\n")
            continue
        for method in ("cas", "xms"):
            for mode in args.modes:
                path = args.out / f"{case}-{method}-{mode}.json"
                data = job(case, method, mode, args.ztol, args.batch, args.restart, args.refine,
                           args.df, args.pttol, args.min_flops, args.castol, args.citol)
                path.write_text(json.dumps(data, indent=2) + "\n")

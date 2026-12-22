"""Check finite terminal outputs, true residuals and derivative vectors independent of return code."""
import argparse
import json
import re
from pathlib import Path
import sys
import numpy as np

# Final per-atom derivatives have their own tolerance. Solver thresholds
# and the device-vs-host fixed-operator checks are independent of it.
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from tools.gpu.bench.accuracy import ENERGY, VECTOR as VECTOR_TOL, LEVELS, measure
EXPECTED = ("force 0 0", "force 1 1", "nacme 0 1", "nacme 1 0")


def fields(s, tag):
    rows = []
    for line in re.findall(r"^\s*" + tag + r" (.+)$", s, re.M):
        def convert(v):
            try:
                return int(v) if v.isdigit() else float(v)
            except ValueError:
                return v
        rows.append({k: convert(v) for k, v in re.findall(r"(\w+)=(\S+)", line)})
    return rows


def parse(path, cpu_build=False):
    rc, start, stop = map(int, (path / "sample").read_text().split())
    s = (path / "run.log").read_text(errors="replace")
    blocks = json.loads((path / "input.json").read_text())["bagel"]
    opts = blocks[-1]["method"][0]
    mode = path.name.split("-")[-1].split(".")[0]
    gpu = opts["casscf_opt"]["gpu"]
    errors = [line.strip() for line in s.splitlines() if "ERROR:" in line]
    def check(test, label):
        if not test:
            errors.append(label)
    check(rc == 0, "nonzero process status")
    check("The gradients will be computed analytically." in s, "not analytic")
    check(s.count("NACME convention: <target|d/dR target2> (nacmtype full)") == 2, "NAC convention")
    check("Convergence not reached" not in s, "iteration failure")
    if opts.get("algorithm") != "noopt":
        check("Second-order optimization converged." in s, "SA-CASSCF")
    hf = fields(s, "RHF_RESULT")
    if blocks[0]["title"] == "molecule":
        check(len(hf)==1 and hf[0]["residual"] < blocks[1]["thresh"], "RHF")
    pt = fields(s, "CASPT2_STATE")
    if opts["title"] == "caspt2":
        check("XMS-CASPT2 rotation matrix" in s and "SS-SR internal contraction" in s, "XMS")
        check(sorted(r["state"] for r in pt)==[0,1] and all(
            r["converged"] == 1 and r["residual"] <= opts["smith"]["thresh"] for r in pt), "PT amplitudes")
        check("lambda_batch solved K=3" in s and s.count("lambda_batch cache hit for target=") == 4,
              "XMS adjoint solve")
    # Independently validate the requested SMITH integral path. Its buffers
    # and verification counters are outside the CAS response allocation.
    transform = {op: fields(s, "CASPT2_GPU_"+op) for op in ("WHITE","FOCK","K2EXT")}
    sm = opts.get("smith_opt", {})
    if sm.get("gpu_df"):
        for name in ("FOCK", "K2EXT"):
            xs = transform[name]
            check(len(xs) == 1 and xs[0].get("backend") == "cuda", "SMITH "+name)
        if sm.get("gpu_verify"):
            for name,xs in transform.items():
                check(xs and all(x.get("checked",0) > 0 and x["failed"] == 0 for x in xs),
                      "SMITH check "+name)
    end = fields(s, "Z_STOP")
    z = fields(s, "Z_TRUE_RESIDUAL")
    refined = fields(s, "Z_REFINE")
    def converged(row):
        return (0 < row["threshold"] <= opts["zthresh"] and
                min(row["orbital_rms"], row["scaled_ci_rms"]) >= 0 and
                row["orbital_rms"] + row["scaled_ci_rms"] <= row["threshold"])
    check(len(end) == 4 and all(converged(r) for r in end), "Z iteration")
    coverage = len(z) == 4
    if opts["casscf_opt"].get("z_refine"):
        # Refinement can also check a previously recycled vector. Require
        # a fresh check in every completed solve and validate the extras.
        solves = re.split(r"^Z_REFINE ", s, flags=re.M)[1:]
        coverage = len(solves) == 4 and all(fields(t.split("Z_STOP ",1)[0], "Z_TRUE_RESIDUAL")
                                            for t in solves)
        check(len(refined)==4 and all(r["converged"] == 1 for r in refined), "Z refinement")
    check(coverage and all(converged(r) for r in z), "Z true residual")
    stages = fields(s, "CAS_RESPONSE_STAGE")
    response = fields(s, "CAS_RESPONSE")
    if gpu["enabled"] and not cpu_build:
        check("CUDA_CASSCF FP64" in s, "device CASSCF not used")
    if gpu["response"] and cpu_build:
        check(not stages and len(response)==1 and response[0].get("backend") == "cpu"
              and response[0].get("reason") == "cpu_build", "CPU build fallback")
    elif gpu["response"]:
        check(len(response)==1 and response[0].get("reason") == "ok" and not response[0].get("errors"),
              "device session")
        if mode == "limited":
            check(not stages and response and response[0].get("budget_skips",0)>0, "budget fallback")
        else:
            check(stages and any(r["calls"] for r in stages), "device not used")
            if gpu.get("response_verify"):
                check(all(r["checked"]==r["calls"] and r["failed"]==0 for r in stages), "operator")
    else:
        check(not response and not stages, "host dispatch")
    vals = re.findall(r"^CAS_DERIVATIVE (force \d+ \d+|nacme \d+ \d+) (.+)$",s,re.M)
    e = [list(map(float,t.split())) for t in re.findall("^CAS_SPECTRUM (.+)$",s,re.M)]
    cas = [list(map(float,t.split())) for t in re.findall("^CAS_REFERENCE (.+)$",s,re.M)]
    if cas:
        check(len(cas) == 1 and len(cas[0]) == 2 and np.isfinite(cas[0]).all(), "CAS reference")
    timers = {}
    for key, val in re.findall(r"^\s*[-*o]\s+([A-Za-z][^=\n]+?)\s{2,}(\d+\.\d+)\s*$",s,re.M):
        timers.setdefault(key, []).append(float(val))
    batch = re.findall(r"lambda_batch solved K=3 targets .*? in ([\d.]+) s",s)
    if batch:
        timers["lambda_batch"] = list(map(float,batch))
    v = [list(map(float,t.split())) for _,t in vals]
    check(len(e)==4 and all(len(row)==2 and row==e[0] and np.isfinite(row).all() for row in e), "spectrum")
    n = len(blocks[0]["geometry"]) if "geometry" in blocks[0] else (len(v[0])//3 if v else 0)
    check(n>0 and tuple(t for t,_ in vals)==EXPECTED and
          all(len(row)==3*n and np.isfinite(row).all() for row in v), "vectors")
    d = np.array(v).reshape(4,n,3) if "vectors" not in errors else None
    caslog = s.split("=== CASSCF iteration")[-1]
    trace = caslog.split("Second-order optimization converged")[0]
    rows = re.findall(r"^\s*(\d+)\s+([01])\s+(-\d+\.\d+)\s+([\d.eE+-]+)\s+[\d.]+\s*$",trace,re.M)
    macro = {}
    orbital = None
    if opts.get("algorithm") != "noopt":
        for i,j,value,residual in rows:
            macro.setdefault(i,{})[j]=float(value)
        orbital = max((float(t[3]) for t in rows[-2:]), default=None)
        check(len(rows)>=2 and [v[1] for v in rows[-2:]] == ["0","1"] and
              orbital <= opts["thresh"], "orbital residual")
    ci = re.findall(r"^\s*\d+\s+([01])\s+\*\s+[-\d.]+\s+([\d.eE+-]+)\s+[\d.]+\s*$",
                    caslog.split("=== FCI iteration ===")[-1],re.M)[-2:]
    check([state for state,_ in ci] == ["0","1"] and
          all(float(value) <= opts["thresh_fci"] for _,value in ci), "CAS CI residual")
    # Keep a comparable description with only the dispatch options removed.
    dispatch = dict(gpu=opts["casscf_opt"].pop("gpu"), gpu_df=sm.get("gpu_df",False),
                    gpu_verify=sm.get("gpu_verify",False))
    for node in (opts,opts.get("smith",{})):
        for k in ("gpu_df","gpu_verify"):
            node.get("smith_opt",{}).pop(k,None)
    profile = re.findall(r"^Z_KH_PROFILE (\w+) ([\d.]+)$",s,re.M)
    return dict(vector_tolerance=VECTOR_TOL,
                wall_s=(stop-start)*1.e-9,errors=errors,rhf=hf,pt=pt,
                physical_input=blocks, dispatch=dispatch,
                orbital_printed=orbital, ci_printed=[float(v) for _,v in ci],
                smith_transform=transform, timers_s=timers,
                z_profile={k:sum(float(v) for name,v in profile if k==name) for k in sorted(set(name for name,v in profile))}, ci_cache=fields(s,"CAS_RESPONSE_CI_CACHE"),
                reference=cas[0] if cas and "CAS reference" not in errors else None,
                z_stops=end,true_residuals=z,refinement=refined,device=stages,transfer=response,
                macro_printed=[list(v.values()) for v in macro.values() if len(v)==2],
                energies=e[0] if "spectrum" not in errors else None,
                vectors=v if d is not None else None,
                sum_gradient_norm=np.linalg.norm(d[:2].sum(axis=1),axis=1).tolist() if d is not None else None,
                nac_antisymmetry=float(np.linalg.norm(d[2]+d[3])) if d is not None else None)


def compare(ref, trial):
    failures = list(ref["errors"]) + list(trial["errors"])
    if ref["physical_input"] != trial["physical_input"]:
        failures.append("different physical inputs")
    if not all(r["energies"] and r["vectors"] for r in (ref,trial)):
        return dict(failed=failures+["incomplete"])
    da, db = (np.asarray(r["vectors"]).reshape(4,-1,3) for r in (ref,trial))
    # Both coupling directions must have the same phase. Do not fit sites independently.
    phase = -1 if np.vdot(da[2:],db[2:]) < 0 else 1
    db[2:] *= phase
    err = np.linalg.norm(da-db,axis=-1)
    tol = VECTOR_TOL
    rel = np.maximum(np.linalg.norm(da,axis=-1),np.linalg.norm(db,axis=-1))*tol
    fail = err > np.maximum(rel,tol)
    fallback = (err > rel) & ~fail
    a,b = (np.array(r["energies"]) for r in (ref,trial))
    energies = list(abs(b-a)) + [abs((b[1]-b[0])-(a[1]-a[0]))]
    if ref["rhf"] and trial["rhf"]:
        energies.append(abs(ref["rhf"][0]["energy"]-trial["rhf"][0]["energy"]))
    levels = {"energies": measure(max(energies), ENERGY)["accuracy"]}
    reference = []
    if ref.get("reference") and trial.get("reference"):
        a,b = (np.array(r["reference"]) for r in (ref,trial))
        reference = list(abs(b-a)) + [abs((b[1]-b[0])-(a[1]-a[0]))]
        levels["CAS energies"] = measure(max(reference), ENERGY)["accuracy"]
    elif ref.get("reference") or trial.get("reference"):
        failures.append("incomplete CAS reference")
    for i,name in enumerate(EXPECTED):
        levels[name] = max((measure(delta, max(tol, bound))["accuracy"]
                            for delta, bound in zip(err[i], rel[i])), key=LEVELS.index)
    failures.extend(name for name, level in levels.items() if level == "investigate")
    return dict(failed=failures,atom_error=err.tolist(),max_by_vector=err.max(axis=1).tolist(),
                vector_counts=[int(fail.size),int(fail.sum()),int(fallback.sum())],
                spectrum_error=energies,reference_error=reference,phase=phase,
                accuracy=max(levels.values(), key=LEVELS.index), by_quantity=levels)


def collect(folder, cpu_build=False):
    samples = {file.parent.name:parse(file.parent, cpu_build) for file in sorted(folder.glob("*/sample"))}
    if not samples:
        raise ValueError("No process samples in "+str(folder))
    pairs = {}
    for key,x in samples.items():
        case,method,trial=key.split("-")
        mode,r=trial.split(".")
        if mode in ("cpu","host"):
            continue
        host = "host" if mode=="chain" else "cpu"
        name=f"{case}-{method}-{host}.{r}"
        pairs[key]=compare(samples[name],x) if name in samples else dict(failed=["missing CPU"])
    repeat = {}
    for prefix in sorted({k.rsplit(".",1)[0] for k in samples}):
        runs = [v for k,v in samples.items() if k.startswith(prefix+".")]
        if len(runs) > 1:
            diffs = [compare(runs[0],v) for v in runs[1:]]
            repeat[prefix] = dict(n=len(runs), median_wall_s=float(np.median([v["wall_s"] for v in runs])),
                                  compared_to_first=diffs)
    env = (folder/"environment").read_text().splitlines()
    count = int(re.search(r"repeat=(\d+)",env[0])[1])
    for prefix in {key.rsplit(".",1)[0] for key in samples}:
        for r in range(1,count+1):
            key = f"{prefix}.{r}"
            if key not in samples:
                pairs[key] = dict(failed=["missing sample"])
            elif prefix.endswith(("-cpu","-host")):
                case,method,_ = prefix.split("-")
                if not any(k.startswith(f"{case}-{method}-") and k.endswith(f".{r}") for k in pairs):
                    pairs[key] = dict(failed=["missing device comparison"])
    return dict(environment=env, cpu_build=cpu_build, xms_vector_tolerance=VECTOR_TOL,
                samples=samples, comparisons=pairs, repeat=repeat)


if __name__ == "__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder",type=Path)
    arg.add_argument("out",type=Path)
    arg.add_argument("--cpu-build",action="store_true",help="require explicit no-CUDA fallback")
    args=arg.parse_args()
    result=collect(args.folder,args.cpu_build)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for name,r in result["comparisons"].items():
        print(name, r.get("vector_counts"), [f"{v:.2e}" for v in r.get("max_by_vector",[])],r["failed"])
    sys.exit(int(not result["comparisons"] or any(x["failed"] for x in result["comparisons"].values())
                 or any(x["failed"] for group in result["repeat"].values() for x in group["compared_to_first"])
                 or any(x["errors"] for x in result["samples"].values())))

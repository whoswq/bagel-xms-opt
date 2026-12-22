"""Replay the 35 primary XMS energies through the complete molecular driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess

from prepare import reference_check, require

HERE = Path(__file__).resolve().parent


def replay(binary, work, pt, row):
    folder=work/row["key"]
    folder.mkdir()
    job=row["job"]["bagel"][:3]+[pt]
    (folder/"input.json").write_text(json.dumps(dict(bagel=job),indent=2)+"\n")
    with (folder/"run.log").open("w") as log:
        code=subprocess.run([binary,"input.json"],cwd=folder,stdout=log,stderr=subprocess.STDOUT).returncode
    text=(folder/"run.log").read_text()
    require(code == 0 and "ERROR:" not in text and "Convergence not reached" not in text, row["key"])
    require("XMS-CASPT2 rotation matrix" in text and "SS-SR internal contraction" in text
            and "AUTO_CODEGEN_V2 active: CASPT2_sourceq" in text and "freezing " not in text,
            "unexpected method")
    ref=reference_check(text.split("CASPT2 iteration")[0],job[2])
    roots=re.findall(r"^CASPT2_ENERGY_FULLPREC state=(\d+) E=(\S+)",text,re.M)
    state=re.findall(r"CASPT2_STATE state=(\d+) iters=(\d+) residual=(\S+) converged=1 gpu_steps=0",text)
    require([r[0] for r in roots]==["0","1"]==[r[0] for r in state],"missing roots")
    require(all(0<=float(r[2])<=pt["thresh"] for r in state),"unconverged root")
    e=[float(r[1]) for r in roots]
    base=row["xms"]["energies_Eh"]
    err=[abs(a-b) for a,b in zip(e,base)]
    err.append(abs((e[1]-e[0])-(base[1]-base[0])))
    rhf_err=abs(ref["rhf_Eh"]-row["reference"]["rhf_Eh"])
    require(all(math.isfinite(v) for v in err+[rhf_err]),"nonfinite")
    return dict(key=row["key"],reference=ref,energies_Eh=e,
                iterations=[int(r[1]) for r in state],residuals=[float(r[2]) for r in state],
                rhf_error_Eh=rhf_err,state_and_gap_errors_Eh=err,passed=max(err+[rhf_err])<=1.e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      BAGEL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", I_MPI_PIN="0", I_MPI_FABRICS="shm")
    args.work.mkdir()
    data=json.loads((HERE/"raw.json").read_text())
    with ThreadPoolExecutor(args.workers) as pool:
        reports=list(pool.map(lambda r: replay(args.binary.resolve(),args.work,
                                               data["smith_inputs"]["xms"]["smith"],r),data["points"]))
    (args.work/"recheck.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")
    print(len(reports),max(max(row["state_and_gap_errors_Eh"]) for row in reports))
    require(len(reports)==35 and all(row["passed"] for row in reports),"molecular replay failed")

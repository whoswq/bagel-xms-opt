"""Compare the original and current printed outputs of six pure host jobs directly."""
import argparse
import json
from pathlib import Path

FILES = ("ENERGY.out","FORCE_0.out","FORCE_1.out","NACME_0_1.out","NACME_1_0.out")


def compare(before, after):
    checked = {}
    for mol in ("lih","water","h2co"):
        for method in ("cas","xms"):
            key = f"{mol}-{method}-cpu.1"
            l, r = before/key, after/key
            for d in (l,r):
                s = (d/"run.log").read_text()
                if "ERROR:" in s or "CAS_RESPONSE " in s or "METHOD: FORCES" not in s:
                    raise RuntimeError("Unexpected CPU output in "+key)
            if json.loads((l/"input.json").read_text()) != json.loads((r/"input.json").read_text()):
                raise ValueError("Different inputs in "+key)
            checked[key] = {out: bool((l/out).stat().st_size) and (l/out).read_bytes()==(r/out).read_bytes()
                            for out in FILES}
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before",type=Path)
    p.add_argument("after",type=Path)
    args = p.parse_args()
    data=compare(args.before,args.after)
    print(json.dumps(data,indent=2))
    raise SystemExit(int(not all(all(row.values()) for row in data.values())))

"""Recover the actual derivative inputs from any of the archived response reports."""
import argparse
import json
from copy import deepcopy
from pathlib import Path


def inputs(report, tables=Path(".")):
    all_inputs = {}
    for key,row in report["samples"].items():
        name = key.rsplit(".",1)[0]
        blocks = deepcopy(row["physical_input"])
        method = blocks[-1]["method"][0]
        flags = row["dispatch"]
        method["casscf_opt"]["gpu"] = flags["gpu"]
        if flags.get("rhf_gpu"):
            blocks[0]["gpu"] = flags["rhf_gpu"]
        if flags.get("compensated_df"):
            blocks[1]["compensated_df"] = True
        if "csf_table" in method:
            method["csf_table"] = str(tables / method["csf_table"])
        if "gpu_residual" in flags:
            for key in ("gpu_df", "gpu_verify", "gpu_residual", "gpu_subspace", "gpu_rdm", "reuse_df"):
                if flags.get(key):
                    method["smith_opt"][key] = flags[key]
        elif flags["gpu_df"]:
            for node in (method,method["smith"]):
                node["smith_opt"].update(gpu_df=True,gpu_verify=flags["gpu_verify"])
        payload = {"bagel":blocks}
        if all_inputs.setdefault(name,payload) != payload:
            raise ValueError("Nonidentical repetitions of "+name)
    return all_inputs


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tables", type=Path, default=Path("."))
    args = p.parse_args()
    report = json.loads(args.report.read_text())
    args.output.mkdir()
    for name, payload in inputs(report, args.tables).items():
        (args.output/(name+".json")).write_text(json.dumps(payload,indent=2)+"\n")
    print(*report["environment"],sep="\n")

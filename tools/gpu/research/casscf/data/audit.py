#!/usr/bin/env python3
"""Rebuild the TPE CASSCF result tables without BAGEL, CUDA or NumPy.

Run with no arguments to verify the published tables. --raw-root also
checks the archived solver inputs, logs and orbital/CI file hashes.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
CAS = HERE.parent
TOL = 1e-10
# Each folder is relative to the experiment root, not to this source tree.
PATHS = {
    "SA2-8": "fast-spectral-1220/resume20",
    "SA3-8": "sa3-1220/gpu/full", "SA3-10": "sa3-1220/gpu/expanded",
    "SA2-10": "sa3-1220/gpu/sa2expanded", "alt-10": "sa3-1220/gpu/alt",
    "continued": "sa3-1220/seeds/continued", "cpu-high-3": "sa3-1220/cpu/D",
    **{f"from-{x}": f"sa3-1220/seeds/{x}" for x in "CD"},
    **{f"{k}-{x}": f"sa3-1220/seeds/{k}-{x}" for x in "CD" for k in ("rhf", "two")},
}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def quantities(energies):
    values = {f"E{i}": e for i, e in enumerate(energies)}
    for i, low in enumerate(energies):
        for j in range(i + 1, len(energies)):
            values[f"gap{j}{i}"] = energies[j] - low
    return values


def table(fields, rows):
    buf = io.StringIO()
    out = csv.DictWriter(buf, fieldnames=fields.split(), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buf.getvalue().encode("utf-8")


class Study:
    def __init__(self):
        self.inputs = set()
        self.raw = {}
        self.rows = {}
        self.values = {}
        self.comparisons = []
        self.curvatures = []
        self.abcd = self.read("abcd/results.json")
        spectral = self.read("spectral/results.json")
        self.fast = spectral["runs"]
        check(self.abcd["energy_atol"] == spectral["energy_atol_Eh"] == TOL, "energy tolerance")
        self.average = self.read("sa3/results.json")

    def read(self, path):
        self.inputs.add(path)
        return json.loads((CAS / path).read_text(encoding="utf-8"))

    def add(self, name, folder, hashes, run, backend, start, df, phases,
            active, states, energies, rms, rhf, includes_hf=False):
        check(name not in self.rows, f"duplicate run {name}")
        check(all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), f"hashes {name}")
        self.raw[name] = hashes
        ok = bool(energies)
        if ok:
            check(len(energies) == states and all(map(math.isfinite, energies)), f"roots {name}")
            check(0 <= rms < 1e-8 and 0 < phases["total"] <= run["wall_s"], f"convergence/time {name}")
            self.values[name] = quantities(energies)
        else:
            check(run["reason"] == "maxiter" and run["last_gradient"][0] + 1 == run["macro"],
                  f"unexpected stop {name}")
        check(backend in ("GPU", "CPU"), f"backend {name}")
        adaptive = backend == "GPU" and name not in self.abcd["runs"]
        self.rows[name] = dict(
            run=name, status="converged" if ok else "maxiter", system="TPE (ta)",
            basis="aug-cc-pVDZ", df_basis="aug-cc-pVDZ-JKFIT", backend=backend,
            CPU="Intel Xeon Silver 4310", GPU="NVIDIA GeForce RTX 3090 (GPU0)" if backend == "GPU" else "",
            physical_cores=8 if backend == "CPU" else 4, start=start, cas_df=df,
            optimizer_precision="adaptive Ozaki II / FP64" if adaptive else "FP64",
            cumulative_recovery=int(adaptive and name not in ("D18", "D20")),
            includes_RHF=int(includes_hf), nstate=states, active_electrons=active,
            active_orbitals=active, csf={8: 1764, 10: 19404}[active],
            macro=run["macro"], micro=run["micro"], wall_s=run["wall_s"],
            RHF_s=run.get("method_s", {}).get("HF"), CASSCF_s=run.get("method_s", {}).get("CASSCF"),
            optimizer_s=phases.get("total"),
            micro_s=phases.get("micro"), denom_s=phases.get("denom"),
            orbital_rms=rms, RHF_Eh=rhf, raw_folder=folder,
            input_sha256=hashes["input.json"], initial_sha256=hashes["initial.bin"], log_sha256=hashes["run.log"],
            **{k + "_Eh": v for k, v in self.values.get(name, {}).items()})

    def collect(self):
        check(self.abcd["complete"] and not self.abcd["integrity_issues"], "incomplete ABCD")
        ab = self.abcd["runs"]
        for key in ("j_digest", "b_digest", "csf_sha256"):
            check(len({row[key] for row in ab.values()}) == 1, f"ABCD changed {key}")
        for name, row in ab.items():
            side, group = name.split("-")
            check(row["status"] == "done" and row["converged_at"] + 1 == row["macro"], name)
            check(len(row["cpus"]) == (8 if side == "cpu" else 4), f"cores {name}")
            check(row["reordered_digest"] == ab[side + ("-A" if group in "AC" else "-B")]["reordered_digest"],
                  f"RHF control {name}")
            phases = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)s\b", row["profile"])}
            hashes = {"initial.bin": row["reordered_digest"], "input.json": row["input_sha256"],
                      "run.log": row["log_sha256"],
                      **{"snapshots/" + k: v for k, v in row["snapshots_sha256"].items()}}
            self.add(name, f"abcd-1220/{side}/{group}", hashes, row, side.upper(),
                     f"{side}-RHF-{row['rhf_mode']}", row["method"], phases, 8, 2,
                     [row["final"]["E0"], row["final"]["E1"]], row["orbital_rms"], row["rhf_energy"])
        for name in ("D18", "D20", "D20R"):
            r = self.fast[name]
            check(r["fixed_initial"] and r["initial_sha256"] == ab["gpu-D"]["reordered_digest"],
                  f"changed D seed {name}")
            hashes = {"initial.bin": r["initial_sha256"], "run.log": r["log_sha256"],
                      "input.json": r["input_sha256"], "snapshots/final.mo": r["final_mo_sha256"],
                      "snapshots/final.ci": r["final_ci_sha256"]}
            self.add(name, f"fast-casscf-1220/{name}", hashes, r, "GPU", "gpu-RHF-high",
                     r["spectral"].split("method=")[1], r["profile_s"], 8, 2,
                     [r["final"]["E0"], r["final"]["E1"]], r["orbital_rms"], r["rhf_Eh"])
        runs = self.average["runs"]
        # The spectral handoff measurement reappears in the SA experiment.
        check(self.fast["resume20"]["log_sha256"] == runs["SA2-8"]["sha256"]["run.log"],
              "spectral resume20 changed")
        check(ab["cpu-C"]["l_digest"] == ab["cpu-D"]["l_digest"] == runs["cpu-high-3"]["L_sha256"],
              "compensated whitening changed")
        for seed in "CD":
            for prefix in ("two-", "rhf-"):
                check(runs[prefix + seed]["sha256"]["initial.bin"] == ab["cpu-" + seed]["reordered_digest"],
                      "changed initial RHF control")
        check(runs["cpu-high-3"]["sha256"]["initial.bin"] == ab["cpu-D"]["reordered_digest"], "CPU D start")
        for name, folder in PATHS.items():
            row = runs.get(name) or self.average["limited"][name]
            atomic = name.startswith("SA") or name == "alt-10"
            start = "atomic" if atomic else {
                "from-C": "cpu-C-final", "from-D": "cpu-D-final", "continued": "alt-10-step299",
                "cpu-high-3": "cpu-RHF-D"}.get(name, "cpu-RHF-" + name[-1])
            self.add(name, folder, row["sha256"], row, row.get("backend", "GPU"), start,
                     "spectral20/20" if atomic else "cpu-spectral-split", row.get("phases_s", {}),
                     len(row["active_indices"]), row.get("states", len(row.get("last_macro_Eh", []))),
                     row.get("energy_Eh"), row.get("rms"), row.get("rhf_Eh", row.get("seed_rhf_Eh")), atomic)
        check(len({r["log_sha256"] for r in self.rows.values()}) == len(self.rows) == 24, "duplicate logs")
        check(len(self.values) == 23 and "alt-10" not in self.values, "unconverged run in energy table")
        check(len(self.average["pairs"]) == math.comb(len(runs), 2), "missing final overlap")
        # Check the common fields against the independently exported SA table.
        with (CAS / "sa3/benchmark.csv").open(encoding="utf-8", newline="") as f:
            records = list(csv.DictReader(f))
        check(len(records) == len(PATHS) and {r["run"] for r in records} == PATHS.keys(), "SA run set")
        for row in records:
            name = row["run"]
            saved = self.rows[name]
            for k in ("system", "basis", "df_basis", "CPU", "GPU", "physical_cores", "input_sha256"):
                check(str(saved[k]) == row[k], f"{name} SA metadata {k}")
            label = saved["optimizer_precision"]
            if saved["backend"] == "CPU" and saved["cas_df"] == "cpu-spectral-split":
                label += " / compensated spectral DF"
            check(label == row["precision"], f"{name} SA precision")
            for k in ("wall_s", "RHF_s", "CASSCF_s", "E0_Eh", "E1_Eh", "E2_Eh"):
                check(saved.get(k) == (float(row[k]) if row[k] else None), f"{name} SA quantity {k}")

    def compare(self, test, ref, kind):
        left, right = self.values[test], self.values[ref]
        check(left.keys() == right.keys(), f"state count {test}/{ref}")
        delta = {k: v - right[k] for k, v in left.items()}
        failed = [k for k, v in delta.items() if abs(v) > TOL]
        if kind == "ABCD":
            saved = self.abcd["pairs"][test[-1]]
            check(saved["abs_fallback"] == 0 and
                  all(saved["failed"]["gap" if k == "gap10" else k] == (k in failed) for k in delta),
                  f"gate {test}")
            check(all(saved["delta_gpu_minus_cpu"]["gap" if k == "gap10" else k] == v
                      for k, v in delta.items()), f"ABCD deltas {test}")
        key = test + "/" + ref
        if key in self.average["contrasts"]:
            saved = self.average["contrasts"][key]
            check(saved["delta_Eh"] == delta and saved["failed"] == len(failed)
                  and saved["abs_fallback"] == 0, f"contrast {key}")
        self.comparisons.append(dict(kind=kind, test=test, reference=ref, checked=len(delta),
                                     abs_tol_Eh=TOL, abs_fallback=0, failed=len(failed), failed_items=" ".join(failed),
                                     **{f"d{k}_Eh": v for k, v in delta.items()}))

    def check_contrasts(self):
        for case in "ABCD":
            self.compare("gpu-" + case, "cpu-" + case, "ABCD")
        for side in ("cpu-", "gpu-"):
            for a, b in ("BA", "DC", "CA", "DB"):
                self.compare(side + a, side + b, "RHF-start" if a + b in ("BA", "DC") else "CAS-whitening")
        for test, ref in (("D18", "gpu-D"), ("D20", "D18"), ("D20R", "D20"), ("D20R", "gpu-D")):
            check(all(self.rows[test][k] == self.rows[ref][k] for k in ("macro", "micro", "initial_sha256")),
                  f"work or starting orbitals changed {test}")
            self.compare(test, ref, "fixed-work")
        for side in ("gpu-D", "cpu-D"):
            self.compare("SA2-8", side, "independent-start")
        for key, kind in (("two-C/two-D", "RHF-start"), ("rhf-C/rhf-D", "RHF-start"),
                          ("rhf-D/cpu-high-3", "fixed-input"), ("SA3-8/cpu-high-3", "independent-start"),
                          ("SA3-8/rhf-D", "independent-start")):
            self.compare(*key.split("/"), kind)
        scan = self.read("sa3/third_root.json")
        check(scan["L_sha256"] == self.abcd["runs"]["cpu-D"]["l_digest"], "scan DF tensor")
        for tag, name in (("C", "cpu-C"), ("D", "cpu-D"), ("resume20", "SA2-8")):
            row = scan["runs"][tag]
            check([s["macro"] for s in row["steps"]] == list(range(self.rows[name]["macro"])), f"steps {tag}")
            check(min(s["gap21"] for s in row["steps"]) == row["min_gap21"], f"closest {tag}")

    def mode(self, name, fit, test, role):
        last = fit["history"][-1]
        check(last["residual"] <= fit["tol"], f"Ritz residual {name}")
        check(abs(test["relaxed"] - last["eig"]) <= fit["tol"], f"mode replay {name}")
        row = dict(run=name, role=role, rotations=fit["dimension"], rms=fit["replay"]["grad_rms"],
                   fixed=test["fixed"], relaxed=test["relaxed"], residual=test["residual"])
        for sample in test["samples"]:
            h = sample["h"]
            # Re-solving at zero displacement can differ slightly from the archived CI.
            fd = (sample["minus"]["relaxed"] + sample["plus"]["relaxed"]
                  - 2 * test["zero"]["relaxed"]) / h**2
            check(math.isclose(fd, sample["relaxed_curvature"], rel_tol=1e-10, abs_tol=1e-12),
                  f"central difference {name}, h={h}")
            check(test["relaxed"] * fd > 0, f"inconsistent curvature sign {name}")
            row[f"fd_{h:.3f}"] = fd
        self.curvatures.append(row)

    def check_modes(self):
        st = self.read("stability/results.json")
        for name, fit in st["representatives"].items():
            self.mode(name, fit, st["cases"][name]["mode_check"], "branch-representative")
        sa = self.read("sa3/stability/results.json")["endpoints"]
        for name, tag in (("SA3-8", "full"), ("from-C", "seedC"), ("from-D", "seedD")):
            self.mode(name, sa[tag]["hessian"], sa[tag]["displaced"], "endpoint")
        for name, prefix in (("SA2-10", "sa2expanded-"), ("SA3-10", ""), ("continued", "continued-")):
            fit = self.read(f"sa3/large/{prefix}refined.json")
            test = self.read(f"sa3/large/{prefix}checked.json")
            self.mode(name, fit, test, "endpoint")
        self.mode("alt-10@180", self.read("sa3/large/alt180.json"),
                  self.read("sa3/large/alt180-checked.json"), "nonstationary")

    def verify_raw(self, root):
        count = 0
        for name, files in self.raw.items():
            folder = root / self.rows[name]["raw_folder"]
            for path, expected in files.items():
                check(digest(folder / path) == expected, f"raw file changed: {folder / path}")
                count += 1
            saved = self.rows[name]
            if saved["backend"] == "GPU":
                blocks = json.loads((folder / "input.json").read_text(encoding="utf-8"))["bagel"]
                gpu = blocks[0].get("gpu", blocks[-1].get("casscf_opt", {}).get("gpu", {}))
                adaptive = gpu.get("adaptive_casscf", gpu.get("adaptive_precision", False))
                check(adaptive == gpu.get("ozaki2") == (saved["optimizer_precision"] != "FP64"),
                      f"archived precision changed: {name}")
                check(gpu.get("cumulative_recovery", False) == saved["cumulative_recovery"],
                      f"recovery policy changed: {name}")
        print(f"{count} raw files match the recorded hashes")

    def outputs(self):
        self.collect()
        self.check_contrasts()
        self.check_modes()
        tables = {
            "runs.csv": table("run status system basis df_basis backend CPU physical_cores GPU start cas_df "
                              "optimizer_precision cumulative_recovery includes_RHF nstate "
                              "active_electrons active_orbitals csf macro micro wall_s RHF_s CASSCF_s optimizer_s "
                              "micro_s denom_s orbital_rms RHF_Eh E0_Eh E1_Eh E2_Eh gap10_Eh gap20_Eh gap21_Eh "
                              "raw_folder input_sha256 initial_sha256 log_sha256", self.rows.values()),
            "comparisons.csv": table("kind test reference dE0_Eh dE1_Eh dE2_Eh dgap10_Eh dgap20_Eh dgap21_Eh "
                                     "checked abs_tol_Eh abs_fallback failed failed_items", self.comparisons),
            "curvature.csv": table("run role rotations rms fixed relaxed residual fd_0.020 fd_0.010 fd_0.005",
                                   self.curvatures),
        }
        # Include the supporting numerical records even when a short table
        # needs only a subset. Keep the historical five-case suite separate.
        sources = {p for folder in ("abcd", "fast", "spectral", "stability", "sa3")
                   for p in (CAS / folder).rglob("*") if p.suffix in (".csv", ".json", ".html")}
        check(self.inputs.issubset({str(p.relative_to(CAS)) for p in sources}), "manifest coverage")
        hashes = {str(p.relative_to(CAS)): digest(p) for p in sources}
        hashes.update({"data/" + k: hashlib.sha256(v).hexdigest() for k, v in tables.items()})
        tables["SHA256SUMS"] = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode()
        return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, help="Parent directory of abcd-1220 and sa3-1220")
    parser.add_argument("--export", type=Path, help="Write a comparison copy in a new directory")
    args = parser.parse_args()
    study = Study()
    output = study.outputs()
    if args.raw_root:
        study.verify_raw(args.raw_root)
    if args.export:
        args.export.mkdir(parents=True)
        for key, data in output.items():
            (args.export / key).write_bytes(data)
    else:
        for key, data in output.items():
            check((HERE / key).read_bytes() == data, f"{key} differs from reconstructed records")
    print(f"{len(study.rows)} runs, {len(study.values)} converged, {len(study.comparisons)} contrasts, "
          f"{len(study.curvatures)} mode checks. Recorded failures are retained.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as error:
        sys.exit(f"Audit failed: {error}")

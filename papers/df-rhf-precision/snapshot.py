"""Extract only the numerical records used by this manuscript from the BAGEL tree."""
from pathlib import Path
import json
import re
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
research = here.parents[1] / "tools/gpu/research"
out = here / "reproduce/inputs"
out.mkdir(parents=True, exist_ok=True)
prec = research / "precision"
for script in ["audit.py", "audit_rhf.py"]:
    subprocess.run([sys.executable, "-B", script], cwd=prec, check=True, stdout=subprocess.DEVNULL)

sources = []


def source(path):
    p = research / path
    sources.append(path)
    return p


def read(path):
    return json.loads(source(path).read_text())


def write(name, data):
    def public(obj):
        if isinstance(obj, dict):
            return {k: public(v) for k, v in obj.items() if not k.endswith(("sha256", "_digest"))}
        if isinstance(obj, list):
            return [public(v) for v in obj]
        return obj
    raw = json.dumps(public(data), indent=2, allow_nan=False) + "\n"
    if "/home/" in raw or "/Users/" in raw or re.search(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.(?:\d+\.){1,2}\d+\b", raw):
        raise ValueError("Private data in extract")
    (out / name).write_text(raw)


def keep(obj, keys):
    return {k: obj[k] for k in keys.split() if k in obj}


shutil.copyfile(source("precision/columns.csv"), out / "columns.csv")
mol = read("casscf/diagnostic_inputs.json")
w = read("rhf_whitening.json")
s = read("metric_spectral.json")
f = read("rhf_native_fp64.json")
sub = read("casscf/abcd/rhf_subspaces.json")
c = read("precision/rhf_controls.json")
systems = {}
for name, key, sample in [
    ("TPE", "ta", "binary128_sample"),
    ("Oxazole", "ox", "oxazole_diagnostic_1thread"),
]:
    m = mol[key]["input"][0]
    systems[name] = keep(m, "basis df_basis angstrom geometry")
    systems[name].update(keep(w[sample], "n q columns methods"))
    assert m["angstrom"]
    g = m["geometry"]
    (out / (name + ".xyz")).write_text(
        f"{len(g)}\n{name} in angstrom, input order\n"
        + "".join(a["atom"] + " " + " ".join(map(str, a["xyz"])) + "\n" for a in g)
    )
write("molecules.json", systems)
r = {}


def add(tag, row):
    r[tag] = keep(
        row,
        "energy residual iterations initial moduli metric spectral precision times_s gpu_overrides",
    )


add("cpu", f["cpu_result"])
add("compensated", w["compensated_cpu"])
add("spectral", s["spectral_compensated_cpu"])
for i, row in enumerate(f["gpu_runs"], 1):
    add(f"native-{i}", row)
for i, row in enumerate(w["gpu_runs"], 1):
    add("gpu" if i == 1 else f"gpu{i}", row)
for group in [
    w["previous_pair"],
    s["runs"],
    s["injection_diagnostics"],
    s["unrefined_diagnostics_3cores"],
]:
    for key, row in group.items():
        add(key, row)
assert len(r) == 30
write("runs.json", r)
write("controls.json", c)
write("metric.json", keep(s, "gram independent_residual"))
write(
    "subspaces.json",
    {
        "pairs": {key: v["occupied_sin_max"] for key, v in sub["pairs"].items()},
        "exports": sub["runs"],
    },
)
assert "4723.35" in source("metric_spectral.md").read_text()
assert "996.30033643029953" in source("rhf_initial.md").read_text()
write(
    "setup.json",
    dict(
        **keep(
            f,
            "date cpu cores omp_threads mkl_threads mpi_ranks gpu cuda nocc hf gpu_options initial_cpu_Eh",
        ),
        gemmul8=w["gemmul8"],
        panel=keep(w["binary128_sample"], "panel_columns panel_ms"),
        gpu_base=mol["ta"]["input"][0]["gpu"],
        # Reported in the spectral and initial-energy notes, respectively.
        lambda_max_approx=4723.35,
        frozen_total_Eh="-996.30033643029953",
    ),
)
for name in [
    "check_whitening.cc",
    "check_whitening.cu",
    "check_spectral.cc",
    "check_spectral.cu",
    "metric_reference.py",
]:
    source(name)
write("sources.json", sorted(set(sources)))

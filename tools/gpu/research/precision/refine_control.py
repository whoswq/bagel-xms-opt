#!/usr/bin/env python3
"""Build an isolated GPU RHF diagnostic against a completed CUDA build.

Run the resulting refine_control executable with the same spectral HF input
and BAGEL_PROBE_REFINEMENTS set to auto (production), 0 or 1. Fixed counts
are experimental and can leave the retained-space residual above tolerance.
PROBE_EXCHANGE reports the two Fock evaluations at one density, even if the
second evaluation requires more SCF steps. Iterations start at zero.
"""
import argparse
from pathlib import Path
import shlex
import subprocess


ROOT = Path(__file__).resolve().parents[4]


def replace_once(source, original, replacement):
    if source.count(original) != 1:
        raise ValueError(f"Expected one occurrence of {original!r}")
    return source.replace(original, replacement)


def metric():
    source = (ROOT / "src/df/cuda/metric.cuh").read_text()
    source = replace_once(source, "#include <cmath>", """#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>""")
    source = replace_once(source, "  SpectralCheck result;", r"""  SpectralCheck result;
  const char* setting = std::getenv("BAGEL_PROBE_REFINEMENTS");
  const std::string mode = setting ? setting : "auto";
  if (mode != "auto" && mode != "0" && mode != "1")
    throw runtime_error("Expected BAGEL_PROBE_REFINEMENTS=auto, 0 or 1");""")
    return replace_once(source, "    if (result.final <= 1.e-12) return result;", r"""    std::ostringstream report;
    report.precision(17);
    report << "  PROBE_REFINEMENT mode=" << mode << " step=" << result.steps
           << " rank=" << rank << " residual=" << result.final << '\n';
    std::cout << report.str();
    if (mode == "auto") {
      if (result.final <= 1.e-12) return result;
    } else if (result.steps == (mode == "0" ? 0 : 1)) {
      if (!std::isfinite(result.final) || sum >= 1.)
        throw runtime_error("Invalid retained-space residual in refinement control");
      return result;
    }""")


def resident():
    source = (ROOT / "src/scf/hf/cuda/resident.cu").read_text()
    source = replace_once(source, "  SCFStep previous{};", "  SCFStep previous{};\n  int probe_iteration = 0;")
    source = replace_once(source, "    previous = step;", "    previous = step;\n    ++probe_iteration;")
    marker = '''      stop_trials("exchange");
      step = evaluate_density(nuclear, threshold);'''
    return replace_once(source, marker, r'''      stop_trials("exchange");
      const SCFStep before = step;
      step = evaluate_density(nuclear, threshold);
      std::ostringstream report;
      report.precision(17);
      report << "  PROBE_EXCHANGE iteration=" << probe_iteration
             << " before_energy=" << before.energy << " before_residual=" << before.residual
             << " after_energy=" << step.energy << " after_residual=" << step.residual
             << " after_converged=" << step.converged << '\n';
      std::cout << report.str();''')


def build(cuda_build, out):
    src = cuda_build.resolve() / "src"
    flags = {}
    for line in (src / "Makefile").read_text().splitlines():
        key, sep, value = line.partition(" = ")
        if sep and key in {"NVCC", "NVCCFLAGS", "CXX", "CXXFLAGS", "LDFLAGS", "LIBS"}:
            flags[key] = shlex.split(value)
    if not {"-DBAGEL_CUSOLVER", "-DBAGEL_GEMMUL8"}.issubset(flags["NVCCFLAGS"]):
        raise ValueError("The spectral probe requires cuSOLVER and GEMMul8")

    out = out.resolve()
    out.mkdir()
    # The overlay precedes the unmodified sources for both metric includes.
    header = out / "src/df/cuda/metric.cuh"
    header.parent.mkdir(parents=True)
    header.write_text(metric())
    (out / "resident.cu").write_text(resident())
    nvcc = [*flags["NVCC"], "-O3", "-Xcompiler=-fPIC", f"-I{out}", f"-I{ROOT}", f"-I{src}",
            *flags["NVCCFLAGS"]]
    for unit, obj in [(ROOT / "src/df/cuda/df_jk.cu", "cuda_df.o"), ("resident.cu", "cuda_scf.o")]:
        subprocess.run([*nvcc, "-c", unit, "-o", obj], cwd=out, check=True)

    # As in research/build.sh, resolve the diagnostic objects before archives.
    cuda = src / "libbagel_cuda.a"
    archives = sorted(p for p in src.rglob("libbagel_*.a") if p.name != cuda.name)
    if cuda.exists():
        archives.append(cuda)
    subprocess.run([
        *flags["CXX"], *flags["CXXFLAGS"], *flags["LDFLAGS"], "-o", "refine_control",
        src / "main.o", src / ".libs/run_bagel.o", src / ".libs/static.o",
        "cuda_df.o", src / "cuda_integrals.o", "cuda_scf.o", src / "cuda_ci.o",
        "-Wl,--start-group", src / "cuda_backend.o", *archives, "-Wl,--end-group", *flags["LIBS"],
    ], cwd=out, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda_build", type=Path)
    parser.add_argument("new_output_dir", type=Path)
    args = parser.parse_args()
    build(args.cuda_build, args.new_output_dir)

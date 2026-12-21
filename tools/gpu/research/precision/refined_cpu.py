#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Emit or build a standalone CPU retained-space refinement diagnostic.

Use a CPU RHF input with compensated_df=true. BAGEL_PROBE_REFINE=0 keeps
the original CPU factors and reports their defect. The default (1) refines
them before the otherwise unchanged spectral SCF. No production edits.
"""
import argparse
from pathlib import Path
import subprocess
import sys

research = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(research))
from metric_reference import replace, source as spectral_source


def kernels():
    # Reuse the exact splitting and binary128 accumulation of the host check.
    # Use BAGEL's Fortran BLAS wrapper to avoid conflicting MKL declarations.
    host = (research / "check_spectral.cc").read_text()
    product = host[host.index("using Matrix ="):host.index("static Matrix read_matrix")]
    product = replace(product,
                      "cblas_dgemm(CblasColMajor, CblasNoTrans, transpose_b ? CblasTrans : CblasNoTrans,",
                      'dgemm_("N", transpose_b ? "T" : "N",')
    return r"""
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace retained_probe {
""" + product + r"""
static void refine(Matrix& v, Matrix& u, const Matrix& d) {
  const int n = d.size();
  const size_t nn = size_t(n)*n;
  const char* option = std::getenv("BAGEL_PROBE_REFINE");
  const std::string mode = option ? option : "1";
  if (mode != "0" && mode != "1")
    throw std::runtime_error("BAGEL_PROBE_REFINE must be 0 or 1");
  if (v.size() != nn || u.size() != nn) throw std::runtime_error("Invalid CPU metric size");
  int rank = 0;
  for (int j = 0; j < n; ++j) {
    if (!std::isfinite(d[j]) || d[j] < 0.) throw std::runtime_error("Invalid spectral weight");
    rank += d[j] > 0.;
    // Match the lower triangle used by the CPU eigensolver.
    for (int i = 0; i < j; ++i) v[i+size_t(n)*j] = v[j+size_t(n)*i];
  }
  if (!rank) throw std::runtime_error("Empty retained space");
  Matrix ut(nn), update(nn);
  for (int step = 0; ; ++step) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) ut[i+size_t(n)*j] = u[j+size_t(n)*i];
    const auto h = multiply(n, ut, multiply(n, v, u, false), false);
    // Check all entries with the opposite association, as in check_spectral.cc.
    const auto check = multiply(n, multiply(n, ut, v, false), u, false);
    long double internal2 = 0., error2 = 0., scale2 = 0.;
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const size_t k = i+size_t(n)*j;
        const double unit = i == j;
        update[k] = unit;
        if (!d[i] || !d[j]) continue;
        // W = D U^T. Apply U <- U D (I - R/2) D^{-1} on retained columns.
        const auto lower = std::max(i,j)+size_t(n)*std::min(i,j);
        const double defect = d[i]*h[lower]*d[j] - unit;
        update[k] -= .5*defect*(d[i]/d[j]);
        internal2 += (long double)defect*defect;
        const long double entry = (long double)d[i]*check[k]*d[j];
        error2 += (entry-unit)*(entry-unit);
        scale2 += entry*entry;
      }
    }
    if (!std::isfinite(internal2) || !std::isfinite(error2) || !std::isfinite(scale2))
      throw std::runtime_error("Nonfinite CPU spectral residual");
    const long double internal = std::sqrt(internal2/rank);
    const long double relative = std::sqrt(error2/std::max(scale2, (long double)rank));
    std::printf("CPU_REFINEMENT step=%d rank=%d internal=%.17Le relative=%.17Le enabled=%s\n",
                step, rank, internal, relative, mode.c_str());
    std::fflush(stdout);
    if (mode == "0") return;
    if (internal <= 1.e-12L) {
      if (relative > 1.e-12L) throw std::runtime_error("CPU spectral check failed");
      return;
    }
    if (internal2 >= 1. || step >= 3) throw std::runtime_error("CPU refinement did not converge");
    u = multiply(n, u, update, false);
  }
}
} // namespace retained_probe
"""


def source():
    cc = spectral_source()
    anchor = "namespace bagel {\n\n// Independent reference for real"
    cc = replace(cc, anchor, kernels() + "\n" + anchor)
    cc = replace(cc, "        data2_->diagonalize(eig);", """
        std::vector<double> raw(data2_->data(), data2_->data()+data2_->size());
        data2_->diagonalize(eig);
        for (int i = 0; i < g.naux(); ++i)
          if (!std::isfinite(eig[i])) throw std::runtime_error("Nonfinite CPU eigenvalue");""")
    copy = "vectors.assign(data2_->data(), data2_->data()+data2_->size());"
    return replace(cc, copy, copy + "\n        retained_probe::refine(raw, vectors, weights);")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", nargs=2, metavar=("CUDA_BUILD", "NEW_OUTPUT_DIR"))
    args = parser.parse_args()
    if args.build:
        script = research / "build.sh"
        recipe = replace(script.read_text(), 'driver="$here/metric_reference.py"',
                         'driver="$here/precision/refined_cpu.py"')
        subprocess.run(["bash", "-c", recipe, str(script), *args.build, "spectral_cpu"], check=True)
        target = Path(args.build[1])
        (target / "spectral_cpu").rename(target / "refined_cpu")
    else:
        print(source())

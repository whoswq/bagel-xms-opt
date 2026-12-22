// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/cuda/df_jk.h>

namespace bagel {
class PTree;

namespace gpu {
// Validated once, before allocating the host DF tensor. No private JSON
// flags are needed to select a solver or to skip integral construction.
enum class HostDF { None, Immediate, Overlap };

struct RHFOptions {
  RHFOptions(const PTree& blocks, const PTree& options);

  Settings df;
  HostDF host = HostDF::None;
  bool integrals = true;
  bool verify = false;
  bool resident_scf = false;
  bool adaptive_scf = false;
  bool keep_host_ao = false;
  int cas_closed = 0, cas_active = 0, guess_electrons = 0;
  bool reference_metric = false;
  MetricInverse metric_inverse = MetricInverse::CPU;
};

}  // namespace gpu
}  // namespace bagel

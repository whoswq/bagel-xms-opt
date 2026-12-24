// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/pt2/cuda/csf.h>
#include <memory>
#include <vector>

namespace bagel { namespace gpu {

struct Caspt2GramStats {
  std::size_t tile, bytes, h2d, d2h;
  bool resident = false, reused = false;
  bool streamed = false, sliced_csr = false;
};

// One scoped set of immutable CSF inputs for all bra jobs of this state
// cache. No device allocation until a job actually requests a CUDA Gram.
class Caspt2GramBatch {
  struct Storage;
  const void* owner_;
  std::unique_ptr<Storage> storage_;
public:
  explicit Caspt2GramBatch(const void* owner);
  ~Caspt2GramBatch();
  Caspt2GramBatch(const Caspt2GramBatch&) = delete;
  Caspt2GramBatch& operator=(const Caspt2GramBatch&) = delete;

  // Panels index [D0,F0,D1,F1,...]. A zero tile requests the single-bra
  // implementation when there is no matching batch or its inputs do not fit.
  static Caspt2GramStats run(const void* owner, int n, std::size_t rows, int bw, const CiCsr& ops,
                             const double* df, int states, int bra, const std::vector<int>& panels,
                             std::size_t limit, std::vector<std::vector<double>>& grams);
};

// Each right-hand side is a rows-by-n² column-major CSF matrix (D or F).
// Grams use the same canonical prefix and panel order as the host solver.
Caspt2GramStats caspt2_gram(int n, std::size_t rows, int bw, const GramCsf& csf,
                            const std::vector<const double*>& rhs, std::size_t limit,
                            std::vector<std::vector<double>>& grams);

} }

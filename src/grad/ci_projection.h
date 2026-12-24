// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace bagel { namespace cas_response {

#ifdef BAGEL_CUDA
// Optional lease on immutable excitation tables and all D/F panels.
// The owner keeps the source arrays unchanged for the lifetime of this
// lease, and must release it before ending the response session.
struct CIProjectionInputs;
// At a synchronous target boundary only the read-only lease remains live.
void release_projection_scratch();

// The excitation table is immutable for one group of CI projections. Each
// projection consumes canonical (hi-outer) blocks, independent of SMITH.
class CIProjection {
  struct Impl;
  std::unique_ptr<Impl> data_;
 public:
  CIProjection();
  ~CIProjection();
  bool attach(int n, int rows, std::size_t max_slab, std::size_t budget,
              const std::vector<uint64_t>& offsets, const std::vector<uint32_t>& columns,
              const std::vector<double>& values, bool fast=false,
              std::shared_ptr<const CIProjectionInputs>* lease=nullptr,
              const std::vector<double>* state_df=nullptr, std::size_t row_limit=0);
  // The optional second panel contributes to RHS 0 only. Weights are
  // [zero, one, two0, interleaved two/direct blocks, three0, three blocks].
  // Result is [rows * states, optional n*n direct contraction].
  bool project(int states, int width, bool direct, const double* ket, const double* first,
               const double* second, const std::vector<double>& weights, std::vector<double>& result);
  // With row_limit, generate the singles from ket. A non-null active
  // Fock adds one diagonal contribution to the first right-hand side.
  bool project_rows(int states, int width, bool direct, const double* ket, const double* fock,
                    const std::vector<double>& weights, std::vector<double>& result);
  bool compare(const std::vector<double>& result, const std::vector<double>& reference);
};
#endif

} } // bagel::cas_response

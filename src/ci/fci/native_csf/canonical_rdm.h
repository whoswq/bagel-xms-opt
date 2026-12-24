// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>
#include <src/wfn/rdm.h>

namespace bagel { namespace native_csf {

// A block of sorted orbital triples. The cached and table-free generators
// use identical bra/ket ordering and normal-order corrections. Each ket
// owns a D panel followed by its optional Fock-contracted panel.
struct CanonicalGrams {
  const std::size_t n, p, nk;
  std::size_t bw, n_panels = 0;
  std::vector<std::size_t> panel_3, adj;
  std::vector<int> panel_4f;
  std::vector<std::vector<double>> blocks;

  CanonicalGrams(std::size_t orbitals, const std::vector<std::uint8_t>& need4,
                 std::size_t width = 0);

  // Consumes the Gram blocks in place on the column-wise CUDA path.
  std::vector<std::tuple<std::shared_ptr<RDM<3>>, std::shared_ptr<RDM<3>>>>
  unpack(const std::vector<std::shared_ptr<const RDM<2>>>& rdm2,
         const std::shared_ptr<const Matrix>& fock, bool on_device);
};

} }

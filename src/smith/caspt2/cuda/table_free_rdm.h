// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace bagel { namespace gpu {

// Single-device, real singlet XMS energy. Roots are column-major CSF
// coefficients in BGCSF01 order. Construct, use and release on one thread.
class TableFreeRdm {
  struct Storage;
  std::unique_ptr<Storage> storage_;
public:
  TableFreeRdm(int n, int electrons, int states, std::size_t rows,
               const double* roots, std::size_t limit_bytes = 0);
  ~TableFreeRdm();
  TableFreeRdm(const TableFreeRdm&) = delete;
  TableFreeRdm& operator=(const TableFreeRdm&) = delete;

  // Replace all roots after the XMS reference rotation.
  void update(const double* roots);
  void fock_projection(const double* fock, double* out);
  // Fully normal-ordered 1- and 2-RDMs, with the FCI orbital order.
  void lower(int bra, int ket, double* one, double* two);
  // Same raw three-pair Gram blocks as FCI::rdm34f_bra_batch_canonical.
  // The caller sizes each block with the high index outermost. For each
  // ket emit D, then F when requested. Off-diagonal F requires a single
  // ket per batch. SS-SR only requests diagonal F.
  // Returns the total number of row slabs across all column stripes.
  std::size_t higher(int bra, const std::vector<int>& kets,
                     const std::vector<std::uint8_t>& need4, const double* fock,
                     int bw, std::vector<std::vector<double>>& grams);
};

} }

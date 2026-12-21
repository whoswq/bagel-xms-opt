// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/ci/fci/fci.h>

namespace bagel {

// Contract packed double excitations without forming a full four-body density.
class ProjectedFCI : public FCI_bare {
 public:
  using FCI_bare::FCI_bare;
  // A diagonal reference only. Return the normal-ordered three-body density and B^T Z.
  std::pair<std::shared_ptr<RDM<3>>, std::shared_ptr<Matrix>>
  nevpt2_gram(int state, const RDM<2>& rdm2, const Matrix& eri,
              std::shared_ptr<const PTree> options, bool profile, int ozaki=0) const;

  // SS-SR determinant batches need all transition 3-RDMs but only diagonal
  // Fock-weighted 4-RDMs. Off-diagonal tuples have a null second member.
  std::vector<std::tuple<std::shared_ptr<RDM<3>>, std::shared_ptr<RDM<3>>>>
  caspt2_diagonal_4f(int bra, const std::vector<int>& kets, std::shared_ptr<const Matrix> fock,
                     std::size_t determinant_rows, std::size_t* local_ebra_slabs) const;
};

}

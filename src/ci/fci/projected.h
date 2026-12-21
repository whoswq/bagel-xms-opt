// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/ci/fci/fci.h>

namespace bagel {

// A diagonal reference only. Return the normal-ordered three-body density
// and B^T Z with packed double excitations B. No full four-body density.
class ProjectedFCI : public FCI_bare {
 public:
  using FCI_bare::FCI_bare;
  std::pair<std::shared_ptr<RDM<3>>, std::shared_ptr<Matrix>>
  nevpt2_gram(int state, const RDM<2>& rdm2, const Matrix& eri,
              std::shared_ptr<const PTree> options, bool profile, int ozaki=0) const;
};

}

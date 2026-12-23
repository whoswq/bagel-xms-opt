// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <vector>

namespace bagel { namespace cas_response {

// A block of the two-particle density can be stored in either pair
// order. A missing block is zero for that target only.
struct YTerm {
  std::size_t k_off=0, k_sz=0, l_off=0, l_sz=0;
  std::vector<const double*> dptrs;
  std::vector<char> trans;
};
struct YTask {
  std::size_t i_off=0, i_sz=0, j_off=0, j_sz=0, work=0;
  std::vector<YTerm> terms;
};

#ifdef BAGEL_CUDA
bool y_density(std::size_t aux, std::size_t occ, std::size_t all, const double* full,
               const std::vector<YTask>& tasks, const std::vector<double*>& targets,
               int closed, const std::vector<const double*>& one, std::size_t ld);
#endif

} } // bagel::cas_response

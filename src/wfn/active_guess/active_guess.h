// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <memory>

namespace bagel {
class Matrix;
class PTree;
class Reference;

namespace active_guess {

// The caller supplies the unshifted AO Fock at the converged RHF density.
std::shared_ptr<const Reference> generate(const PTree&, const Reference&, const Matrix& fock,
                                          const Matrix* overlap = nullptr);
std::shared_ptr<PTree> casscf_input(const PTree&, const Reference& guess);

} // namespace active_guess
} // namespace bagel

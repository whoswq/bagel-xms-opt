// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/residual.h>
namespace bagel { namespace gpu { namespace a1 {
class Joint {
  struct Storage;
  std::unique_ptr<Storage> data_;
 public:
  struct Slice {
    Host h;
    const double *z_xxh, *z_xhh;
    double e0;
  };
  struct Block {
    const double *y, *s, *w;
  };
  using Equation = std::array<Block,7>;
  Joint(Dimensions, const std::vector<Slice>&, const Layout&, const std::vector<AibjTile>&,
        const Equation&, std::size_t budget);
  ~Joint();
  std::size_t bytes() const;
  void apply(int target, const std::vector<const double*>& in, const std::vector<double*>& out);
  // Iterate only the active sectors. The original RHS stays read-only on
  // the host for exact recovery of all external sectors and verification.
  struct Run {
    std::vector<double> errors;
    // The Schur recurrence and the independently reconstructed equations
    // have distinct residuals. Negative full means host verification.
    double first=-1., full=-1., verify_seconds=0.;
    int corrections=0;
    std::array<double,8> energy{};
    std::size_t workspace=0, uploaded=0, downloaded=0;
  };
  Run solve(int target, const std::vector<const double*>& rhs, const std::vector<double*>& out,
            int maxiter, double scale, double threshold);
};

std::size_t joint_transform(Dimensions dims, const Layout& tiles, const std::vector<AibjTile>& ext,
    const std::vector<SourcePlan>& plans, const std::vector<const double*>& input,
    const std::vector<double*>& output, const std::vector<const double*>& denom,
    std::size_t limit);


} } }

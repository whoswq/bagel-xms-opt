// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/subspace.h>
#include <src/util/cuda/ozaki.h>

namespace bagel { namespace gpu { namespace a1 {

// Host inputs are views of the retained A1 factors. No CUDA headers are
// needed by the C++ solver. The device uses the same column-major shapes.
struct Dimensions {
  int nc, na, nv, rx, rh, rxx, rhh, rxh, rxxh, rxhh;
  double e0, e0loc, shift2;
};
template<class P> struct Factors {
  P eig_c, eig_v, F_cx, F_ca, F_xa;
  P M_cx_arbi, M_xa_airj, v_airs_aibj;
  P K_arbs_arbi, K_arbs_arbi_sw, K_risj_airj, K_risj_airj_sw, K_airs_arbi, K_airs_airj;
  P Y_xx, Y_hh, Y_xh, Z_xxh, Z_xhh, W_tr_xxh, W_arbi_arst, W_tr_xhh_risj, W_airj_rist;
  P phi[7];
};
using Host = Factors<const std::vector<double>*>;
struct AibjTile {
  int physical, base, ni, na, nj, nb;
};
class Residual {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  Residual(Dimensions dims, const Host& factors, std::size_t rows, std::size_t budget,
           Caspt2Space& space, bool profile);
  ~Residual();
  std::size_t bytes() const;
  int panel_width() const;
  bool prepare_schur(const std::vector<AibjTile>& tiles, const double* source);
  bool prepare_schur(const std::vector<AibjTile>& tiles, const double* source, double scale);
  double start(const double* grad, double min_norm);
  void read_gradient(double* grad);
  void finish(double* aibj);
  // Only the iterative action can use this optional workspace. Allocate
  // after the Schur extension so setup and the Krylov basis take priority.
  void begin_iterations(int moduli);
  ozaki::Stats product_stats() const;
  void apply(double inv_norm);
  void read_incoming(double* c, double* sigma);
  // Seconds, after the small projection has synchronized the stream.
  double elapsed() const;
};
} } }

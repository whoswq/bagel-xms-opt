// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/subspace.h>
#include <src/util/cuda/ozaki.h>
#include <array>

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
// One contiguous run of active rows within an RMA tile. A negative
// compact offset denotes rows removed by metric truncation.
struct LayoutTile {
  int physical, compact, pitch, rows, n1, n2, n3;
};
struct SectorLayout {
  std::size_t words=0;
  std::vector<LayoutTile> tiles;
};
using Layout = std::array<SectorLayout,7>;
// Initial SS-SR adjoint source. The two tile lists map different RMA
// orders to the same full (before metric truncation) sector matrices.
struct SourceTile {
  int physical, base, n[4], stride[4];
};
struct SourcePlan {
  struct Matrix {
    int rows, cols, outer, middle;
    const double* shalf;
  };
  std::array<Matrix,7> sectors{};
  std::vector<SourceTile> input, output;
};
class LambdaSource {
  struct Storage;
  std::unique_ptr<Storage> data_;
public:
  LambdaSource(const SourcePlan&, const double* raw, std::size_t words, std::size_t limit);
  ~LambdaSource();
  std::size_t bytes() const;
  void read(std::size_t offset, std::size_t words, double* dest) const;
};

class Residual {
  struct Storage;
  std::unique_ptr<Storage> data_;
  double initialize_rhs(double min_norm);
public:
  Residual(Dimensions dims, const Host& factors, std::size_t rows, std::size_t budget,
           Caspt2Space& space, bool profile);
  ~Residual();
  std::size_t bytes() const;
  int panel_width() const;
  bool flat_exchange() const;
  bool joint_forward() const;
  bool prepare_schur(const std::vector<AibjTile>& tiles, const double* source);
  bool prepare_schur(const std::vector<AibjTile>& tiles, const double* source, double scale);
  // The read-only host source must remain valid through finish().
  bool borrow_schur(const std::vector<AibjTile>& tiles, const double* source, double scale);
  // Call before start() only for unscaled sequential lambda. In this
  // mode apply() consumes next, which combine() regenerates each step.
  bool prepare_summary();
  using Summary=std::array<double,8>;
  const Summary& summary() const;
  double start(const double* grad, double min_norm);
  double start_tiled(const Layout&, const std::array<const double*,7>&, double min_norm);
  void read_tiled(int sector, const SectorLayout&, double* output, bool sigma);
  void read_gradient(double* grad);
  void finish(double* aibj);
  // After finish(), expand the final orthogonal solution before any
  // further layout transfers. Does not change the solution or its image.
  using RetainedY=std::array<const std::vector<double>*,7>;
  bool can_expand() const;
  bool redundant(const SourcePlan&,const RetainedY&,double* output,std::size_t words);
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

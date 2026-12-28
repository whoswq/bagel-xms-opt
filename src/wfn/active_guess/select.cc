// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/wfn/active_guess/select.h>
#include <src/util/math/matop.h>

using namespace std;
using namespace bagel;
using namespace bagel::active_guess;

namespace {
// Both blocks use ascending orbital energies. Keep the upper end of the
// occupied block and the lower end of the virtual block at the CAS boundary.
Matrix canonical(const Matrix& space, const Matrix& fock) {
  Matrix reduced = space % fock * space;
  VectorB energy(reduced.ndim());
  reduced.diagonalize(energy);
  return space * reduced;
}

void remove_selected(Matrix& v, const Matrix& q, int k) {
  if (!k) return;
  const auto selected = q.slice(0,k);
  for (int pass = 0; pass < 2; ++pass)
    v.ax_plus_y(-1.,selected * (selected % v));
}

int block(Selection& out, const Projections& p, const Matrix& mo_fock,
          int start, int n, int quota, bool occupied, double threshold) {
  const Role role = occupied ? Role::Occupied : Role::Virtual;
  if (count_if(p.targets.begin(),p.targets.end(),[&](const Target& t){ return t.role == role; }) > quota)
    throw runtime_error(occupied ? "active_guess: too many named occupied targets" :
                                   "active_guess: too many named virtual targets");
  if (!n) return 0;
  if (!quota) {
    for (int i = start; i < start+n; ++i) out.rotation(i,i) = 1.;
    return 0;
  }

  const auto f = mo_fock.get_submatrix(start,start,n,n);
  Matrix q(n,quota);
  const int first = start + (occupied ? n-quota : 0);
  int k = 0;
  auto append = [&](Matrix v, const string& source) {
    remove_selected(v,q,k);
    const double norm = v.norm();
    if (!isfinite(norm) || norm < 1.e-10)
      throw runtime_error("active_guess: vanishing or dependent projected direction " + source);
    for (int i = 0; i < n; ++i) q(i,k) = v(i,0)/norm;
    out.sources[first+k++] = source;
  };

  for (size_t j = 0; j < p.targets.size(); ++j)
    if (p.targets[j].role == role)
      append(*p.raw.get_submatrix(start,j,n,1),p.targets[j].label);

  int candidates = 0;
  if (p.screen && k < quota) {
    auto b = p.screen->cut(start,start+n);
    remove_selected(*b,q,k);
    // The left singular vectors diagonalize the AVAS projector B B^T.
    // No large, rank-deficient square projector has to be formed.
    vector<double> singular(min(b->ndim(),b->mdim()));
    auto u = get<0>(b->svd(singular.data()));
    for (double x : singular)
      if (x > 1.e-10 && x*x > threshold) ++candidates;
    const int take = min(quota-k,candidates);
    // LAPACK orders singular values from largest to smallest. In strict
    // projection mode keep that ordering, without cutting through a tie.
    if (p.projection_only && take && take < int(singular.size()) &&
        abs(singular[take-1]*singular[take-1] - singular[take]*singular[take]) <= 1.e-10)
      throw runtime_error("active_guess: projection cutoff splits a degenerate group");
    const bool trim = candidates > take && !p.projection_only;
    if (trim) u = make_shared<Matrix>(canonical(*u->slice_copy(0,candidates),*f));
    const int offset = trim && occupied ? candidates-take : 0;
    for (int i = offset; i < offset+take; ++i)
      append(*u->slice_copy(i,i+1),trim ? "avas_frontier" : "avas");
  }
  if (p.projection_only && k < quota)
    throw runtime_error(occupied ? "active_guess: insufficient occupied projection rank" :
                                   "active_guess: insufficient virtual projection rank");

  // The unused left singular vectors span the exact orthogonal complement.
  // Canonicalizing it both supplies the missing frontier functions and
  // leaves a well-ordered inactive/external block for the next calculation.
  if (k < n) {
    shared_ptr<Matrix> rest;
    if (k) {
      auto u = get<0>(q.slice_copy(0,k)->svd());
      rest = make_shared<Matrix>(canonical(*u->slice_copy(k,n),*f));
    } else {
      rest = f->copy();
      VectorB energy(n);
      rest->diagonalize(energy);
    }
    const int missing = quota-k;
    if (missing) {
      q.copy_block(0,k,n,missing,rest->element_ptr(0,occupied ? n-quota : 0));
      fill_n(out.sources.begin()+first+k,missing,"frontier_fill");
    }
    if (n > quota)
      out.rotation.copy_block(start,occupied ? start : start+quota,n,n-quota,
                              rest->element_ptr(0,occupied ? 0 : missing));
  }
  out.rotation.copy_block(start,first,n,quota,q);
  return candidates;
}
} // namespace

Selection active_guess::select(const Projections& p, const Matrix& fock, int occupied,
                               int active_occ, int active_vir, double threshold, int open) {
  const int n = fock.ndim();
  Selection out{Matrix(n,n),vector<string>(n,"external"),0,0};
  fill_n(out.sources.begin(),occupied,"inactive");
  // Never mix distinct occupations. Every singly occupied orbital belongs
  // to the active space even if it has little weight in the AVAS targets.
  for (int i = occupied-open; i < occupied; ++i) {
    out.rotation(i,i) = 1.;
    out.sources[i] = "singly_occupied";
  }
  out.occupied_candidates = block(out,p,fock,0,occupied-open,active_occ-open,true,threshold);
  out.virtual_candidates = block(out,p,fock,occupied,n-occupied,active_vir,false,threshold);
  return out;
}

// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/wfn/ciwfn.h>

namespace bagel { namespace native_csf {

// This is a transient reference for adjacent energy methods. Keep the
// singlet columns on the CIWfn control block, never in a global pointer
// registry or a Dvec with a fictitious determinant dimension. No change to
// the CIWfn ABI or to the archive representation of ordinary references.
using TableFreeRoots = std::shared_ptr<const std::vector<double>>;
struct TableFreeOwner {
  TableFreeRoots roots;
  void operator()(const CIWfn* ci) const { delete ci; }
};

inline TableFreeRoots table_free_roots(const std::shared_ptr<const CIWfn>& ci) {
  const auto* owner = std::get_deleter<TableFreeOwner>(ci);
  return ci && owner ? owner->roots : nullptr;
}

inline std::shared_ptr<const CIWfn> with_table_free_roots(
    const std::shared_ptr<const CIWfn>& ci, TableFreeRoots roots) {
  if (!ci || !ci->det() || ci->civectors() || !roots || ci->nstates()<1 ||
      ci->nact()<2 || ci->nact()>16 || ci->det()->nelea()!=ci->det()->neleb())
    throw std::invalid_argument("Invalid table-free singlet reference");
  const auto choose=[](int n,int k) {
    size_t x=1;
    for (int i=1;i<=k;++i) x=x*(n-i+1)/i;
    return k<0 ? size_t(0) : x;
  };
  const int n=ci->nact(), m=ci->det()->nelea();
  const auto rows=choose(n,m)*choose(n,m)-choose(n,m-1)*choose(n,m+1);
  if (roots->size()!=rows*ci->nstates())
    throw std::invalid_argument("Table-free singlet root dimensions disagree");
  return std::shared_ptr<const CIWfn>(new CIWfn(*ci),TableFreeOwner{std::move(roots)});
}

} }

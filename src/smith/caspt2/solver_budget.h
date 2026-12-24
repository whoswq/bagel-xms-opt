// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <limits>
#include <cstddef>

namespace bagel { namespace SMITH { namespace CASPT2 {

// Single-rank SS-SR energy, shared external source. Size the dense MO
// integrals, both T representations, compact sources, cached actions and
// transition densities. Use full sector ranks before metric truncation.
// This is a planning estimate, not a bound on solver or allocator scratch.
inline std::size_t energy_host_bytes(std::size_t nc,std::size_t na,std::size_t nv,std::size_t roots) {
  const long double c=nc,a=na,v=nv,s=roots,cv=c*v,aa=a*a,ca=c+a,av=a+v;
  const long double other=aa*(v+c)*(v+c)+a*cv*(v+c)+aa*a*(v+c);
  const long double integrals=ca*ca*av*av;
  const long double vectors=(2*s+1)*cv*cv+4*s*other;
  const long double densities=s*s*(1+aa+aa*aa+aa*aa*aa)+s*aa*aa*aa;
  const long double bytes=sizeof(double)*(integrals+vectors+densities);
  const auto max=std::numeric_limits<std::size_t>::max();
  return bytes>=max ? max : static_cast<std::size_t>(bytes);
}

// Before any state builds its basis, charge all of its long-lived sectors
// and the largest of the sequential scratch allocations. The retained row
// count is known, but the factor ranks are not yet available on every team.
// Use full ranks for the factors and a full Schur panel. Actual allocation
// may use split panels, truncated factors or a borrowed external vector.
struct SolverBudget {
  std::size_t worker;
  int teams;
  std::size_t share;
};

inline SolverBudget plan_solver_budget(std::size_t rows,int cap,std::size_t nc,std::size_t na,
                                       std::size_t nv,int planned,std::size_t room,bool automatic) {
  using std::size_t;
  if (!rows || cap<2 || cap>32 || !nc || !nv || !na || na>16 || planned<1)
    return {0,planned,0};
  // Widen before multiplication. Including impossible sizes in an estimate
  // must never turn an over-budget state into a cheap one by wraparound.
  const long double c=nc,a=na,v=nv,aa=a*a,aaa=aa*a,cv=c*v;
  const auto triples=[&](long double n,size_t m) {
    return std::max(7*n*aaa+n*a,2*a*n*n*(1+(m-1)/16)+a*n);
  };
  const long double pairs=std::max(2*aa*std::max(v*v,c*c),4*aa*cv);
  const long double scratch=std::max({cv*cv+2*cv,pairs,triples(v,nc),triples(c,nv)});
  // Match the factor bindings in Residual::Storage, including seven phi.
  const long double factors=c+v+2*(c+v)*a+cv+2*aa+
      12*aa*aa+6*aa*aa+2*aaa*aaa+4*a*aaa+(4*aa+2*a+2*aaa);
  const long double reduced=static_cast<long double>(rows)*(2*cap+6)+factors+scratch+cv*cv;
  // Lambda source orthogonalization precedes the solve. Its two full
  // seven-sector vectors and largest transform share the same allowance.
  const long double source=2*(aa*(v*v+c*c)+a*cv*(v+c)+2*aa*cv+aaa*(c+v))+aaa*aaa;
  const long double bytes=sizeof(double)*std::max(reduced,source);
  const size_t max=std::numeric_limits<size_t>::max();
  const size_t worker=bytes>=max ? max : static_cast<size_t>(bytes);
  const int teams=automatic ? std::max(1,int(std::min<size_t>(planned,room/worker))) : planned;
  // The one-team path already adapts capacity using live measurements.
  return {worker,teams,teams>1 ? std::max<size_t>(1,room/teams) : 0};
}

} } }

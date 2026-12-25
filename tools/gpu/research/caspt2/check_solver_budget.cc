// SPDX-License-Identifier: GPL-3.0-or-later
// c++ -O2 -std=c++17 -I. tools/gpu/research/caspt2/check_solver_budget.cc -o check_solver_budget
#include <src/smith/caspt2/solver_budget.h>
#include <src/util/cuda/resources.h>
#include <iostream>
#include <stdexcept>

int main() {
  using bagel::SMITH::CASPT2::plan_solver_budget;
  using std::size_t;
  auto check=[](bool ok) {
    if (!ok) throw std::runtime_error("invalid device phase plan");
  };
  const size_t gib=size_t(1)<<30;
  using bagel::SMITH::CASPT2::energy_host_bytes;
  using bagel::SMITH::CASPT2::resident_metric_ok;
  check(resident_metric_ok(1.) && resident_metric_ok(1.e8));
  check(!resident_metric_ok(1.e8+1.) && !resident_metric_ok(std::numeric_limits<double>::infinity()));
  check(!resident_metric_ok(std::numeric_limits<double>::quiet_NaN()));
  check(energy_host_bytes(57,10,685,3)>110*gib);
  check(energy_host_bytes(42,16,242,5)<32*gib);
  check(energy_host_bytes(27,14,201,3)<8*gib);
  check(energy_host_bytes(54,12,380,3)<48*gib);
  const auto pool=bagel::gpu::MemoryBudget{23*gib,24*gib};
  const auto room=pool.remaining(.8,gib);
  check(room==size_t(.8*24*gib)-gib);
  check(pool.remaining(.8,gib,gib)==0);
  check(pool.remaining(.8,gib,3*gib)==2*gib);
  auto plan=[](int cap,size_t room,bool automatic=true) {
    return plan_solver_budget(28137480,cap,27,14,201,3,room,automatic);
  };
  const auto t=plan(10,room),l=plan(16,room);
  check(t.worker>6*gib && t.worker<7*gib && l.worker>8*gib && l.worker<9*gib);
  check(t.teams==3 && l.teams==2 && t.share==room/3 && l.share==room/2);
  check(plan(10,2*t.worker).teams==2 && plan(10,2*t.worker-1).teams==1);
  check(plan(10,0).teams==1 && plan(10,0).share==0);
  check(plan(10,1,false).teams==3 && plan(10,1,false).share==1);
  check(plan(10,7*gib,false).share==7*gib/3);
  // No correlated closed orbitals: the two live sectors share a single
  // triples workspace. Zero nc must still charge the teams and subspace.
  const size_t a=4,v=91,rows=a*a*v*(v+a);
  auto active=[&](size_t free) { return plan_solver_budget(rows,10,0,a,v,3,free,true); };
  const auto pair=active(room);
  check(pair.worker>26*rows*sizeof(double) && pair.worker<27*rows*sizeof(double));
  check(pair.teams==3 && active(2*pair.worker).teams==2 && active(2*pair.worker-1).teams==1);
  // With one retained row in each active metric, no full Schur source
  // should impose a device memory floor on the compact solve.
  const size_t compact_rows=v*(v+1);
  const auto compact=plan_solver_budget(compact_rows,10,0,a,v,3,room,true);
  check(pair.worker-compact.worker==26*(rows-compact_rows)*sizeof(double));
  const size_t max=std::numeric_limits<size_t>::max();
  check(energy_host_bytes(max,16,max,5)==max);
  check(plan_solver_budget(max,32,max,16,max,3,room,true).worker==max);
  check(plan_solver_budget(1,2,1,1,1,1,room,true).share==0);
  std::cout<<"T worker="<<t.worker<<" teams="<<t.teams
           <<" lambda worker="<<l.worker<<" teams="<<l.teams<<" available="<<room<<'\n';
}

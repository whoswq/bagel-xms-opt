// SPDX-License-Identifier: GPL-3.0-or-later
// Single-process CPU comparison. The callback borrows BAGEL matrices only
// while this function holds the reference, h, and eri alive.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <src/global.h>
#include <src/wfn/get_energy.h>
#include <src/ci/fci/dvec.h>
#include <src/df/df.h>
#include <src/smith/smith.h>

using namespace bagel;
using Clock=std::chrono::steady_clock;
using Consumer=int (*)(int,int,int,int,int,int,int,double,double,double,
                       const double*,const double*,const double*,const double*);

static double seconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double>(end-start).count();
}

// Run exactly once in a new process. A null callback selects SMITH.
extern "C" int run_sa2_replay(const char* path, Consumer callback, int factors, int count) try {
  if (count<1 || count>100) throw std::runtime_error("unexpected repetition count");
  const auto begin=Clock::now();
#ifndef DYALL_BATCH
  static_variables();
#endif
  const auto ready=Clock::now();
  const auto job=std::make_shared<PTree>(std::string(path))->get_child("bagel");
  if (job->size()!=4) throw std::runtime_error("expected four input blocks");
  auto it=job->begin();
  auto read=[&](const char* expected) {
    auto node=*it++;
    if (node->get<std::string>("title","")!=expected) throw std::runtime_error(expected);
    return node;
  };
  const auto mol=read("molecule");
  const auto hf=read("hf");
  const auto cas=read("casscf");
  const auto smith=read("smith");
  const auto geom=std::make_shared<const Geometry>(mol);
  const auto molecule=Clock::now();
  const auto ref0=std::get<1>(get_energy("hf",hf,geom,nullptr));
  const auto rhf=Clock::now();
  const auto ref=std::get<1>(get_energy("casscf",cas,geom,ref0));
  const auto casscf=Clock::now();
  if (!ref || ref->nstate()!=2 || !ref->coeff() || !geom->df())
    throw std::runtime_error("expected a real SA2 DF reference");
  const double a=ref->energy(0), b=ref->energy(1);
  auto start=casscf;
  for (int rep=0; rep<count; ++rep) {
    if (rep) start=Clock::now();
    double transform=0., ci=0.;
    if (callback) {
      const auto c=ref->coeff();
      const int n=c->mdim();
      if (n>64) throw std::runtime_error("dense MO transform limited to 64 orbitals");
      const auto t=Clock::now();
      Matrix h(*c % Hcore(geom) * *c);
      const auto q=geom->df()->compute_half_transform(c)->compute_second_transform(c)->apply_J();
      const int nq=factors?q->naux():0;
      if (factors && (nq<=0 || q->block().size()!=1 || q->block(0)->asize()!=q->naux() ||
                      q->block(0)->b1size()!=c->mdim() || q->block(0)->b2size()!=c->mdim()))
        throw std::runtime_error("one local block of DF factors required");
      const auto eri=factors?nullptr:q->form_4index(q,1.);
      const auto two=factors?q->block(0)->data():eri->data();
      const auto done=Clock::now();
      transform=seconds(t,done);
      const auto roots=ref->civectors();
      if (!roots || roots->ij()!=2) throw std::runtime_error("missing two CI vectors");
      const auto det=roots->det();
      const auto r0=roots->data(0),r1=roots->data(1);
      ci=seconds(done,Clock::now());
      if (callback(n,ref->nclosed(),ref->nact(),det->nelea(),det->neleb(),r0->size(),nq,
                   geom->nuclear_repulsion(),a,b,h.data(),two,r0->data(),r1->data()))
        throw std::runtime_error("NEVPT2 callback failed");
    } else {
      auto method=std::make_shared<Smith>(smith,geom,ref);
      method->compute();
    }
    const auto stop=Clock::now();
    std::cout << "BRIDGE_TIMES " << std::defaultfloat << std::setprecision(17)
              << seconds(begin,ready) << ' ' << seconds(ready,molecule) << ' '
              << seconds(molecule,rhf) << ' ' << seconds(rhf,casscf) << ' '
              << seconds(start,stop) << ' ' << seconds(ready,stop) << ' '
              << transform << ' ' << ci << ' ' << a << ' ' << b << std::endl;
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr << "BRIDGE_ERROR " << ex.what() << std::endl;
  return 1;
}

extern "C" int run_sa2(const char* path, Consumer callback, int factors) {
  return run_sa2_replay(path,callback,factors,1);
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Both energy solvers start at the same archived CASSCF reference.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <src/global.h>
#include <src/ci/fci/dvec.h>
#include <src/df/df.h>
#include <src/smith/smith.h>
#include <src/util/archive.h>

using namespace bagel;
using Clock = std::chrono::steady_clock;
using Consumer = int (*)(int,int,int,int,int,int,int,int,double,const double*,
                         const double*,const double*,const double* const*);

// The callback borrows all data just for the duration of a single call.
extern "C" int replay(const char* stem, const char* config, int samples, Consumer consume) try {
  if (samples < 1 || samples > 100 || !consume) throw std::invalid_argument("bad replay settings");
  static_variables();
  std::shared_ptr<Reference> ref;
  IArchive archive(stem);
  archive >> ref;
  if (!ref || !ref->coeff() || !ref->geom()->df() || !ref->ciwfn())
    throw std::runtime_error("real DF reference with CI required");
  const auto geom = ref->geom();
  const auto job = std::make_shared<const PTree>(std::string(config))->get_child("smith");
  const int m = ref->nstate();
  const auto energies = ref->energy();
  for (int trial=0; trial<=samples; ++trial) {
    for (int slot=0; slot<2; ++slot) {
      const bool pt = (trial+slot)%2;
      std::cout << "BEGIN_REPLAY " << trial << ' ' << (pt ? "dyall" : "xms") << std::endl;
      const auto t = Clock::now();
      double transform = 0.;
      if (pt) {
        const auto c = ref->coeff();
        const int n = c->mdim();
        Matrix h(*c % Hcore(geom) * *c);
        const auto q = geom->df()->compute_half_transform(c)->compute_second_transform(c)->apply_J();
        transform = std::chrono::duration<double>(Clock::now()-t).count();
        if (q->block().size()!=1 || q->block(0)->asize()!=q->naux() ||
            q->block(0)->b1size()!=n || q->block(0)->b2size()!=n)
          throw std::runtime_error("one local DF block required");
        const auto roots = ref->civectors();
        if (!roots || roots->ij()!=m) throw std::runtime_error("CI roots missing");
        const auto det = roots->det();
        std::vector<const double*> columns;
        for (int r=0; r<m; ++r) columns.push_back(roots->data(r)->data());
        if (consume(n,ref->nclosed(),ref->nact(),det->nelea(),det->neleb(),
                    roots->data(0)->size(),q->naux(),m,geom->nuclear_repulsion(),
                    energies.data(),h.data(),q->block(0)->data(),columns.data()))
          throw std::runtime_error("Dyall solve failed");
      } else {
        auto solver = std::make_shared<Smith>(job,geom,ref);
        solver->compute();
      }
      const double wall = std::chrono::duration<double>(Clock::now()-t).count();
      std::cout << "END_REPLAY " << std::defaultfloat << std::setprecision(17)
                << wall << ' ' << transform << std::endl;
    }
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr << "REPLAY_ERROR " << ex.what() << std::endl;
  return 1;
}

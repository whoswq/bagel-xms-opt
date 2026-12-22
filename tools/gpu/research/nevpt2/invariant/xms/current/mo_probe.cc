// SPDX-License-Identifier: GPL-3.0-or-later
// Time exactly the one- and two-electron transforms in ../xms_probe.cc.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <src/global.h>
#include <src/wfn/reference.h>
#include <src/util/archive.h>
#include <src/df/df.h>

using namespace bagel;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: mo_probe ARCHIVE_STEM WARM_SAMPLES");
  const int nrep = std::stoi(argv[2]);
  if (nrep<1 || nrep>999) throw std::invalid_argument("invalid repeat count");
  static_variables();
  std::vector<double> times;
  double first = 0.;
  for (int i=0; i<=nrep; ++i) {
    std::shared_ptr<Reference> ref;
    IArchive archive(argv[1]);
    archive >> ref;
    if (!ref || !ref->coeff() || !ref->geom()->df() || ref->nstate()!=2)
      throw std::runtime_error("expected an SA2 DF reference");
    const auto geom=ref->geom();
    const auto c=ref->coeff();
    const int n=c->mdim();
    if (n>64) throw std::runtime_error("dense export limited to 64 orbitals");
    const auto start=Clock::now();
    Matrix h(*c % Hcore(geom) * *c);
    auto q=geom->df()->compute_half_transform(c)->compute_second_transform(c)->apply_J();
    auto eri=q->form_4index(q,1.0);
    const double dt=std::chrono::duration<double>(Clock::now()-start).count();
    if (dt<=0. || !std::isfinite(*h.data()+*eri->data()))
      throw std::runtime_error("invalid transform");
    if (i) times.push_back(dt); else first=dt;
    std::cout << "MO_SAMPLE sample=" << i << std::setprecision(17) << std::defaultfloat
              << " seconds=" << dt << " n=" << n << " h00=" << *h.data()
              << " eri0000=" << *eri->data() << std::endl;
  }
  std::sort(times.begin(),times.end());
  std::cout << "MO_RESULT archive=" << argv[1] << " first_s=" << std::setprecision(17)
            << std::defaultfloat << first << " warm_median_s="
            << .5*(times[nrep/2]+times[(nrep-1)/2]) << " samples=" << nrep << std::endl;
  return 0;
} catch (const std::exception& ex) {
  std::cerr << "MO_ERROR " << ex.what() << std::endl;
  return 1;
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Single-process, small-space check. Rebuild the archive's MO integrals or
// time the Smith constructor and compute path used by get_energy().
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <src/global.h>
#include <src/smith/smith.h>
#include <src/smith/caspt2/CASPT2.h>
#include <src/util/archive.h>
#include <src/df/df.h>

using namespace bagel;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: xms_probe ARCHIVE_STEM [export|SMITH_JSON]");
  static_variables();
  std::shared_ptr<Reference> ref;
  IArchive archive(argv[1]);
  archive >> ref;
  if (!ref || !ref->coeff() || !ref->geom()->df() || ref->nstate() != 2)
    throw std::runtime_error("expected a two-state real DF reference");
  const auto geom = ref->geom();
  if (std::string(argv[2]) == "export") {
    const auto c = ref->coeff();
    const int n = c->mdim();
    if (n > 64) throw std::runtime_error("dense export limited to 64 orbitals");
    const auto begin = Clock::now();
    Matrix h(*c % Hcore(geom) * *c);
    auto q = geom->df()->compute_half_transform(c)->compute_second_transform(c)->apply_J();
    auto eri = q->form_4index(q, 1.0);
    const double elapsed = std::chrono::duration<double>(Clock::now()-begin).count();
    std::ofstream file("mo.bin", std::ios::binary);
    file.write(reinterpret_cast<const char*>(h.data()), sizeof(double)*h.size());
    file.write(reinterpret_cast<const char*>(eri->data()), sizeof(double)*eri->size());
    file.close();
    if (!file) throw std::runtime_error("failed to write mo.bin");
    std::cout << "MO_EXPORT " << std::defaultfloat << std::setprecision(17)
              << n << ' ' << ref->nclosed() << ' ' << ref->nact() << ' ' << geom->nuclear_repulsion()
              << ' ' << elapsed;
    for (double e : ref->energy()) std::cout << ' ' << e;
    std::cout << std::endl;
  } else {
    auto job = std::make_shared<const PTree>(std::string(argv[2]))->get_child("smith");
    const auto begin = Clock::now();
    auto method = std::make_shared<Smith>(job, geom, ref);
    method->compute();
    const double elapsed = std::chrono::duration<double>(Clock::now()-begin).count();
    // msrot() maps back to the original CASSCF gauge. For two states the
    // off-diagonal can be recovered from the gap without subtracting totals.
    const auto algo = std::dynamic_pointer_cast<const SMITH::CASPT2::CASPT2>(method->algo());
    if (!algo) throw std::runtime_error("XMS-CASPT2 required");
    const auto u = algo->msrot();
    const double h01 = (algo->energy(0) - algo->energy(1))*u->element(0,0)*u->element(1,0);
    std::cout << "XMS_TIME " << std::defaultfloat << std::setprecision(17) << elapsed
              << ' ' << algo->energy(0) << ' ' << h01 << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}

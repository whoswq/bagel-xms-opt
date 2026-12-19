// SPDX-License-Identifier: GPL-3.0-or-later
// Run BAGEL's existing single-rank CPU packed DF path on a CPU RHF fixture.
#include <src/global.h>
#include <src/scf/hf/rhf.h>
#include <src/casopt/context.h>
#include <src/casopt/df_store.h>

using namespace bagel;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  static_variables();
  auto keys = PTree(std::string(argv[1])).get_child("bagel");
  auto it = keys->begin();
  auto mol = *it;
  auto hf = std::make_shared<PTree>(**(++it));
  if (mol->get_child_optional("gpu") || hf->get<std::string>("title") != "hf")
    throw std::runtime_error("Use the CPU DF-RHF fixture");
  auto geom = std::make_shared<Geometry>(mol);
  auto df = geom->df();
  if (mpi__->size() != 1 || !df || df->block().size() != 1)
    throw std::runtime_error("Packed CPU reference needs single-rank DF");
  casopt::PackedWhitenedDF packed;
  packed.build(*df, casopt::active_config().df_pair_tile);
  casopt::ScopedPackedDFGuard guard(&packed);
  std::cout << "  CPU PackedWhitenedDF n=" << packed.n << " aux=" << packed.q << std::endl;
  RHF engine(hf, geom);
  engine.compute();
}

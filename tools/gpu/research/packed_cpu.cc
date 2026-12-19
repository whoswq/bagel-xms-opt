// SPDX-License-Identifier: GPL-3.0-or-later
// Run BAGEL's existing single-rank CPU packed DF path on a CPU RHF fixture.
#include <src/global.h>
#include <src/scf/hf/rhf.h>
#include <src/casopt/context.h>
#include <src/casopt/df_store.h>
#include <fstream>

using namespace bagel;

// Optional input for check_metric.cu. Skip all three-center integrals.
namespace {
struct MetricSample : DFDist {
  MetricSample(const Geometry& g, const char* raw, const char* inverse) : DFDist(g.nbasis(), g.naux()) {
    std::vector<std::shared_ptr<const Shell>> shells;
    for (const auto& atom : g.aux_atoms())
      shells.insert(shells.end(), atom->shells().begin(), atom->shells().end());
    compute_2index(shells, g.overlap_thresh(), false);
    auto write = [&](const char* path) {
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(data2_->data()), sizeof(double)*data2_->size());
      out.close();
      if (!out) throw std::runtime_error("Cannot write metric sample");
    };
    write(raw);
    data2_->inverse_half(g.overlap_thresh());
    write(inverse);
    std::cout << "CPU metric n=" << g.naux() << " cutoff=" << std::scientific << g.overlap_thresh() << std::endl;
  }
};
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) return 2;
  static_variables();
  auto keys = PTree(std::string(argv[1])).get_child("bagel");
  auto it = keys->begin();
  auto mol = *it;
  auto hf = std::make_shared<PTree>(**(++it));
  if (mol->get_child_optional("gpu") || hf->get<std::string>("title") != "hf")
    throw std::runtime_error("Use the CPU DF-RHF fixture");
  if (argc == 4) {
    if (mpi__->size() != 1) throw std::runtime_error("Metric export requires one rank");
    Geometry g(mol, Geometry::DFSetup::Defer, 0);
    MetricSample sample(g, argv[2], argv[3]);
    return 0;
  }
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

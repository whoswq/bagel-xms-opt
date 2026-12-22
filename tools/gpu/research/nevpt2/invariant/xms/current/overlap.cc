// SPDX-License-Identifier: GPL-3.0-or-later
// Exact cross-geometry MO overlaps without AO ordering conversions.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <src/global.h>
#include <src/wfn/reference.h>
#include <src/integral/os/overlapbatch.h>
#include <src/mat1e/mixedbasis.h>
#include <src/util/archive.h>

using namespace bagel;

std::shared_ptr<Reference> read_reference(const std::string& stem) {
  std::shared_ptr<Reference> out;
  IArchive archive(stem);
  archive >> out;
  if (!out || !out->coeff()) throw std::runtime_error("missing real reference");
  return out;
}

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: overlap CENTER_STEM POINT_STEM");
  static_variables();
  const auto left = read_reference(argv[1]);
  const auto right = read_reference(argv[2]);
  // The second geometry is the row space of MixedBasis.
  MixedBasis<OverlapBatch> ao(right->geom(), left->geom());
  Matrix s(*left->coeff() % ao * *right->coeff());
  std::ofstream file("cross.bin", std::ios::binary);
  file.write(reinterpret_cast<const char*>(s.data()), sizeof(double)*s.size());
  file.close();
  if (!file) throw std::runtime_error("overlap write failed");
  std::cout << "MO_OVERLAP " << s.ndim() << ' ' << s.mdim() << std::endl;
  return 0;
} catch (const std::exception& ex) {
  std::cerr << ex.what() << std::endl;
  return 1;
}

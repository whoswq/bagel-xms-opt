// SPDX-License-Identifier: GPL-3.0-or-later
// Print full-precision CASSCF roots when the preparation log rounds them.
#include <iomanip>
#include <iostream>
#include <memory>
#include <src/global.h>
#include <src/wfn/reference.h>
#include <src/util/archive.h>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: archive_roots ARCHIVE_STEM\n";
    return 2;
  }
  bagel::static_variables();
  std::shared_ptr<bagel::Reference> ref;
  bagel::IArchive archive(argv[1]);
  archive >> ref;
  if (!ref || ref->nstate() == 0) return 1;
  std::cout << "ARCHIVE_ROOTS" << std::defaultfloat << std::setprecision(17);
  for (double energy : ref->energy()) std::cout << ' ' << energy;
  std::cout << std::endl;
}

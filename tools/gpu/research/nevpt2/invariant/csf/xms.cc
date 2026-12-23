// SPDX-License-Identifier: GPL-3.0-or-later
// Time only the stock SMITH comparator, using the same CASSCF run.
#include <chrono>
#include <iomanip>
#include <iostream>
#include <src/global.h>
#include <src/smith/smith.h>
#include <src/util/archive.h>

extern "C" int native_xms(const char* stem, const char* config) try {
#ifdef COMPILE_SMITH
  using namespace bagel;
  static_variables();
  std::shared_ptr<Reference> reference;
  IArchive archive(stem);
  archive >> reference;
  if (!reference || !reference->geom() || !reference->geom()->df())
    throw std::runtime_error("missing DF reference for XMS");
  const auto job = std::make_shared<const PTree>(std::string(config))->get_child("smith");
  const auto start = std::chrono::steady_clock::now();
  {
    auto solver = std::make_shared<Smith>(job, reference->geom(), reference);
    solver->compute();
  }
  const auto end = std::chrono::steady_clock::now();
  std::cout << "XMS_POST_SECONDS " << std::defaultfloat << std::setprecision(17)
            << std::chrono::duration<double>(end-start).count() << std::endl;
  return 0;
#else
  throw std::runtime_error("XMS comparison requires a SMITH-enabled build");
#endif
} catch (const std::exception& ex) {
  std::cerr << "CSF_XMS_ERROR " << ex.what() << std::endl;
  return 1;
}

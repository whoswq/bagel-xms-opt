// SPDX-License-Identifier: GPL-3.0-or-later
// Time the same SMITH entry point as ../xms_probe.cc. Each repetition starts
// from a fresh deserialization. Only the process and external libraries persist.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <cuda_runtime_api.h>
#include <src/global.h>
#include <src/smith/smith.h>
#include <src/smith/caspt2/CASPT2.h>
#include <src/util/archive.h>

using namespace bagel;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) try {
  if (argc != 6) throw std::runtime_error("usage: probe ARCHIVE_STEM JOB_JSON COUNT E0 E1");
  const int count = std::stoi(argv[3]);
  const double e0 = std::stod(argv[4]), e1 = std::stod(argv[5]);
  if (count < 1 || count > 1000 || !std::isfinite(e0+e1) || !(e0 < e1))
    throw std::invalid_argument("invalid repetition count or state energies");
  static_variables();
  for (int i=0; i<count; ++i) {
    std::shared_ptr<Reference> ref;
    IArchive archive(argv[1]);
    archive >> ref;
    if (!ref || !ref->coeff() || !ref->geom()->df() || ref->nstate()!=2)
      throw std::runtime_error("expected an SA2 DF reference");
    const auto job = std::make_shared<const PTree>(std::string(argv[2]))->get_child("smith");
    const bool gpu = job->get<bool>("smith_opt.gpu_df",false)
                  || job->get<bool>("smith_opt.gpu_subspace",false)
                  || job->get<bool>("smith_opt.gpu_rdm",false);
    std::cout << "XMS_BEGIN sample=" << i << " gpu_requested=" << gpu << std::endl;
    const auto start = Clock::now();
    auto solver = std::make_shared<Smith>(job,ref->geom(),ref);
    solver->compute();
    if (gpu) {
      const auto status = cudaDeviceSynchronize();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
    const auto algo = std::dynamic_pointer_cast<const SMITH::CASPT2::CASPT2>(solver->algo());
    if (!algo) throw std::runtime_error("expected an XMS-CASPT2 result");
    const double a=algo->energy(0), b=algo->energy(1);
    if (gpu && i==0) {
      int n=0;
      if (cudaGetDeviceCount(&n)!=cudaSuccess || n!=1) throw std::runtime_error("one visible GPU required");
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop,0)!=cudaSuccess) throw std::runtime_error("GPU query failed");
      std::cout << "XMS_DEVICE visible=" << n << " sm=" << prop.major << prop.minor << " name=" << prop.name << std::endl;
    }
    const double error=std::max({std::abs(a-e0), std::abs(b-e1), std::abs((b-a)-(e1-e0))});
    std::cout << "XMS_RESULT sample=" << i << std::defaultfloat << std::setprecision(17)
              << " seconds=" << seconds << " E0=" << a << " E1=" << b << " gap=" << b-a
              << " max_abs_Eh=" << error << std::endl;
    if (!std::isfinite(a+b) || error>1.e-9) throw std::runtime_error("XMS spectrum check failed");
  }
  return 0;
} catch (const std::exception& ex) {
  std::cerr << "XMS_ERROR " << ex.what() << std::endl;
  return 1;
}

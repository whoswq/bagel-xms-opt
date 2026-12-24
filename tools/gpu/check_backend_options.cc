// SPDX-License-Identifier: GPL-3.0-or-later
// CPU-only dispatch and threshold tests. No CUDA device or input files needed.
#include <bagel_config.h>
#include <src/grad/cpcasscf.h>
#include <src/grad/gradinfo.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/smith_opt_config.h>
#include <sstream>
#include <stdexcept>

namespace {
using namespace bagel;
std::shared_ptr<const PTree> input(const char* json) {
  std::stringstream stream(json);
  return std::make_shared<const PTree>(stream);
}
void require(bool result) {
  if (!result) throw std::runtime_error("unexpected backend configuration");
}
template<class F>
void reject(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid backend configuration was accepted");
}
}

int main() {
  using namespace bagel;
  using gpu::Caspt2Device;
  using smith_opt::parse_config;
  require(!parse_config(input("{}")).enabled);
  require(!parse_config(input(R"({"smith_opt":{"enabled":false,"gpu_df":true}})")).gpu_df);
  auto options=parse_config(input(R"({"casscf_opt":{"gpu":{"device":1}},"smith":{"smith_opt":{
      "device":2,"gpu_rdm":true,"gpu_subspace":true,"gpu_residual":true,
      "reuse_df":true}}})"));
  require(options.gpu_device==2 && options.gpu_rdm && options.gpu_subspace);
  require(options.iteration_moduli==14);
  require(options.gpu_residual && options.gpu_df && options.ozaki==1 && options.ozaki_moduli==20);
  {
    Caspt2Device selected(options.gpu_device,options.gpu_residual,options.gpu_df,
                          options.ozaki,options.ozaki_moduli);
    {
      Caspt2Device adjoint(options.gpu_device,options.gpu_residual);
      require(Caspt2Device::residual() && !Caspt2Device::df() && !Caspt2Device::ozaki());
    }
    require(Caspt2Device::current()==2 && Caspt2Device::df() && Caspt2Device::ozaki()==1);
    require(Caspt2Device::moduli()==20);
  }
  require(!Caspt2Device::residual() && !Caspt2Device::df() && Caspt2Device::moduli()==18);
  auto accurate=parse_config(input(R"({"smith_opt":{
      "precision":"accurate","gpu_df":true,"gpu_subspace":true,"gpu_residual":true}})"));
  require(accurate.gpu_df && accurate.ozaki==1 && accurate.ozaki_moduli==20 && accurate.iteration_moduli==18);
  auto strict=parse_config(input(R"({"casscf_opt":{"gpu":{"device":3}},"smith_opt":{
      "precision":"fp64","gpu_df":true,"gpu_subspace":true,"gpu_residual":true}})"));
  require(strict.gpu_device==3 && strict.gpu_df && !strict.ozaki && !strict.ozaki_moduli && !strict.iteration_moduli);
  for (const char* bad : {R"({"smith_opt":{"gpu_residual":true}})",
                          R"({"smith_opt":{"precision":"fast","iteration_moduli":14}})",
                          R"({"smith_opt":{"precision":"fp64","ozaki":"off"}})",
                          R"({"smith_opt":{"gpu_device_mib":"many"}})",
                          R"({"smith_opt":{"device":-1}})",
                          R"({"smith_opt":{"precision":"half"}})"})
    reject([&] { parse_config(input(bad)); });
  require(z_threshold(input(R"({"thresh":1e-6})"))==ZBatchTarget().thresh);
  require(z_threshold(input(R"({"thresh":1e-6,"zthresh":1e-10})"))==1.e-10);
  reject([] { z_threshold(input(R"({"zthresh":0})")); });
  reject([] { z_threshold(input(R"({"zthresh":"bad"})")); });
  GradInfo single(std::make_shared<GradInfo>(), 0);
  single.validate_targets("force", 1);
  GradInfo().validate_targets("nacme", 2);
  GradInfo().validate_targets("dgrad", 2);
  reject([] { GradInfo().validate_targets("nacme", 1); });
  reject([] { GradInfo(input(R"({"target":-1})")).validate_targets("force", 2); });
  reject([] { GradInfo(input(R"({"target":2})")).validate_targets("force", 2); });
  reject([] { GradInfo(input(R"({"target2":0})")).validate_targets("nacme", 2); });
  reject([&] { single.validate_targets("nacme", 2); });
  reject([&] { single.validate_targets("typo", 2); });
}

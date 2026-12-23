// SPDX-License-Identifier: GPL-3.0-or-later
// Compile with the SMITH CUDA build's CXXFLAGS, CPPFLAGS, libraries and
// -I$build -I$repo -L$build/src/.libs -lbagel. Run under the GPU lock
// with CUDA_VISIBLE_DEVICES set to one card. Add --large for a larger grid.
#include <bagel_config.h>
#if !defined(BAGEL_CUDA) || !defined(COMPILE_SMITH)
#error "check_density requires a CUDA build with SMITH"
#endif
#include <src/global.h>
#include <src/smith/caspt2/fast_density_deci.h>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace bagel;
using namespace bagel::SMITH;

namespace {
void check(int closed, int active, int virt, int tile, int active_tile,
           double mix, size_t expected, size_t cap_mib=0) {
  smith_opt::SmithOptConfig cfg;
  cfg.enabled=cfg.local_rma=cfg.gpu_subspace=cfg.caspt2_iter_profile=true;
  cfg.gpu_device_mib=cap_mib;
  smith_opt::ScopedSmithOptGuard options(cfg);
  const IndexRange c(closed,tile);
  const IndexRange x(active,active_tile,c.nblock(),closed);
  const IndexRange v(virt,tile,c.nblock()+x.nblock(),closed+active);
  IndexRange cx=c, xv=x;
  cx.merge(x);
  xv.merge(v);
  IndexRange all=cx;
  all.merge(v);

  // Independent, nonsymmetric entries expose index swaps in both the T
  // and lambda paths. Include every tile, even for split active ranges.
  using Tensor=Tensor_<double>;
  Tensor t({cx,xv,cx,xv},false,{},true), l({cx,xv,cx,xv},false,{},true);
  Tensor r0({},false,{},true), r1({x,x},false,{},true);
  Tensor r2({x,x,x,x},false,{},true), r3({x,x,x,x,x,x},false,{},true);
  Tensor density({all,all},false,{},true);
  std::mt19937 rng(closed+7*active+47*virt);
  std::uniform_real_distribution<double> sample(-.016,.016);
  for (auto* obj : {&t,&l,&r0,&r1,&r2,&r3}) {
    auto& w=obj->storage_window();
    RMAWindow<double>::visit_local({&w},{&w},[&](size_t n, const auto&, const auto& dst) {
      for (size_t i=0;i<n;++i) dst[0][i]=sample(rng);
    });
  }
  auto evaluate=[&](bool device) {
    gpu::Caspt2Device scope(0,device);
    RDM<3> weight(active);
    size_t products=0;
    MSCASPT2::fast_dd::eval_density2_direct4_fast(density,true,&weight,&r0,&r1,&r2,&r3,
                                                 t,l,mix,&t,c,x,v,&products);
    if (products!=(device ? expected : 0))
      throw std::runtime_error("unexpected density path, product count "+std::to_string(products));
    const auto& w=density.storage_window();
    const auto* data=w.local_data();
    return std::vector<double>(data,data+w.localsize());
  };
  const auto reference=evaluate(false);
  const auto result=evaluate(true);
  double error=0.,scale=0.;
  for (size_t i=0;i<result.size();++i) {
    if (!std::isfinite(result[i]) || !std::isfinite(reference[i]))
      throw std::runtime_error("nonfinite density");
    error=std::max(error,std::abs(result[i]-reference[i]));
    scale=std::max(scale,std::abs(reference[i]));
  }
  std::cout << "density C=" << closed << " A=" << active << " V=" << virt
            << " products=" << expected << " elements=" << result.size()
            << " max_abs=" << error << " scale=" << scale << std::endl;
  if (!(error<=1.e-12*std::max(1.,scale))) throw std::runtime_error("density mismatch");
}
} // namespace

int main(int argc,char** argv) try {
  if (argc>2 || (argc==2 && std::string(argv[1])!="--large"))
    throw std::invalid_argument("usage: check_density [--large]");
  static_variables();
  if (mpi__->size()!=1) throw std::runtime_error("check_density requires one process");
  check(17,3,62,13,2,-.3,56);
  check(32,5,32,12,5,0.,56);
  check(11,4,101,28,3,.17,56);
  check(17,1,62,13,1,.55,56);
  check(54,6,19,17,4,.55,8);
  check(21,4,49,17,4,.04,0,1);
  check(10,3,40,11,2,.1,0);
  if (argc==2) check(29,10,203,24,10,.1,56);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}

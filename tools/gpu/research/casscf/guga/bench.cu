// SPDX-License-Identifier: GPL-3.0-or-later
// Fixed-input diagnosis of implicit GUGA Hc kernels.
#include "paths.h"
#include <cub/device/device_scan.cuh>
#include <src/multi/casscf/cuda/ci/plan.h>
#define BAGEL_CI_DIAGNOSTICS
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <src/util/cuda/runtime.cuh>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <random>
#include <type_traits>
#include <numeric>

namespace bagel { namespace gpu {
inline CiTuning ci_tuning() { return {}; }
#include <src/multi/casscf/cuda/ci/sigma.cuh>
#include "graph.cuh"
#include "index_trial.cuh"
#include "live.cuh"
#include "probe.cuh"
#include <src/multi/casscf/cuda/ci/gram.cuh>
#include "split.cuh"
} }
#define GUGA_FIXED_GRAM
#include "oz_gram.cuh"
using namespace bagel::gpu;

#include "compare.cuh"

void compare_rdm(cublasHandle_t blas,GugaSigma& op,const double* c,int count) {
  const int n=op.n,m=op.rows,p=n*n,stride=p*m;
  Buffer<> one(p*count),gram(p*p*count),two(p*p*count);
  auto finish=[&] {
    ci_rdm::assemble<<<dim3((p*p+127)/128,count),128>>>(n,gram.p,one.p,two.p);
    check(cudaGetLastError());
  };
  CasCiGram old;
  SplitRdm split;
  int device=0;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&old.hardware.sm,cudaDevAttrMultiProcessorCount,device));
  split.left.hardware=split.right.hardware=old.hardware;
  auto apply=[&](bool use_split) {
    if (!use_split) {
      double* a=op.panels.p;
      op.ordered(count,c,a);
      const double alpha=1.,zero=0.;
      check(cublasDgemmStridedBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,p,1,m,&alpha,
          a,m,stride,c,m,m,&zero,one.p,p,p,count));
      old.apply(blas,p,p,m,a,stride,a,stride,gram.p,count);
    } else split.apply(blas,op,count,c,one.p,gram.p);
    finish();
  };
  apply(false);
  const auto d1=host(one),g=host(gram),d2=host(two);
  auto compare=[&](const char* name,const vector<double>& ref,const Buffer<>& dst) {
    auto y=host(dst);
    const int size=y.size()/count;
    for (int s=0;s<count;++s) {
      Norm diff;
      for (int j=s*size;j<(s+1)*size;++j) diff.add(ref[j],y[j]);
      std::printf("rdm_check route=0 name=%s root=%d rel=%.12g\n",name,s,diff.error());
    }
  };
  apply(true);
  compare("one",d1,one); compare("gram",g,gram); compare("two",d2,two);
  // Time the split against the original in both orders. Keep allocations
  // and one-time method selection outside the timed regions.
  const int repeat=std::clamp(50000/m,1,20);
  for (int j=0;j<8;++j) {
    auto test=[&](bool use_split) {
      const double ms=event_ms([&]{apply(use_split);},repeat);
      std::printf("rdm_ms roots=%d route=0 sample=%d repeat=%d choice=%d value=%.9g\n",
                  count,j,repeat,use_split ? 0 : -1,ms);
    };
    test(j%2); test(!(j%2));
  }
}

void compare_fast(cublasHandle_t blas,GugaSigma& op,const double* c,const double* h,const double* v,
                  int ne,int pass) {
  const int m=op.rows;
  FastSigma fast;
  plan::CiPlan cfg{};
  cfg.device.fp64=1.;
  fast.setup_graph(op.n,ne,m,op.capacity,op.graph.links.count,2*size_t(op.rp)*sizeof(double),cfg);
  if (!fast.off_pairs) throw runtime_error("Compact trial unavailable");
  fast.occupation.resize(2*op.rp);
  fast.sparse.tiled=true;
  fast.integrals(h,v);
  Buffer<> a(3*m),b(3*m);
  auto check_all=[&](int count,const char* name) {
    auto ref=host(a),test=host(b);
    for (int s=0;s<count;++s) {
      Norm err;
      for (int j=s*m;j<(s+1)*m;++j) err.add(ref[j],test[j]);
      std::printf("check variant=%s pass=%d roots=%d root=%d rel=%.12g\n",
                  name,pass,count,s,err.error());
    }
  };
  op.diagonal(a.p); fast.diagonal(b.p); check_all(1,"diag");
  for (int count:{1,2,3}) {
    for (bool compact:{true,false}) {
      op.apply(blas,count,c,a.p,compact);
      fast.apply(blas,count,c,b.p,compact);
      check_all(count,compact ? "fast" : "fast_full");
    }
    if (pass) continue;
    const int repeat=std::clamp(250000/m,1,80);
    for (int j=0;j<9;++j) {
      auto measure=[&](auto& method,const char* name) {
        auto apply=[&]{method.apply(blas,count,c,b.p,true);};
        apply();
        const double ms=event_ms(apply,repeat);
        std::printf("ms roots=%d sample=%d repeat=%d name=%s value=%.9g\n",
                    count,j,repeat,name,ms);
      };
      if (j%2) {measure(fast,"fast"); measure(op,"control");}
      else {measure(op,"control"); measure(fast,"fast");}
    }
  }
}

int main(int argc,char** argv) {
  if (argc!=2) throw runtime_error("Usage: bench TABLE.bgcsf");
  std::ifstream file(argv[1],std::ios::binary);
  const auto hdr=read<uint64_t>(file,7);
  if (std::memcmp(hdr.data(),"BGCSF01\n",8) || hdr[1]<2 || hdr[1]>12 ||
      hdr[2]!=hdr[3] || hdr[2]>6 || hdr[2]>hdr[1] || !hdr[5] || hdr[5]>(1<<18) ||
      !hdr[6] || hdr[6]>INT_MAX) throw runtime_error("Unsupported table");
  const int n=hdr[1],ne=2*hdr[2],m=hdr[5],nnz=hdr[6],p=n*(n+1)/2;
  Blas blas;
  check(cublasCreate(&blas.h));
  GugaSigma op;
  IndexTrial index;
  LiveTrial live;
  constexpr int batch=3;
  const double graph_ms=setup_ms([&] { op.setup_graph(n,ne,m,batch,nnz,0,plan::CiPlan{}); });
  op.off_pairs=p-n;
  op.occupation.resize(2*op.rp);
  op.sparse.tiled=true;
  const int rp=op.rp,off=op.off_pairs;
  const auto& g=op.graph;
  const double index_ms=setup_ms([&]{ index.setup(op); });
  const double live_ms=setup_ms([&]{ live.setup(op); });
  size_t terms=0,padded=0;
  for (int l:host(live.lengths)) {
    terms+=l*l;
    padded+=l*((l+live.width-1)/live.width*live.width);
  }
  std::printf("setup n=%d m=%d p=%d graph_ms=%g index_ms=%g live_ms=%g dense=%zu live=%zu padded=%zu protocol=full_gram\n",
              n,m,p,graph_ms,index_ms,live_ms,size_t(m)*off*off,terms,padded);
  std::mt19937 gen(4711);
  std::uniform_real_distribution<double> dist(-1.,1.);
  vector<double> h(p),v(p*p),c(m*batch);
  Buffer<> input,first(m*batch),second(m*batch);
  for (int pass=0;pass<2;++pass) {
    for (double& x:h) x=dist(gen);
    for (int i=0;i<p;++i) for (int j=0;j<=i;++j) v[i*p+j]=v[j*p+i]=dist(gen);
    if (pass) for (double& x:v) x=dist(gen); // catch transposition shortcuts
    for (double& x:c) x=dist(gen)/std::sqrt(double(m));
    input.upload(c);
    op.integrals(h.data(),v.data());
    auto trial=[&]<int Count>() {
      const int blocks=(m*Count+127)/128;
      const double* in=Count==1 ? input.p : op.trials.p;
      auto pack=[&] {
        if constexpr (Count>1)
          ci_sigma::pack_trials<<<dim3((m+255)/256,Count),256>>>(m,Count,input.p,op.trials.p);
      };
      auto project=[&] {
        constexpr int width=ci_sigma::Batch<Count>::width;
        guga::project_batch<Count><<<(rp*width+255)/256,256>>>(rp,g.off.p,g.links.p,g.lut.p,in,op.b());
      };
      auto gather=[&] {
        guga::gather<Count><<<(m+3)/4,128>>>(m,rp,g.ptr.p,g.index.p,g.pair.p,g.lut.p,op.w(),second.p);
      };
      auto dot=[&] {
        ci_sigma::occupied_dot<<<blocks,128>>>(m,Count,p,op.b(),op.occupation.p+rp,op.w());
      };
      auto multiply=[&] {
        if (off%11==0)
          ci_sigma::occupied_multiply<11><<<dim3(blocks,off/11),128>>>(
              m,Count,p,off,op.b(),in,op.v.p,op.occupation.p,op.w());
        else
          ci_sigma::occupied_multiply<8><<<dim3(blocks,(off+7)/8),128>>>(
              m,Count,p,off,op.b(),in,op.v.p,op.occupation.p,op.w());
      };
      auto base=[&] { op.apply(blas.h,Count,input.p,first.p,true); };
      auto heads=[&] { index.prepare<Count>(op,in); };
      auto linear=[&] { index.reduce<Count>(op,second.p); };
      auto short_product=[&] { live.multiply(op,Count,in); };
      auto indexed=[&] { pack(); heads(); op.occupied(Count,in); linear(); };
      auto sparse=[&] { pack(); project(); short_product(); dot(); gather(); };
      base();
      const auto ref=host(first);
      auto compare=[&](const char* label) {
        const auto y=host(second);
        for (int s=0;s<Count;++s) {
          Norm err;
          for (int j=s*m;j<(s+1)*m;++j) err.add(ref[j],y[j]);
          std::printf("check variant=%s pass=%d roots=%d root=%d rel=%.12g\n",
                      label,pass,Count,s,err.error());
        }
      };
      indexed(); compare("index");
      check(cudaMemset(op.w(),0xff,(rp+m)*Count*sizeof(double)));
      sparse(); compare("live");
      op.apply(blas.h,Count,input.p,second.p,false);
      compare("full");
      if (pass) return;
      base();
      const int repeat=std::clamp(250000/m,1,80);
      for (int sample=0;sample<9;++sample) {
        auto measure=[&](const char* name,auto fn) {
          fn();
          const double time=event_ms(fn,repeat);
          std::printf("ms roots=%d sample=%d repeat=%d name=%s value=%.9g\n",
                      Count,sample,repeat,name,time);
        };
        if (sample%2) {
          measure("heads",heads); measure("project",project);
          measure("live_mul",short_product); measure("mul",multiply);
          measure("dot",dot); measure("linear",linear); measure("gather",gather);
          measure("live",sparse); measure("index",indexed); measure("base",base);
        } else {
          measure("project",project); measure("heads",heads);
          measure("mul",multiply); measure("live_mul",short_product);
          measure("dot",dot); measure("gather",gather); measure("linear",linear);
          measure("base",base); measure("index",indexed); measure("live",sparse);
        }
      }
    };
    trial.template operator()<1>();
    trial.template operator()<3>();
    compare_fast(blas.h,op,input.p,h.data(),v.data(),ne,pass);
    if (!pass) compare_rdm(blas.h,op,input.p,batch);
#ifdef BAGEL_GEMMUL8
    if (!pass) {
      op.ordered(1,input.p,op.panels.p);
      oz_gram(blas.h,m,n*n,op.panels.p);
    }
#endif
  }
  check(cudaDeviceSynchronize());
  std::puts("completed");
}

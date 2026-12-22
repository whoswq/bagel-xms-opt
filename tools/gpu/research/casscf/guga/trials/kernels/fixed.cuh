// SPDX-License-Identifier: GPL-3.0-or-later
// Fixed-vector tests of fused and grouped GUGA kernels.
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
#ifdef GUGA_GROUP
#include "trials/kernels/group.cuh"
#else
#include "trials/kernels/fused.cuh"
#endif
} }
using namespace bagel::gpu;

#include "compare.cuh"

int main(int argc,char** argv) {
  if (argc!=2) throw runtime_error("Usage: fixed TABLE.bgcsf");
  std::ifstream file(argv[1],std::ios::binary);
  const auto hdr=read<uint64_t>(file,7);
  if (std::memcmp(hdr.data(),"BGCSF01\n",8) || hdr[1]<2 || hdr[1]>12 ||
      hdr[2]!=hdr[3] || hdr[2]>6 || hdr[2]>hdr[1] || !hdr[5] || hdr[5]>(1<<18) ||
      !hdr[6] || hdr[6]>(1<<25)) throw runtime_error("Unsupported CSF table dimensions");
  const int n=hdr[1],ne=2*hdr[2],m=hdr[5],edges=hdr[6],p=n*(n+1)/2;
  constexpr int batch=5;
  Blas blas;
  check(cublasCreate(&blas.h));
#ifdef GUGA_GROUP
  GroupSigma op;
#else
  FusedSigma op;
#endif
  plan::CiPlan cfg{};
  cfg.device.fp64=1.;
  op.setup_graph(n,ne,m,batch,edges,2*size_t(m)*p*sizeof(double),cfg);
  if (!op.off_pairs) throw runtime_error("Compact trial unavailable");
  op.occupation.resize(2*op.rp);
  op.sparse.tiled=true;
  Buffer<> input,result(m*batch);
  vector<double> h(p),v(p*p),c(m*batch);
  std::mt19937 gen(4711);
  std::uniform_real_distribution<double> dist(-1.,1.);
  const int repeat=std::clamp(250000/m,1,80);
#ifdef GUGA_GROUP
  const char* names[]={"split","w6","w5","group8","group6","group5"};
#else
  const char* names[]={"split","fused"};
#endif
  constexpr int cases=sizeof(names)/sizeof(*names);
  for (int pass=0;pass<2;++pass) {
    for (double& x:h) x=dist(gen);
    for (int i=0;i<p;++i) for (int j=0;j<=i;++j) v[i*p+j]=v[j*p+i]=dist(gen);
    if (pass) for (double& x:v) x=dist(gen);
    for (double& x:c) x=dist(gen)/std::sqrt(double(m));
    input.upload(c);
    op.integrals(h.data(),v.data());
    for (int count:{1,2,3,5}) {
      auto mode=[&](int k) {
#ifdef GUGA_GROUP
        const int widths[]={8,6,5};
        op.policy.sort=(k>=3);
        op.policy.width=widths[k%3];
#else
        op.policy.fused=(k==1);
#endif
      };
      mode(0);
      op.apply(blas.h,count,input.p,result.p,false);
      const auto ref=host(result);
      auto run=[&]{ op.apply(blas.h,count,input.p,result.p,true); };
      for (int k=0;k<cases;++k) {
        mode(k);
        check(cudaMemset(op.panels.p,0xff,op.panels.count*sizeof(double)));
        check(cudaMemset(result.p,0xff,count*m*sizeof(double)));
        run();
        const auto y=host(result);
        for (int s=0;s<count;++s) {
          Norm err;
          for (int j=s*m;j<(s+1)*m;++j) err.add(ref[j],y[j]);
          std::printf("check pass=%d roots=%d variant=%s root=%d rel=%.12g\n",
                      pass,count,names[k],s,err.error());
        }
      }
      if (pass) continue;
      for (int j=0;j<8;++j) {
        for (int i=0;i<cases;++i) {
          const int k=(j%2) ? cases-1-i : i;
          mode(k);
          run();
          std::printf("ms roots=%d sample=%d name=%s value=%.9g\n",
                      count,j,names[k],event_ms(run,repeat));
        }
      }
    }
  }
  check(cudaDeviceSynchronize());
  std::puts("completed");
}

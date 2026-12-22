// SPDX-License-Identifier: GPL-3.0-or-later
// Exercise the linked production factory on a table that fits both GPU
// layouts. Only this fixed-vector check varies the available memory.
#include <src/ci/fci/csf_sigma.h>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/schur.h>
#include <cuda_runtime_api.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace bagel::gpu;

static void require(bool ok,const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

int main(int argc,char** argv) {
  require(argc==2,"Usage: check_dispatch TABLE.bgcsf");
  std::ifstream file(argv[1],std::ios::binary);
  uint64_t header[7];
  require(bool(file.read(reinterpret_cast<char*>(header),sizeof(header))),"Missing table header");
  const auto table=bagel::csf_rdm4::load(argv[1],header[1],header[2],header[3],header[4]);
  const auto op=bagel::csf_sigma::cached_operator(table);
  const auto view=[](const bagel::csf_rdm4::CSR& x) {
    return CiCsr{x.offsets.data(),x.columns.data(),x.values.data(),x.values.size()};
  };
  constexpr int roots=3;
  const int n=table->norb(),rows=table->ncsf(),d=table->ndet(),p=n*n;
  const auto ex=view(table->excitations()),u=view(table->transform()),t=view(table->expansion());
  const size_t need=plan::streamed_bytes(n,rows,d,roots,ex.nnz,u.nnz,t.nnz);
  const auto make=[&](size_t bytes,CiCsr csr) {
    size_t free,total;
    require(cudaMemGetInfo(&free,&total)==cudaSuccess && bytes<free,"Insufficient free GPU memory");
    return make_cas_ci(n,rows,d,roots,bytes ? double(bytes)/free : .95,
                       op->offsets32(),op->columns(),op->values(),csr,u,t,plan::CiPlan{});
  };
  require(need && !make(need/2,ex),"Expected host fallback");
  std::vector<double> corrupt(ex.values,ex.values+ex.nnz);
  corrupt.back()+=.01;
  require(!make(need+1024,{ex.offsets,ex.columns,corrupt.data(),ex.nnz}),"Accepted incompatible graph");
  std::mt19937 gen(371);
  std::normal_distribution<double> dist(0.,1./std::sqrt(double(rows)));
  std::vector<double> c(size_t(rows)*roots);
  for (double& x:c) x=dist(gen);
  const auto contract=[&](size_t bytes) {
    auto ci=make(bytes,ex);
    require(bool(ci),"Expected a GPU layout");
    const double weight[roots]={.2,.3,.5};
    if (bytes) {
      const double energy[roots]={-2.,-1.,0.};
      require(!ci->schur().begin(rows,roots,n,1,c.data(),energy,weight,2,1.e-10,1.e-6),
              "Streamed Schur must decline");
    }
    std::array<std::vector<double>,2> rdm{std::vector<double>(p*(roots+1)),
                                         std::vector<double>(p*p*(roots+1))};
    double *one[roots+1],*two[roots+1];
    for (int i=0;i<=roots;++i) {
      one[i]=rdm[0].data()+i*p;
      two[i]=rdm[1].data()+i*p*p;
    }
    ci->rdm(c.data(),weight,one,two,one[roots],two[roots]);
    return rdm;
  };
  const auto streamed=contract(need+1024),batched=contract(0);
  for (int k=0;k<2;++k) for (int s=0;s<=roots;++s) {
    const int length=k ? p*p : p;
    double a=0.,b=0.,e=0.;
    for (int i=s*length;i<(s+1)*length;++i) {
      const double x=streamed[k][i],y=batched[k][i];
      a=std::hypot(a,x);
      b=std::hypot(b,y);
      e=std::hypot(e,x-y);
    }
    const double error=e/std::max({1.,a,b});
    std::printf("rank=%d column=%d normalized_error=%.12g\n",k+1,s,error);
    require(std::isfinite(error) && error<=1.e-11,"RDM mismatch");
  }
}

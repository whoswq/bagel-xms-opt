// SPDX-License-Identifier: GPL-3.0-or-later
// Reference: host BGCSF01 projections and reductions, one native FP64
// cuBLAS contraction. The streamed candidate uses the graph and strip kernels.
#include "paths.h"
#include <cub/device/device_scan.cuh>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/multi/casscf/cuda/ci/plan.h>
#include <src/multi/casscf/cuda/ci/tuning.h>
#include <src/util/cuda/runtime.cuh>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
namespace bagel { namespace gpu {
#include <src/multi/casscf/cuda/ci/sigma.cuh>
#include <src/multi/casscf/cuda/ci/wide.cuh>
} }
using namespace bagel::gpu;

template<class T> vector<T> read(std::ifstream& in,size_t count) {
  vector<T> data(count);
  if (!in.read(reinterpret_cast<char*>(data.data()),sizeof(T)*count))
    throw runtime_error("Truncated BGCSF01");
  return data;
}

double relative(const double* ref,const double* gpu,int n) {
  double x=0.,y=0.,err=0.;
  for (int i=0;i<n;++i) {
    const double d=ref[i]-gpu[i];
    x+=ref[i]*ref[i]; y+=gpu[i]*gpu[i]; err+=d*d;
  }
  if (!std::isfinite(x+y+err) || err>1.e-24*std::max(x,y))
    throw runtime_error("Full-vector relative error exceeds tolerance");
  return err ? std::sqrt(err/std::max(x,y)) : 0.;
}

int main(int argc,char** argv) {
  if (argc!=2) throw runtime_error("Usage: check TABLE.bgcsf");
  std::ifstream in(argv[1],std::ios::binary);
  const auto hdr=read<uint64_t>(in,7);
  if (std::memcmp(hdr.data(),"BGCSF01\n",8) || hdr[1]<2 || hdr[1]>14 ||
      hdr[2]!=hdr[3] || hdr[2]>7 || hdr[2]>hdr[1] || !hdr[5] || hdr[5]>(1u<<22) ||
      !hdr[6] || hdr[6]>INT_MAX) throw runtime_error("Unsupported BGCSF01");
  const int m=hdr[5],n=hdr[1],p=n*(n+1)/2,nnz=hdr[6];
  const auto u=read<uint64_t>(in,m+1);
  in.seekg(u.back()*12,std::ios::cur);
  const auto offset=read<uint64_t>(in,size_t(n)*n*m+1);
  const auto col=read<unsigned>(in,nnz);
  auto val=read<double>(in,nnz);
  if (offset.front() || offset.back()!=hdr[6] || !std::is_sorted(offset.begin(),offset.end()) ||
      *std::max_element(col.begin(),col.end())>=unsigned(m)) throw runtime_error("Invalid reference CSR");
  auto contract=[&](int a,int r,const double* x) {
    const int row=a*m+r;
    double y=0.;
    for (size_t j=offset[row];j<offset[row+1];++j) y+=val[j]*x[col[j]];
    return y;
  };
  Blas blas;
  check(cublasCreate(&blas.h));
  WideSigma op;
  if (!op.setup_graph(n,2*hdr[2],m,3,nnz)) throw runtime_error("Invalid streamed graph");
  const CiCsr ex{offset.data(),col.data(),val.data(),size_t(nnz)};
  if (!op.matches(ex)) throw runtime_error("Reference table rejected");
  const double saved=val.front();
  val.front()=std::numeric_limits<double>::quiet_NaN();
  if (op.matches(ex)) throw runtime_error("Invalid generator accepted");
  val.front()=saved;
  op.occupation.resize(op.cache_cells());
  op.sparse.tiled=true;
  std::mt19937 gen(4711);
  std::uniform_real_distribution<double> dist(-1.,1.);
  vector<double> h(p),v(p*p),c(3*m),ref(m),diag(m),test(m),b(size_t(m)*p),w(b.size());
  Buffer<> input,out(3*m);
  for (double& x:h) x=dist(gen);
  for (int j=0;j<p;++j) for (int i=0;i<=j;++i) v[i+p*j]=v[j+p*i]=dist(gen);
  for (double& x:c) x=dist(gen)/std::sqrt(double(m));
  input.upload(c);
  op.integrals(h.data(),v.data());
  op.ordered(1,input.p,op.panels.p);
  double order=0.;
  for (int a=0;a<n*n;++a) {
    check(cudaMemcpy(test.data(),op.panels.p+size_t(a)*m,m*sizeof(double),cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static)
    for (int i=0;i<m;++i) ref[i]=contract(a,i,c.data());
    order=std::max(order,relative(ref.data(),test.data(),m));
  }
  std::printf("ordered=%d worst=%.12g\n",n*n,order);
  // Each off-diagonal pair changes a distinct spatial occupation. For
  // diagonal pairs every occupied generator maps back to the same CSF.
  #pragma omp parallel for schedule(static)
  for (int t=0;t<(m+255)/256;++t) {
    const int start=t*256,end=std::min(m,start+256);
    for (int j=0;j<n;++j) for (int i=0;i<=j;++i) {
      const int a=i+j*(j+1)/2;
      for (int r=start;r<end;++r) {
        auto square=[&](int e) {
          const int row=e*m+r;
          double sq=0.;
          for (size_t k=offset[row];k<offset[row+1];++k) sq+=val[k]*val[k];
          return sq;
        };
        auto occupation=[&](int k) {
          const int row=k*(n+1)*m+r;
          return offset[row]==offset[row+1] ? 0. : val[offset[row]];
        };
        if (i==j) {
          const double x=occupation(i);
          diag[r]+=x*h[a];
          for (int k=0;k<n;++k) diag[r]+=.5*x*occupation(k)*v[a*p+k*(k+3)/2];
        } else diag[r]+=.5*(square(i+j*n)+square(j+i*n))*v[a*(p+1)];
      }
    }
  }
  op.diagonal(out.p);
  out.download(test.data(),m);
  std::printf("diagonal=%.12g\n",relative(diag.data(),test.data(),m));
  // Reuse the candidate panels as scratch only between independent calls.
  vector<double> result(3*m);
  for (int s=0;s<3;++s) {
    const double* x=c.data()+s*m;
    #pragma omp parallel for schedule(dynamic)
    for (int a=0;a<p;++a) {
      const int j=int(std::sqrt(.25+2*a)-.5),i=a-j*(j+1)/2;
      for (int r=0;r<m;++r)
        b[r+a*m]=contract(i+j*n,r,x)+(i==j ? 0. : contract(j+i*n,r,x));
    }
    const double half=.5,zero=0.;
    check(cudaMemcpy(op.b(),b.data(),b.size()*sizeof(double),cudaMemcpyHostToDevice));
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,m,p,p,&half,
                      op.b(),m,op.v.p,p,&zero,op.w(),m));
    check(cudaMemcpy(w.data(),op.w(),w.size()*sizeof(double),cudaMemcpyDeviceToHost));
    #pragma omp parallel for schedule(static)
    for (int t=0;t<(m+255)/256;++t) {
      for (int j=0;j<n;++j) for (int i=0;i<=j;++i) {
        const int a=i+j*(j+1)/2;
        const auto* y=w.data()+a*m;
        for (int r=t*256;r<std::min(m,t*256+256);++r)
          result[s*m+r]+=h[a]*b[r+a*m]+contract(i+j*n,r,y)+(i==j ? 0. : contract(j+i*n,r,y));
      }
    }
  }
  vector<double> y(3*m);
  for (bool compact:{false,true}) {
    op.apply(blas.h,3,input.p,out.p,compact);
    out.download(y.data(),3*m);
    for (int s=0;s<3;++s)
      std::printf("compact=%d state=%d relative=%.12g\n",int(compact),s,
                  relative(result.data()+s*m,y.data()+s*m,m));
  }
  std::printf("passed checks=%d failed=0 abs_fallback=0\n",n*n+7);
}

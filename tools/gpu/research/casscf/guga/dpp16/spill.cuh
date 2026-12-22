// SPDX-License-Identifier: GPL-3.0-or-later
// Research path. Orthogonalization, projected solve and rotations stay on
// the GPU. Cold columns are immutable until restart. Retain a resident prefix
// and two additional blocks (incoming trials and host transfer staging).
#pragma once
#include <sys/resource.h>
#include <fstream>
#include <memory>
#include <cstdlib>
#include <string>

namespace cold {
using namespace bagel::gpu;

struct Storage {
  double* ptr=nullptr;
  bool pinned=false;
  Storage(size_t count,bool try_pin) {
    if (!count) return;
    struct rlimit lim{};
    if (try_pin && getrlimit(RLIMIT_MEMLOCK,&lim)==0 && count*sizeof(double)<lim.rlim_cur) {
      const auto rc=cudaMallocHost(&ptr,count*sizeof(double));
      if (rc==cudaSuccess) pinned=true;
      else if (rc==cudaErrorMemoryAllocation) cudaGetLastError();
      else check(rc);
    }
    if (!pinned) ptr=new double[count];
  }
  Storage(const Storage&)=delete;
  ~Storage() { if (pinned) cudaFreeHost(ptr); else delete[] ptr; }
};

template<class Apply>
void solve(ci_dav::State& d,cublasHandle_t blas,int n,int roots,int capacity,int resident,
           size_t ndet,Apply apply,int limit,vector<double>& host,vector<double>& energy,
           double& rms,double& audit,int& iterations,size_t& actions,double tol=1.e-10) {
  using namespace ci_dav;
  const int keep=resident-2*roots;
  if (roots>qr_limit || keep<2*roots || capacity<=resident || capacity>4096)
    throw runtime_error("Invalid streamed Davidson shape");
  const size_t col=size_t(n),stride=col*sizeof(double),storage=(capacity-keep)*col;
  Storage saved(storage,true),hsaved(storage,false);
  std::printf("host_capacity=%d resident=%d kept=%d saved_bytes=%zu pinned=%d\n",
              capacity,resident,keep,2*storage*8,int(saved.pinned));
  State::require(cusolverDnCreate(&d.solver));
  d.basis.resize(col*resident); d.images.resize(col*resident);
  d.vectors.resize(col*roots); d.products.resize(col*roots);
  d.projected.resize(capacity*capacity); d.rotation.resize(capacity*capacity);
  d.temp.resize(capacity*capacity); d.values.resize(capacity);
  d.rms.resize(roots); d.inv_norm.resize(roots); d.active.resize(roots); d.status.resize(1);
  d.panel.resize(size_t(capacity)*roots*2*State::max_splits);
  d.resident_warps=32*d.hardware.sm;
  d.basis.upload(host);
  auto* stage=d.basis.p+size_t(keep+roots)*n;
  auto* hstage=d.images.p+size_t(keep+roots)*n;
  size_t h2d=0,d2h=0;
  const double one=1.,zero=0.;
  for (int old=0,count=roots;iterations<limit;) {
    const int size=old+count,first=std::min(keep,old);
    auto* q=d.basis.p+col*first;
    auto* hq=d.images.p+col*first;
    const auto visit=[&](bool need_h,auto fn) {
      if (first) fn(0,first,d.basis.p,d.images.p);
      for (int i=keep;i<old;i+=roots) {
        const int width=std::min(roots,old-i);
        const size_t pos=col*(i-keep),bytes=width*stride;
        check(cudaMemcpyAsync(stage,saved.ptr+pos,bytes,cudaMemcpyHostToDevice));
        if (need_h) check(cudaMemcpyAsync(hstage,hsaved.ptr+pos,bytes,cudaMemcpyHostToDevice));
        h2d+=bytes*(need_h ? 2 : 1);
        fn(i,width,stage,hstage);
      }
    };
    for (int pass=0;pass<2;++pass) {
      visit(false,[&](int,int width,double* u,double*) {
        d.split_gram(n,width,count,u,q,d.temp.p);
        panel_rotate<true><<<dim3((n+63)/64,(count+3)/4),64>>>(u,nullptr,d.temp.p,q,nullptr,n,width,count);
      });
      d.split_gram(n,count,count,q,q,d.temp.p);
      factor_block<<<1,32>>>(d.temp.p,count,d.status.p,!old && !pass);
      solve_block<<<(n+255)/256,256>>>(q,d.temp.p,n,count);
    }
    check(cudaGetLastError());
    apply(q,hq,count,true);
    actions+=count;
    auto project=[&](int i,int width,double* u,double*) {
      d.split_gram(n,width,count,u,hq,d.rotation.p);
      check(cudaMemcpy2DAsync(d.temp.p+i,size*8,d.rotation.p,width*8,width*8,count,cudaMemcpyDeviceToDevice));
    };
    visit(false,project);
    project(old,count,q,hq);
    extend_projection<<<(size*size+255)/256,256>>>(d.temp.p,d.projected.p,d.rotation.p,capacity,size,old);
    d.diagonalize(d.rotation.p,size);
    auto combine=[&](int i,int width,double* u,double* hu) {
      const double* beta=i ? &one : &zero;
      check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,roots,width,&one,
                        u,n,d.rotation.p+i,size,beta,d.vectors.p,n));
      check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,roots,width,&one,
                        hu,n,d.rotation.p+i,size,beta,d.products.p,n));
    };
    visit(true,combine);
    combine(old,count,q,hq);
    d.correct(d.vectors.p,d.products.p,d.products.p,n,roots,ndet,tol);
    auto status=d.read_status();
    ++iterations;
    if (!status.rank || status.active<0) throw runtime_error("Rank loss or nonfinite residual");
    if (!status.active) {
      const auto start=Clock::now();
      apply(d.vectors.p,d.products.p,roots);
      residuals<<<roots,256>>>(d.vectors.p,d.products.p,d.values.p,nullptr,n,double(ndet),d.rms.p,nullptr,nullptr);
      select_trials<<<1,1>>>(roots,tol,d.rms.p,nullptr,d.active.p,d.status.p);
      status=d.read_status();
      audit=std::chrono::duration<double>(Clock::now()-start).count();
      if (status.active) throw runtime_error("Streamed Davidson failed FP64 residual audit");
      rms=status.max_rms;
      d.vectors.download(host.data(),size_t(roots)*n);
      d.values.download(energy.data(),roots);
      std::printf("host_h2d=%zu host_d2h=%zu\n",h2d,d2h);
      return;
    }
    count=status.active;
    const bool collapse=size+count>capacity;
    if (collapse) {
      check(cudaMemcpyAsync(d.basis.p,d.vectors.p,roots*stride,cudaMemcpyDeviceToDevice));
      ++d.restarts;
    } else if (size>keep) {
      const size_t start=std::max(keep,old),bytes=(size-start)*stride,pos=(start-keep)*col;
      check(cudaMemcpy(saved.ptr+pos,q+(start-old)*col,bytes,cudaMemcpyDeviceToHost));
      check(cudaMemcpy(hsaved.ptr+pos,hq+(start-old)*col,bytes,cudaMemcpyDeviceToHost));
      d2h+=2*bytes;
    }
    const int next=collapse ? roots : std::min(keep,size);
    append<<<dim3((n+255)/256,count),256>>>(d.basis.p+col*next,d.products.p,d.inv_norm.p,d.active.p,n);
    old=collapse ? 0 : size;
    if (collapse) count+=roots;
  }
  throw runtime_error("Streamed Davidson exhausted iteration budget");
}
} // namespace cold

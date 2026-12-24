// SPDX-License-Identifier: GPL-3.0-or-later
// Scheduled FP64 Davidson. Keep Q and HQ prefixes of different lengths.
// The output vectors are scratch up to the Ritz rotation.
#pragma once
#include "schedule.h"
#include "storage.cuh"
#include <cstdio>
namespace cold {
using namespace bagel::gpu;

inline size_t pin_limit(bool probe_limits=true) {
  struct rlimit limit{};
  if (getrlimit(RLIMIT_MEMLOCK,&limit)) return 0;
  const size_t limit_bytes=remaining(limit.rlim_cur,8<<20);
  return probe_limits ? std::min(setting("GUGA_PIN_BYTES",SIZE_MAX),limit_bytes) : limit_bytes;
}

template<class Op>
Rates calibrate(Op& op,cublasHandle_t blas,const double* initial,size_t host_free,bool probe_limits=true) {
  const size_t bytes=std::min({size_t(32)<<20,host_free/16,size_t(op.m)*8});
  Buffer<> x(op.m),y(op.m);
  const auto pin=pin_limit(probe_limits);
  auto bench=[&](bool pinned) {
    Storage ram(bytes/8,pinned);
    std::fill_n(ram.ptr,bytes/8,1.);
    auto measure=[&](bool up) {
      double sample[5];
      for (int j=-1;j<5;++j) {
        auto start=Clock::now();
        if (up) check(cudaMemcpy(x.p,ram.ptr,bytes,cudaMemcpyHostToDevice));
        else check(cudaMemcpy(ram.ptr,x.p,bytes,cudaMemcpyDeviceToHost));
        check(cudaDeviceSynchronize());
        if (j>=0) sample[j]=std::chrono::duration<double>(Clock::now()-start).count();
      }
      std::sort(sample,sample+5);
      return bytes/sample[2];
    };
    return std::make_pair(measure(true),measure(false));
  };
  auto page=bench(false),pinned=pin>=bytes ? bench(true) : page;
  x.upload(initial,op.m);
  const int tiles=std::min(6,(op.m+op.tile-1)/op.tile);
  op.apply(blas,x.p,y.p,false,1);
  check(cudaDeviceSynchronize());
  const auto start=Clock::now();
  op.apply(blas,x.p,y.p,false,tiles);
  check(cudaDeviceSynchronize());
  const double hc=std::chrono::duration<double>(Clock::now()-start).count()
                 *op.m/std::min(op.m,tiles*op.tile);
  const double up=probe_limits ? setting("GUGA_H2D_BPS",SIZE_MAX) : SIZE_MAX;
  const double down=probe_limits ? setting("GUGA_D2H_BPS",SIZE_MAX) : SIZE_MAX;
  std::printf("link_bytes=%zu up=%.0f down=%.0f pinned_up=%.0f pinned_down=%.0f hc_estimate_s=%.6f pin_limit=%zu\n",
              bytes,page.first,page.second,pinned.first,pinned.second,hc,pin);
  return {std::min(up,page.first),std::min(down,page.second),
          std::min(up,pinned.first),std::min(down,pinned.second),hc,pin};
}

struct Prefetch {
  cudaStream_t stream{};
  cudaEvent_t ready{};
  Prefetch() {
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
  }
  ~Prefetch() { cudaEventDestroy(ready); cudaStreamDestroy(stream); }
  void start(double* dst,const double* src,size_t bytes) {
    check(cudaEventRecord(ready));
    check(cudaStreamWaitEvent(stream,ready));
    check(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,stream));
  }
};

template<class Apply>
void streamed(ci_dav::State& d,cublasHandle_t blas,int n,int roots,Layout layout,
              size_t ndet,Apply apply,int limit,vector<double>& host,vector<double>& energy,
              double& rms,double& audit,int& iterations,size_t& actions,bool mixed=false,double tol=1.e-10,
              bool resident_guess=false,bool reuse_tail=setting("GUGA_REUSE_TAIL",0)!=0,
              size_t passes=setting("GUGA_TRIAL_PASSES",1)) {
  using namespace ci_dav;
  const int capacity=layout.capacity,kq=layout.q,kh=layout.h;
  if (roots>qr_limit || std::min(kq,kh)<roots || capacity>4096 ||
      std::max(kq,kh)>capacity-roots) throw runtime_error("Invalid adaptive layout");
  const size_t col=n,stride=col*8;
  Storage saved((capacity-kq)*col,layout.pin_q),hsaved((capacity-kh)*col,layout.pin_h);
  Buffer<> staging(roots*col);
  double* stage=staging.p;
  Prefetch transfer;
  std::printf("stream capacity=%d keep_q=%d keep_h=%d saved_bytes=%zu pin_q=%d pin_h=%d\n",
              capacity,kq,kh,(2*capacity-kq-kh)*stride,int(saved.pinned),int(hsaved.pinned));
  State::require(cusolverDnCreate(&d.solver));
  d.basis.resize(col*(kq+roots)); d.images.resize(col*(kh+roots));
  d.vectors.resize(col*roots); d.products.resize(col*roots);
  d.projected.resize(capacity*capacity); d.rotation.resize(capacity*capacity);
  d.temp.resize(capacity*capacity); d.values.resize(capacity);
  d.rms.resize(roots); d.inv_norm.resize(roots); d.active.resize(roots); d.status.resize(1);
  d.panel.resize(size_t(capacity)*roots*2*State::max_splits);
  d.resident_warps=32*d.hardware.sm;
  if (resident_guess) check(cudaMemcpyAsync(d.basis.p,d.vectors.p,roots*stride,cudaMemcpyDeviceToDevice));
  else d.basis.upload(host);
  size_t h2d=0,d2h=0,prefetched=0,hits=0;
  size_t tail_hits=0;
  int carried=0;
  bool dirty=false;
  int approximate=0;
  if (passes!=1 && passes!=2) throw runtime_error("Invalid trial pass count");
  const bool use_ritz_hq=passes==2;
  if (mixed) std::printf("trial_passes=%zu use_ritz_hq=%d\n",passes,int(use_ritz_hq));
  int refinements=0;
  bool fine_search=false;
  const double one=1.,zero=0.;
  for (int old=0,count=roots;iterations<limit;) {
    const int size=old+count,q0=std::min(kq,old),h0=std::min(kh,old);
    auto* q=d.basis.p+col*q0;
    auto* hq=d.images.p+col*h0;
    const int a=std::min(roots,old-q0),b=std::min(roots,old-q0-a),tail=q0+a+b;
    auto fetch=[&](double* dst,const double* src,int width) {
      check(cudaMemcpyAsync(dst,src,width*stride,cudaMemcpyHostToDevice));
      h2d+=stride*width;
    };
    // Before apply(), the entire next HQ slot is idle. It already holds
    // the last carried spilled columns of Q, right-aligned. Copy any that
    // belong to the two output panels before filling the remaining slot.
    auto cached_output=[&](double* dst,int i,int width) {
      const int kept=std::max(0,i+width-std::max(i,old-carried));
      if (width>kept) fetch(dst,saved.ptr+col*(i-kq),width-kept);
      if (kept) check(cudaMemcpyAsync(dst+col*(width-kept),
          hq+col*(roots-old+i+width-kept),kept*stride,cudaMemcpyDeviceToDevice));
    };
    if (a) cached_output(d.products.p,q0,a);
    if (b) cached_output(d.vectors.p,q0+a,b);
    hits+=3*(a+b)*stride;
    // Cache the suffix of the remaining Q in HQ for both Gram-Schmidt
    // passes. If count shrank, unused slots after the new q and Hq can
    // also retain the head and suffix through projection and rotation.
    const int suffix=reuse_tail ? std::min(roots,old-tail) : 0;
    const int head=reuse_tail ? std::min(roots-count,old-tail-suffix) : 0;
    const int survive=std::min(roots-count,suffix);
    if (suffix>carried)
      fetch(hq+col*(roots-suffix),saved.ptr+col*(old-suffix-kq),suffix-carried);
    if (head) fetch(q+col*count,saved.ptr+col*(tail-kq),head);
    tail_hits+=stride*(carried+suffix+2*survive+3*head);
    carried=0; // No spill survives a restart or a precision change.
    const int first=tail+head;
    const int prefetch_width=saved.pinned ? std::min(roots-head,old-survive-first) : 0;
    auto spill_panel=[&](int i,int width,int keep,bool prefetched) {
      const int end=i+width,last=old-keep;
      if (i>=last) return hq+col*(roots-old+i);
      // Assemble partial hits in the original panel, preserving both
      // reduction order and GEMM shapes for every count and layout.
      const int begin=std::max(first,i);
      if (begin>i) check(cudaMemcpyAsync(stage,q+col*count,(begin-i)*stride,cudaMemcpyDeviceToDevice));
      if (!prefetched && begin<std::min(end,last))
        fetch(stage+col*(begin-i),saved.ptr+col*(begin-kq),std::min(end,last)-begin);
      if (end>last) check(cudaMemcpyAsync(stage+col*(last-i),hq+col*(roots-keep),
                                         (end-last)*stride,cudaMemcpyDeviceToDevice));
      return stage;
    };
    auto visit=[&](bool projection,auto fn) {
      if (q0) fn(0,q0,d.basis.p);
      if (a) fn(q0,a,d.products.p);
      if (b) fn(q0+a,b,d.vectors.p);
      for (int i=tail;i<old;i+=roots) {
        const int width=std::min(roots,old-i);
        fn(i,width,spill_panel(i,width,projection ? survive : suffix,
                               projection && prefetch_width && i==tail));
      }
    };
    for (int pass=0;pass<2;++pass) {
      visit(false,[&](int,int width,double* u) {
        d.split_gram(n,width,count,u,q,d.temp.p);
        panel_rotate<true><<<dim3((n+63)/64,(count+3)/4),64>>>(u,nullptr,d.temp.p,q,nullptr,n,width,count);
      });
      d.split_gram(n,count,count,q,q,d.temp.p);
      factor_block<<<1,32>>>(d.temp.p,count,d.status.p,!old && !pass);
      solve_block<<<(n+255)/256,256>>>(q,d.temp.p,n,count);
    }
    check(cudaGetLastError());
    if (prefetch_width) {
      const size_t bytes=prefetch_width*stride;
      transfer.start(stage+col*head,saved.ptr+col*(first-kq),bytes);
      h2d+=bytes; prefetched+=bytes;
    }
    const bool trial=mixed && old!=0;
    if (trial) { dirty=true; approximate+=count; }
    apply(q,hq,count,true,trial);
    if (prefetch_width) check(cudaStreamSynchronize(transfer.stream));
    actions+=count;
    auto project=[&](int i,int width,double* u) {
      // H is symmetric. For the Ritz prefix form (H Q0)^T q with
      // the saved images rather than projecting a noisy new H q.
      // Both panels are already on device. Keep the remaining block
      // in its usual orientation, avoiding new host reads.
      if (trial && use_ritz_hq && i==0) {
        d.split_gram(n,roots,count,d.images.p,q,d.rotation.p);
        check(cudaMemcpy2DAsync(d.temp.p,size*8,d.rotation.p,roots*8,roots*8,count,cudaMemcpyDeviceToDevice));
        if (width==roots) return;
        width-=roots;
        i+=roots;
        u+=col*roots;
      }
      d.split_gram(n,width,count,u,hq,d.rotation.p);
      check(cudaMemcpy2DAsync(d.temp.p+i,size*8,d.rotation.p,width*8,width*8,count,cudaMemcpyDeviceToDevice));
    };
    visit(true,project);
    project(old,count,q);
    extend_projection<<<(size*size+255)/256,256>>>(d.temp.p,d.projected.p,d.rotation.p,capacity,size,old);
    d.diagonalize(d.rotation.p,size);
    auto rotate=[&](double* dst,int i,int width,double* src) {
      check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,roots,width,&one,
                        src,n,d.rotation.p+i,size,i ? &one : &zero,dst,n));
    };
    // Preserve the second cached panel before overwriting the outputs.
    if (b) check(cudaMemcpyAsync(stage,d.vectors.p,b*stride,cudaMemcpyDeviceToDevice));
    if (q0) rotate(d.vectors.p,0,q0,d.basis.p);
    if (a) rotate(d.vectors.p,q0,a,d.products.p);
    if (b) rotate(d.vectors.p,q0+a,b,stage);
    for (int i=tail;i<old;i+=roots) {
      const int w=std::min(roots,old-i);
      rotate(d.vectors.p,i,w,spill_panel(i,w,survive,false));
    }
    rotate(d.vectors.p,old,count,q);
    if (h0) rotate(d.products.p,0,h0,d.images.p);
    for (int i=h0;i<old;i+=roots) {
      const int w=std::min(roots,old-i);
      fetch(stage,hsaved.ptr+col*(i-kh),w);
      rotate(d.products.p,i,w,stage);
    }
    rotate(d.products.p,old,count,hq);
    d.correct(d.vectors.p,d.products.p,stage,n,roots,ndet,dirty && !fine_search ? 1.e-10 : tol);
    auto status=d.read_status();
    ++iterations;
    if (!status.rank || status.active<0) throw runtime_error("Rank loss or nonfinite residual");
    // Optionally allow one more search after reconstructing the Ritz block.
    // Its only approximate images are new, small corrections. Always reserve
    // a high-accuracy tail, even if this search fails to reduce the residual.
    if (dirty && (!status.active || (!fine_search && status.max_rms<1.e-9) ||
                  iterations>=(fine_search ? 2*limit/3 : limit/2))) {
      // Discard every approximate image and projected entry, including
      // rotations of earlier approximate images. Rebuild the whole Ritz
      // block at full accuracy within the original iteration budget.
      std::printf("refine iteration=%d trial_actions=%d rms=%.12g\n",iterations,approximate,status.max_rms);
      check(cudaMemcpyAsync(d.basis.p,d.vectors.p,roots*stride,cudaMemcpyDeviceToDevice));
      old=0;
      count=roots;
      mixed=++refinements<int(passes) && !fine_search && iterations<limit/2;
      dirty=false;
      ++d.restarts;
      continue;
    }
    if (!old && mixed) {
      fine_search=passes==2 && status.max_rms<=1.e-8;
      if (status.max_rms<=(fine_search ? 2*tol : 1.e-9)) mixed=false;
    }
    if (!status.active) {
      const auto start=Clock::now();
      // Get the Rayleigh shift from a fresh FP64 action, before accepting
      // any root. Use the small residual dot product to avoid cancellation.
      apply(d.vectors.p,d.products.p,roots);
      residuals<false,true><<<roots,256>>>(d.vectors.p,d.products.p,d.values.p,nullptr,n,double(ndet),
                                           d.rms.p,nullptr,nullptr,d.temp.p);
      vector<double> defect(2*roots),metric(roots*roots);
      d.temp.download(defect.data(),defect.size());
      d.split_gram(n,roots,roots,d.vectors.p,d.vectors.p,d.temp.p);
      d.temp.download(metric.data(),metric.size());
      d.values.download(energy.data(),roots);
      double orth=0.,largest=0.;
      for (int i=0;i<roots*roots;++i) {
        const double e=metric[i]-double(i%(roots+1)==0);
        orth+=e*e;
      }
      if (!(orth<=roots*1.e-24)) throw runtime_error("Lost orthogonality of Ritz roots");
      for (int i=0;i<roots;++i) {
        const double delta=defect[2*i+1]/metric[i*(roots+1)];
        const double error=std::sqrt(defect[2*i]/ndet);
        std::printf("ritz=%d fp64_rms=%.12g rayleigh_shift=%.12g\n",i,error,delta);
        if (!(error<tol && std::abs(delta)<1.e-11))
          throw runtime_error("FP64 Ritz defect exceeds refinement range");
        energy[i]+=delta;
        largest=std::max(largest,std::abs(delta));
      }
      if (!std::is_sorted(energy.begin(),energy.end())) throw runtime_error("Root order changed");
      d.values.upload(energy.data(),roots);
      if (largest>1.e-12) apply(d.vectors.p,d.products.p,roots);
      residuals<false,true><<<roots,256>>>(d.vectors.p,d.products.p,d.values.p,nullptr,n,double(ndet),d.rms.p,nullptr,nullptr);
      select_trials<<<1,1>>>(roots,tol,d.rms.p,nullptr,d.active.p,d.status.p);
      status=d.read_status();
      audit=std::chrono::duration<double>(Clock::now()-start).count();
      if (status.active) throw runtime_error("Streamed Davidson failed FP64 residual audit");
      rms=status.max_rms;
      d.vectors.download(host.data(),size_t(roots)*n);
      d.values.download(energy.data(),roots);
      std::printf("host_h2d=%zu host_d2h=%zu prefetched=%zu reused=%zu restart_images=%zu\n",
                  h2d,d2h,prefetched,hits+tail_hits,d.restarts*roots);
      if (reuse_tail) std::printf("tail_saved_h2d=%zu\n",tail_hits);
      return;
    }
    count=status.active;
    if (size+count>capacity) {
      // The Hamiltonian is unchanged inside a CI. Rotate both sides of
      // the Ritz pair and rebuild the small projection after a restart.
      check(cudaMemcpyAsync(d.basis.p,d.vectors.p,roots*stride,cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(d.images.p,d.products.p,roots*stride,cudaMemcpyDeviceToDevice));
      // Preserve the unit metric across collapses. Apply the same right
      // triangular factor to the basis and its images, preserving H Q.
      d.split_gram(n,roots,roots,d.basis.p,d.basis.p,d.temp.p);
      factor_block<<<1,32>>>(d.temp.p,roots,d.status.p,false);
      solve_block<<<(n+255)/256,256>>>(d.basis.p,d.temp.p,n,roots);
      solve_block<<<(n+255)/256,256>>>(d.images.p,d.temp.p,n,roots);
      if (!d.read_status().rank) throw runtime_error("Rank loss at Ritz restart");
      d.split_gram(n,roots,roots,d.basis.p,d.images.p,d.temp.p);
      check(cudaMemcpy2DAsync(d.projected.p,capacity*8,d.temp.p,roots*8,roots*8,roots,cudaMemcpyDeviceToDevice));
      old=roots;
      ++d.restarts;
    } else {
      auto store=[&](int keep,double* target,const double* src) {
        const int begin=std::max(old,keep);
        if (size<=begin) return;
        const size_t bytes=(size-begin)*stride;
        check(cudaMemcpy(target+col*(begin-keep),src+col*(begin-old),bytes,cudaMemcpyDeviceToHost));
        d2h+=bytes;
      };
      store(kq,saved.ptr,q);
      store(kh,hsaved.ptr,hq);
      // After both stores, the new HQ slot may be used for next
      // iteration's spill. append() writes only the Q side.
      if (reuse_tail && size>kq) {
        carried=size-std::max(old,kq);
        check(cudaMemcpyAsync(d.images.p+col*(std::min(size,kh)+roots-carried),
                              q+col*(size-old-carried),carried*stride,cudaMemcpyDeviceToDevice));
      }
      old=size;
    }
    append<<<dim3((n+255)/256,count),256>>>(d.basis.p+col*std::min(old,kq),stage,d.inv_norm.p,d.active.p,n);
  }
  throw runtime_error("Scheduled Davidson exhausted iteration budget");
}
} // namespace cold

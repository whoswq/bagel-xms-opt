// SPDX-License-Identifier: GPL-3.0-or-later
// Inside ResidentCasDF. Only L and its scaling are immutable for the
// geometry. The trial, the product and the output must be rebuilt each time.
plan::HalfLayout schedule;
Buffer<unsigned char> invariant;
bool schedule_ready=false, cache_valid=false;
size_t cached_hits=0, fused_panels=0, schedule_fallbacks=0, mma_panels=0;
int mma_cols=0, onchip_width=0;
bool fast_encoding=false;

size_t code_size(int b,int pitch) const {
  return oz2::gm::common::padding(oz2::gm::common::padding(size_t(b)*n)*(13*pitch+2));
}

void encode_panel(int start,int b,int pitch,unsigned char* code,bool ready) {
#ifdef BAGEL_CAS_LOAD_MMA
  if (fast_encoding) {
    oz2::fast_encode13(tri.p+size_t(start)*m,int(m),amap.p,n,b*n,pitch,code,
                       shifts.p+size_t(q+start)*n,ready);
    check(cudaGetLastError());
    return;
  }
#endif
  oz2::encode(tri.p+size_t(start)*m,int(m),amap.p,n,b*n,pitch,13,code,
              shifts.p+size_t(q+start)*n,ready);
  check(cudaGetLastError());
}

void standard_panel(int b,unsigned char* code,unsigned char* work,double* out,int ld) {
  const double one=1.,zero=0.;
  const int rows=b*n;
  gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,o,n,&one,
      panel.p,n,trial.p,n,&zero,ops.tmp.p,rows,13,true,work,code,nullptr,true,false,true,false);
  oz2::transpose_blocks<<<dim3((n+31)/32,(b+31)/32,o),dim3(32,8)>>>(ops.tmp.p,out,n,ld,b);
  check(cudaGetLastError());
}

#ifdef BAGEL_CAS_LOAD_MMA
// Direct kernels share the packed trial across panels. Only separate
// restore kernels need a global residue buffer after these fragments.
using DirectKernel=decltype(&oz2::load_mma::launch<32>);
DirectKernel mma_run=nullptr;
std::unique_ptr<oz2::load_mma::Pipeline> pipeline;
// After a small exact comparison, time viable layouts on useful work.
// Each direct response repacks the trial, so formats can change between
// responses. Never mix formats or change the panel size inside a response.
struct CrtRoute {
  DirectKernel run=nullptr;
  int strip=0;
  double ms=0;
};
CrtRoute crt_routes[3]{};
int crt_count=0,crt_step=0;
std::unique_ptr<Timer[]> crt_events;
bool crt_timed=false;

void use_crt(const CrtRoute& route) {
  mma_run=route.run;
  // Bound grid.y and n*rows (n<=4096). No residue workspace per panel.
  onchip_width=route.strip ? std::min(q,route.strip*65535) : 0;
}
int crt_index() const {
  return crt_step<crt_count ? crt_step : 2*crt_count-1-crt_step;
}
void finish_crt_sample() {
  if (!crt_events || !crt_timed) return;
  crt_timed=false;
  // The normal blocking response copy has already drained both events.
  auto& route=crt_routes[crt_index()];
  const double ms=crt_events[1].since(crt_events[0]);
  route.ms+=ms;
  planning_log << "  CUDA_CAS_CRT_PROBE strip=" << route.strip
               << " aux=" << (onchip_width ? onchip_width : schedule.width)
               << " half_ms=" << ms << std::endl;
  if (++crt_step<2*crt_count) return;
  // Forward then reverse to balance clock drift. Retain the separate
  // kernel on a tie, or if the timer resolution is insufficient.
  int best=crt_count-1;
  for (int j=0;j<crt_count-1;++j)
    if (crt_routes[j].ms>0 && crt_routes[j].ms<crt_routes[best].ms) best=j;
  use_crt(crt_routes[best]);
  planning_log << "  CUDA_CAS_CRT strip=" << crt_routes[best].strip
               << " aux=" << (onchip_width ? onchip_width : schedule.width)
               << " half_ms=" << crt_routes[best].ms*.5
               << " separate_ms=" << crt_routes[crt_count-1].ms*.5 << std::endl;
  crt_events.reset();
}

template<int N>
static DirectKernel direct_kernel(int mode,int& resident) {
  namespace mma=oz2::load_mma;
  if (mode==5) return mma::supported<N,true,N/8,true,4>(&resident) ? mma::launch<N,true,N/8,true,4> : nullptr;
  if (mode==4) return mma::supported<N,true,N/8,true,2>(&resident) ? mma::launch<N,true,N/8,true,2> : nullptr;
  if (mode==3) return mma::supported<N,true,N/8,true>(&resident) ? mma::launch<N,true,N/8,true> : nullptr;
  if (mode==2) return mma::supported<N,true,3>(&resident) ? mma::launch<N,true,3> : nullptr;
  if (mode==1) return mma::supported<N,true>(&resident) ? mma::launch<N,true> : nullptr;
  return mma::supported<N>(&resident) ? mma::launch<N> : nullptr;
}

void direct_panel(int start,int b,int pitch,int ld,bool reuse) {
  mma_run(n,ld,b,o,pitch,tri.p+size_t(start)*m,shifts.p+size_t(q+start)*n,
          int(m),ops.work.p,trial.p,lx.p+start,reuse,pipeline.get());
  check(cudaGetLastError());
}

// Probe only the all-direct layout. A cached or staged panel would reuse
// the same scratch while CRT is still reading it. lx is dead during planning.
void plan_overlap(int pitch,int sample) {
  using namespace oz2::load_mma;
  const int w=schedule.width;
  const auto model=plan::overlap(hw,n,q,o,w,pitch,mma_cols);
  const size_t slot=13*oz2::epilogue::Layout(n,w,o,pitch).c;
  const bool fits=scratch(n,w,o,pitch,mma_cols)+slot<=ops.work.count;
  int device,concurrent=0;
  if (model.probe && fits) {
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&concurrent,cudaDevAttrConcurrentKernels,device));
  }
  // Fit two independent outputs of three panels each. The third panel
  // exercises the dependency on the first slot before reuse.
  const int max_width=std::min(w,q/6);
  int b=std::min(max_width,sample);
  double serial=0.,overlapped=0.;
  int mismatch=-1;
  if (concurrent && b) {
    auto candidate=std::make_unique<Pipeline>(slot);
    if (candidate->open()) {
      Timer start,stop;
      auto time=[&](Pipeline* p) {
        auto out=lx.p+(p ? size_t(3)*b*n*o : 0);
        start.record();
        for (int j=0;j<3*b;j+=b)
          mma_run(n,3*b,b,o,pitch,tri.p+size_t(j)*m,shifts.p+size_t(q+j)*n,
                  int(m),ops.work.p,trial.p,out+j,j!=0,p);
        if (p) p->finish();
        check(cudaGetLastError());
        stop.record();
        check(cudaEventSynchronize(stop.t));
        return stop.since(start);
      };
      // Screen on the occupancy-sized sample used by the direct kernels.
      // Only pay for a wider, reverse-order confirmation on a material win.
      auto faster=[&](bool reverse) {
        if (!warm[1])
          for (int j=0;j<3*b;j+=b) encode_panel(j,b,schedule.pitch,ops.work.p,false);
        if (reverse) overlapped=time(candidate.get());
        serial=time(nullptr);
        if (!reverse) overlapped=time(candidate.get());
        const size_t count=size_t(3)*b*n*o;
        auto flag=reinterpret_cast<int*>(result.p);
        check(cudaMemsetAsync(flag,0,sizeof(int)));
        cas_compare_panel<<<(count+255)/256,256>>>(lx.p,lx.p+count,count,flag);
        check(cudaGetLastError());
        check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
        return !mismatch && overlapped>0 && overlapped<.97*serial;
      };
      if (faster(false)) {
        b=max_width;
        if (faster(true)) pipeline=std::move(candidate);
      }
    }
  }
  planning_log << "  CUDA_CAS_OVERLAP intensity_opsB=" << model.intensity
               << " balance_opsB=" << model.balance << " slack_ms=" << model.slack_ms
               << " fits=" << fits << " sample_aux=" << b << " serial_ms=" << serial
               << " pipeline_ms=" << overlapped << " mismatch=" << mismatch
               << " selected=" << (pipeline ? "pipeline" : "serial") << std::endl;
}
#endif

// Select a layout before the first response. Only short-lived response
// scratch is used here: tmp and result have no live values before term 2.
void plan_half() {
  schedule_ready=true;
  if (hw.int8<=0 || hw.bandwidth<=0 || n<32 || o>65535) return;
  const double one=1.,zero=0.;
  auto query=[&](int b) {
    return gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,b*n,o,n,&one,
        panel.p,n,trial.p,n,&zero,ops.tmp.p,b*n,13,true,nullptr,nullptr,nullptr,true,false);
  };
  auto sizes=query(width);
  const int normal=oz2::encoding_stride(n,width*n,13,size_t(sizes.at(1)),true);
  if (!normal) return;
  const size_t available=ops.limit>traffic.live ? ops.limit-traffic.live : 0;
  auto layout=[&](int b,int pitch,bool fused) {
    return plan::half_layout(hw,q,n,o,b,pitch,int(oz2::gm::common::padding(size_t(b)*n)),
                             code_size(b,pitch),available,fused);
  };
  schedule=layout(width,normal,false);
  vector<plan::HalfLayout> candidates;
  const int compact=(n+31)/32*32;
  for (int variant=0;variant<(compact==normal ? 1 : 2);++variant) {
    const int pitch=variant ? normal : compact;
    plan::HalfLayout best;
    for (int b=width;b;b/=2) {
      auto candidate=layout(b,pitch,true);
      if (candidate.stride>=ops.work.count) continue;
      const size_t space=ops.work.count-candidate.stride;
      if (!oz2::can_fuse(n,b,o,pitch,space) ||
          (q%b && !oz2::can_fuse(n,q%b,o,pitch,space))) continue;
      if (!best.width || candidate.estimate_ms<best.estimate_ms) best=candidate;
    }
    if (!best.width) continue;
    for (int tile : {8,16,32}) {
      if (tile>8 && (tile>best.width || tile>q)) continue;
      best.tile=tile;
      candidates.push_back(best);
    }
  }

  // Compare complete encode -> product -> restore pipelines on real data.
  // Keep one short reference output for a device-side equivalence check.
  int b=std::min(width,int(std::min<size_t>(width,size_t(q)*o/n)));
  for (const auto& x:candidates) b=std::min(b,x.width);
  if (!candidates.empty() && b>0) {
    b=std::min(b,32*std::max(1,(hw.sm*8+n-1)/n));
    auto sample=query(b);
    size_t bytes=code_size(b,normal);
    const int sample_pitch=oz2::encoding_stride(n,b*n,13,size_t(sample.at(1)),true);
    if (normal==sample_pitch && size_t(sample.at(0))+256<=ops.work.count) {
      auto code=ops.work.p;
      auto base=[&] {
        encode_panel(0,b,normal,code,true);
        standard_panel(b,code,code+bytes,projection(),b);
      };
      // Do not assume prefer_native initialized this many exponents.
      encode_panel(0,b,normal,code,false);
      base();
      Timer start,stop;
      start.record();
      base();
      stop.record();
      check(cudaEventSynchronize(stop.t));
      schedule.measured_ms=stop.since(start);
      const double ref=schedule.measured_ms;
      auto mismatch_count=[&] {
        int mismatch=0;
        auto flag=reinterpret_cast<int*>(result.p);
        check(cudaMemsetAsync(flag,0,sizeof(int)));
        const size_t count=size_t(n)*o*b;
        cas_compare_panel<<<(count+255)/256,256>>>(projection(),lx.p,count,flag);
        check(cudaGetLastError());
        check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
        return mismatch;
      };
#ifdef BAGEL_CAS_LOAD_MMA
      fast_encoding=true;
#endif
      for (auto& x:candidates) {
        auto run=[&] {
          encode_panel(0,b,x.pitch,code,true);
          return oz2::fused_half(blas.h,n,b,b,o,x.pitch,code,code+x.stride,
                                 ops.work.count-x.stride,trial.p,lx.p,x.tile);
        };
        if (!run()) continue;
        start.record();
        if (!run()) continue;
        stop.record();
        int mismatch=mismatch_count();
        x.measured_ms=stop.since(start);
        planning_log << "  CUDA_CAS_PROBE pitch=" << x.pitch << " tile=" << x.tile << " sample_aux=" << b
                     << " library_ms=" << ref << " fused_ms=" << x.measured_ms
                     << " mismatch=" << mismatch << std::endl;
        if (!mismatch && x.measured_ms>0 && x.measured_ms<schedule.measured_ms*.99) schedule=x;
      }
#ifdef BAGEL_CAS_LOAD_MMA
      fast_encoding=schedule.fused;
      const int padded=oz2::load_mma::columns(o);
      // Regenerating the integer fragments in registers can be cheaper
      // than reading all residue planes, even when the entire cache fits.
      if (padded &&
          oz2::load_mma::scratch(n,schedule.width,o,compact,padded)<=ops.work.count) {
        DirectKernel best=nullptr;
        int best_mode=-1, best_blocks=0;
        double cached_ms=0.;
        if (schedule.cached && (schedule.fused || schedule.fully_cached(q))) {
          encode_panel(0,b,schedule.pitch,code,true);
          start.record();
          bool ok=true;
          if (schedule.fused)
            ok=oz2::fused_half(blas.h,n,b,b,o,schedule.pitch,code,code+schedule.stride,
                               ops.work.count-schedule.stride,trial.p,lx.p,schedule.tile);
          else
            standard_panel(b,code,code+bytes,lx.p,b);
          if (ok) {
            stop.record();
            if (!mismatch_count()) cached_ms=stop.since(start);
          }
        }
        double best_ms=schedule.direct_baseline_ms(q,cached_ms);
        DirectKernel fused_crt[2]={};
        int fused_blocks[2]={};
        double fused_sample[2]={};
        for (int mode=0;mode<6;++mode) {
          int resident=0;
          mma_run=padded==32 ? direct_kernel<32>(mode,resident) :
                  padded==64 ? direct_kernel<64>(mode,resident) : direct_kernel<96>(mode,resident);
          if (!mma_run) continue;
          auto direct=[&]{direct_panel(0,b,compact,b,false);};
          direct();
          start.record();
          direct();
          stop.record();
          int mismatch=mismatch_count();
          const double ms=stop.since(start);
          if (!mismatch && ms>0 && mode>=4) {
            fused_crt[mode-4]=mma_run;
            fused_blocks[mode-4]=resident;
            fused_sample[mode-4]=ms;
          } else if (mode<4 && !mismatch && ms>0 && ms<best_ms*.99) {
            mma_cols=padded;
            best_ms=ms;
            best_mode=mode;
            best_blocks=resident;
            best=mma_run;
          }
          planning_log << "  CUDA_CAS_IMMA_PROBE mode=" << mode << " ms=" << ms
                       << " active_blocks=" << resident << " mismatch=" << mismatch << std::endl;
        }
        mma_run=best;
        if (best && (schedule.fully_cached(q) || (schedule.fused && cached_ms>best_ms)))
          schedule.cached=0;
        double estimate=0.;
        if (best && schedule.fused && !schedule.cached) {
          // Keep a legal staged layout for the cold pass that gathers
          // shifts. Once warm, size panels for the direct kernel instead.
          auto cost=[&](int w) { return plan::direct_ms(hw,q,n,w,best_blocks,b,best_ms); };
          estimate=cost(schedule.width);
          for (int w=width;w;w/=2) {
            auto x=layout(w,schedule.pitch,true);
            if (cost(w)>=estimate || x.stride>=ops.work.count ||
                oz2::load_mma::scratch(n,w,o,compact,padded)>ops.work.count) continue;
            const size_t space=ops.work.count-x.stride;
            if (!oz2::can_fuse(n,w,o,x.pitch,space) ||
                (q%w && !oz2::can_fuse(n,q%w,o,x.pitch,space))) continue;
            x.tile=schedule.tile;
            x.measured_ms=schedule.measured_ms;
            x.cached=0;
            schedule=x;
            estimate=cost(w);
          }
          plan_overlap(compact,b);
          // The separate route may use two streams. Its finish() joins
          // the CRT stream before the stop event. A fused launch never
          // acquires a pipeline slot, even if that route is available.
          for (int i=0;i<2;++i) if (fused_crt[i]) {
            const int strip=2<<i;
            const int span=std::min(q,strip*65535);
            const double fitted=plan::direct_ms(hw,q,n,span,fused_blocks[i],b,fused_sample[i],strip);
            if (fitted<=estimate*1.08) crt_routes[crt_count++]={fused_crt[i],strip};
          }
          if (crt_count) {
            crt_routes[crt_count++]={best,0};
            crt_events.reset(new Timer[2]);
          }
        }
        planning_log << "  CUDA_CAS_IMMA sample_aux=" << b << " cols=" << padded
                     << " staged_ms=" << schedule.measured_ms << " best_ms=" << best_ms
                     << " cached_ms=" << cached_ms << " direct_model_ms=" << estimate
                     << " async=" << (best_mode>0) << " rhs_prefetch=" << (best_mode==3 ? padded/8 : best_mode==2 ? 3 : 0)
                     << " shared_rhs=" << (best_mode==3)
                     << " crt_candidates=" << crt_count
                     << " selected=" << (mma_cols ? "direct" : "staged")
                     << std::endl;
      }
#endif
    }
  }
  if (!try_cache(invariant,schedule.stride*schedule.cached)) schedule.cached=0;
  planning_log << "  CUDA_CAS_LAYOUT path=" << (schedule.fused ? "fused" : "library")
               << " width=" << schedule.width << " pitch=" << schedule.pitch
               << " tile=" << schedule.tile << " cached=" << schedule.cached << " cache_bytes=" << invariant.count
               << " staged_model_ms=" << schedule.estimate_ms << " mma_cols=" << mma_cols
               << " shared_shifts=" << warm[1] << std::endl;
}

bool scheduled_half(bool probe=false) {
  if (!schedule_ready) plan_half();
  if (!schedule.width || (!schedule.fused && !schedule.cached && !mma_cols)) return false;
#ifdef BAGEL_CAS_LOAD_MMA
  if (!probe && crt_events && warm[1]) {
    use_crt(crt_routes[crt_index()]);
    crt_timed=true;
    crt_events[0].record();
  }
#endif
  const int tile=warm[1] && onchip_width ? onchip_width : schedule.width;
  auto work=ops.work.p+schedule.stride;
  for (int start=0;start<q;start+=tile) {
    const int b=std::min(tile,q-start);
    bool keep=start/tile<schedule.cached;
#ifdef BAGEL_CAS_LOAD_MMA
    if (mma_cols && warm[1] && !keep) {
      direct_panel(start,b,(n+31)/32*32,q,start/tile>schedule.cached);
      if (!probe) ++mma_panels;
      continue;
    }
#endif
    auto code=keep ? invariant.p+size_t(start/tile)*schedule.stride : ops.work.p;
    if (!keep || !cache_valid) encode_panel(start,b,schedule.pitch,code,warm[1]);
    else if (!probe) ++cached_hits;
    if (schedule.fused) {
      if (!oz2::fused_half(blas.h,n,q,b,o,schedule.pitch,code,work,
                           ops.work.count-schedule.stride,trial.p,lx.p+start,schedule.tile,start!=0)) {
        // Rebuild the entire output with the original library pitch.
        schedule.width=0;
        ++schedule_fallbacks;
        invariant.clear();
        return false;
      }
      if (!probe) ++fused_panels;
    } else {
      // The standard tail's scratch is queried at its own row count.
      standard_panel(b,code,ops.work.p+code_size(b,schedule.pitch),lx.p+start,q);
    }
  }
#ifdef BAGEL_CAS_LOAD_MMA
  if (pipeline) pipeline->finish();
  if (crt_timed) crt_events[1].record();
#endif
  warm[1]=cache_valid=true;
  if (!probe) ++halves;
  return true;
}

// Called only for a 13-modulus response with width == q. Both direct
// and cached products reuse row exponents. Always repack the trial.
bool prefer_warm_half(int pitch,double native_ms) {
  if (n<32 || o>65535 || traffic.live>=ops.limit || !plan::valid_rate(native_ms)) return false;
  const size_t available=ops.limit-traffic.live;
  const auto model=plan::half_layout(hw,q,n,o,q,pitch,oz2::gm::common::padding(size_t(n)*q),
                                    code_size(q,pitch),available,true);
  if (!(model.estimate_ms<native_ms)) return false;

  plan_half();
  auto discard=[&] {
    invariant.clear();
    schedule.cached=0;
    cache_valid=false;
#ifdef BAGEL_CAS_LOAD_MMA
    crt_events.reset();
    pipeline.reset();
#endif
    return false;
  };
  if ((!mma_cols && !schedule.fully_cached(q)) || !scheduled_half(true)) return discard();

  // Compare complete warm paths in both orders. native_aux consumes the
  // expanded n*n*q slab in ops.work before reusing it for the reordered
  // n*o*q result. The last native pass leaves both full outputs live.
  auto ref=reinterpret_cast<double*>(ops.work.p);
  auto native=[&] {
    native_aux(0,q,o);
    oz2::transpose_blocks<<<dim3((n+31)/32,(q+31)/32,o),dim3(32,8)>>>(ops.tmp.p,ref,n,q,q);
    check(cudaGetLastError());
  };
  Timer t[5];
  t[0].record(); native(); t[1].record();
  if (!scheduled_half(true)) return discard();
  t[2].record();
  if (!scheduled_half(true)) return discard();
  t[3].record(); native(); t[4].record();
  check(cudaEventSynchronize(t[4].t));
  const float plain=std::min(t[1].since(t[0]),t[4].since(t[3]));
  const float candidate=std::max(t[2].since(t[1]),t[3].since(t[2]));

  const int count=n*q*o;  // n*q <= 131072, o <= n <= 4096
  const double minus=-1.;
  double x,y,error;
  check(cublasDnrm2(blas.h,count,ref,1,&x));
  check(cublasDnrm2(blas.h,count,lx.p,1,&y));
  check(cublasDaxpy(blas.h,count,&minus,lx.p,1,ref,1));
  check(cublasDnrm2(blas.h,count,ref,1,&error));
  traffic.d2h+=3*sizeof(double);
  const double relative=1.e-12*std::max(x,y);
  const bool valid=std::isfinite(x) && std::isfinite(y) && std::isfinite(error) &&
                   error<=std::max(1.e-12,relative);
  const bool select=valid && plan::valid_rate(plain) && plan::valid_rate(candidate) && candidate<.97*plain;
  planning_log << "  CUDA_CAS_HALF_CACHE checked=" << count << " native_ms=" << plain
               << (mma_cols ? " direct_ms=" : " cached_ms=") << candidate << " norm_error=" << error
               << " abs_fallback=" << (valid && error>relative) << " failed=" << !valid
               << " selected=" << (select ? "ozaki13" : "fp64") << '\n';
  return select || discard();
}

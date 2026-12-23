// SPDX-License-Identifier: GPL-3.0-or-later
// Included in ResidentCasDF when BAGEL_GEMMUL8 is enabled.
// The two reductions have opposite invariant operands.  Keep complete
// library encodings, including exponents, after project_cached's A buffer.
// None of these encodings survive a change of the orbital pair data.
struct ReductionTile {
  int start, depth;
  size_t off[2]{}, bytes[2]{};
  unsigned parts=0; // 0 = library, 1 or 2 = integer K partitions
  bool packed_rhs=false;
};
vector<ReductionTile> reduction_tiles;
Buffer<unsigned char> reduction_extra;
int reduction_mods=0;
bool reduction_ready[2]{};
size_t reduction_kept[2]{}, reduction_hits[2]{};
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_CAS_REDUCE_FUSED)
oz2::reduction::streamed::Route streamed_reduction;
#endif

void invalidate_reduction() {
  pair_plan.ready=false;
  encoded_lo=false;
  reduction_ready[0]=reduction_ready[1]=false;
  for (auto& t:reduction_tiles) t.packed_rhs=false;
}

void log_reduction(std::ostream& log) const {
  if (reduction_tiles.empty()) return;
  log << "  CUDA_CAS_REUSE lo=" << reduction_hits[0] << " rhs=" << reduction_hits[1]
      << " mods=" << reduction_mods;
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_CAS_REDUCE_FUSED)
  log << " streamed=" << streamed_reduction.hits;
#endif
  log << " pair_builds=" << pair_plan.builds << " pair_hits=" << pair_plan.hits << '\n';
}

// A precision switch changes the encoded extents, not just their contents.
// Reclaim the optional allocation before the next phase budgets its scratch.
void reset_reduction() {
  log_reduction(planning_log);
  invalidate_reduction();
  pair_plan={};
  reduction_tiles.clear();
  reduction_extra.clear();
  reduction_mods=0;
  reduction_kept[0]=reduction_kept[1]=0;
  reduction_hits[0]=reduction_hits[1]=0;
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_CAS_REDUCE_FUSED)
  streamed_reduction={};
#endif
}

#ifdef BAGEL_CAS_REDUCE_FUSED
// Probe a complete pair of products on one real tile. The first reuses A,
// the second B. Both the reference and candidates form their own encodings
// before timing, using only disposable scratch, never orbital caches.
unsigned probe_reduction(const ReductionTile& t,const oz2::reduction::Layout& layout) {
  const int k=t.depth, ld=q*o;
  const bool split=k==65536 && n<=65535 && layout.valid(ops.work.count,2);
  if (hw.bandwidth<=0 || hw.int8<=0 || ops.tmp.count<size_t(n)*o ||
      (!split && layout.estimate(hw,n,o,true)>=layout.estimate(hw,n,o,false))) return 0;
  const double alpha=-.25, zero=0., one=1.;
  auto x=lo.p+t.start, y=rhs.p+t.start;
  auto library=[&](bool reuse_a,bool reuse_b) {
    auto a=ops.work.p, b=a+t.bytes[0];
    gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,k,&alpha,x,ld,y,ld,
        reuse_a || reuse_b ? &one : &zero,result.p,n,mods,true,b+t.bytes[1],a,b,
        true,true,reuse_a,reuse_b);
  };
  Timer start,stop;
  library(false,false);
  start.record();
  library(true,false);
  library(false,true);
  stop.record();
  check(cudaEventSynchronize(stop.t));
  const float regular=stop.since(start);
  float best=regular;
  unsigned selected=0;
  auto product=mods==14 ? oz2::reduction::product<14> : oz2::reduction::product<18>;
  for (unsigned parts=1;parts<=(split ? 2u : 1u);++parts) {
    auto compact=[&](bool reuse_a,bool reuse_b) {
      return product(blas.h,n,o,k,ld,alpha,x,y,reuse_a || reuse_b ? one : zero,
          ops.tmp.p,ops.work.p,nullptr,nullptr,reuse_a,reuse_b,parts,ops.work.count);
    };
    if (!compact(false,false)) continue;
    start.record();
    if (!compact(true,false) || !compact(false,true)) continue;
    stop.record();
    int mismatch=0;
    auto flag=reinterpret_cast<int*>(ops.work.p);
    check(cudaMemsetAsync(flag,0,sizeof(int)));
    oz2::reduction::compare<<<(n*o+255)/256,256>>>(result.p,ops.tmp.p,n*o,flag);
    check(cudaGetLastError());
    check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
    const float elapsed=stop.since(start);
    if (!mismatch && elapsed>0 && elapsed<best) {
      selected=parts;
      best=elapsed;
    }
    planning_log << "  CUDA_CAS_REDUCE_PROBE depth=" << k << " library_ms=" << regular
                 << " compact_ms=" << elapsed << " mismatch=" << mismatch
                 << " parts=" << parts << " products=2 mods=" << mods << std::endl;
  }
  return selected;
}
#endif

void plan_reduction(size_t extra) {
  if (reduction_mods && reduction_mods!=mods) reset_reduction();
  if (reduction_mods || !width || !ozaki || (mods!=14 && mods!=18) || encoded_lo) return;
  reduction_mods=mods;
  const double one=1., zero=0.;
  const int qo=q*o;
  const auto tile=plan::encoding_tile(n,o,std::min(65536,qo));
  // Preserve tensor_gemm's accumulation order and tile boundaries.
  if (n<32 || tile.rows!=n || tile.cols!=o || traffic.live>ops.limit) return;
  auto sizes_lo=gemmul8::gemm<double>(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,qo,o,n,
      &one,lo.p,qo,trial.p,n,&zero,projection(),qo,mods,true,nullptr,nullptr,nullptr,true,false);
  auto align=[](size_t bytes){ return (bytes+255)&~size_t(255); };
  const size_t head=align(size_t(sizes_lo.at(1)));
  const size_t original=panel.count*sizeof(double);
  if (!head || head>original) return;
  const size_t budget=original+std::min(extra,ops.limit-traffic.live);
  vector<ReductionTile> tiles;
  for (int r=0;r<qo;) {
    const int k=std::min(65536,qo-r);
    auto sizes=gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,k,
        &one,lo.p+r,qo,rhs.p+r,qo,&zero,result.p,n,mods,true,nullptr,nullptr,nullptr,true,true);
    if (sizes.size()<3 || !sizes[0] || size_t(sizes[0])>ops.work.count) return;
    tiles.push_back({r,k});
    for (int side=0;side<2;++side) tiles.back().bytes[side]=align(size_t(sizes[1+side]));
#ifdef BAGEL_CAS_REDUCE_FUSED
    // At most two different shapes, the full tile and the short tail.
    const oz2::reduction::Layout layout(n,o,k,mods);
    if (o<=65535 && layout.valid(ops.work.count) && size_t(sizes[0])+512<=ops.work.count &&
        std::min(layout.bytes_a,layout.bytes_b)<=budget-head) {
      auto& t=tiles.back();
      t.parts=tiles.size()>1 && t.depth==tiles.front().depth
              ? tiles.front().parts : probe_reduction(t,layout);
      if (t.parts) {
        t.bytes[0]=layout.bytes_a;
        t.bytes[1]=layout.bytes_b;
      }
    }
#endif
    r+=k;
  }
  // Fit the large LO blocks first. The much smaller RHS and short tail
  // can fill gaps. Do not free and reallocate the multi-GB panel for
  // a partial block. Keep its address and its scratch capacity unchanged.
  size_t used=head, spill=0, rhs_start[2]{};
  for (int side : {0,1}) {
    if (side) { rhs_start[0]=used; rhs_start[1]=spill; }
    for (auto& t:tiles) {
      const size_t bytes=t.bytes[side];
      if (!bytes) continue;
      if (bytes<=original-used) {
        t.off[side]=used;
        used+=bytes;
      } else if (bytes<=budget-original-spill) {
        t.off[side]=original+spill;
        spill+=bytes;
      } else continue;
      ++reduction_kept[side];
    }
  }
  if (used==head && !spill) return;
#if defined(BAGEL_CAS_LOAD_MMA) && defined(BAGEL_CAS_REDUCE_FUSED)
  // Reserve all ordinary tiles before adding fragment padding. Repack
  // the RHS as a group so a small tail can move to the second arena.
  if (o<=96 && qo%2==0 && reduction_kept[1]) {
    auto packed=tiles;
    const size_t need=oz2::reduction::streamed::Route::cache_bytes(o,mods);
    size_t remaining=budget-used-spill;
    size_t left=rhs_start[0], extra_used=rhs_start[1];
    bool fit=true;
    for (auto& t:packed) {
      if (!t.off[1]) continue;
      auto& bytes=t.bytes[1];
      if (t.parts==2 && t.depth==oz2::reduction::streamed::pitch &&
          need>=bytes && need-bytes<=remaining) {
        remaining-=need-bytes;
        bytes=need;
      }
      if (bytes<=original-left) {
        t.off[1]=left;
        left+=bytes;
      } else if (bytes<=budget-original-extra_used) {
        t.off[1]=original+extra_used;
        extra_used+=bytes;
      } else { fit=false; break; }
    }
    if (fit && (extra_used==spill || try_cache(reduction_extra,extra_used))) {
      tiles.swap(packed);
      used=left;
      spill=extra_used;
    }
  }
#endif
  if (!reduction_extra.p && !try_cache(reduction_extra,spill)) {
    for (auto& t:tiles) for (int side : {0,1}) {
      if (t.off[side]<original) continue;
      t.off[side]=0;
      --reduction_kept[side];
    }
    spill=0;
  }
  pair_plan.used=(used+sizeof(double)-1)/sizeof(double);
  reduction_tiles.swap(tiles);
  planning_log << "  CUDA_CAS_REDUCE tiles=" << reduction_tiles.size()
               << " compact=" << bool(reduction_tiles.front().parts)
               << " parts=" << reduction_tiles.front().parts
               << " lo=" << reduction_kept[0] << " rhs=" << reduction_kept[1]
               << " cached_bytes=" << used-head+spill << " extra_bytes="
               << spill << " mods=" << mods << std::endl;
}

template<int Count>
bool reduce_tiles(int rows,int cols,int depth,double alpha,const double* x,
                   const double* y,double beta,double* dst) {
  static_assert(Count==14 || Count==18);
  const int side=(x==lo.p && y==permutation()) ? 0 : ((x==lx.p && y==rhs.p) ? 1 : -1);
  if (side<0 || !reduction_kept[side]) return false;
  const double one=1.;
  for (auto& t:reduction_tiles) {
    const size_t offset=t.off[side];
    const bool ca=offset && !side, cb=offset && side;
    const size_t boundary=panel.count*sizeof(double);
    auto buf=offset<boundary ? reinterpret_cast<unsigned char*>(panel.p)+offset
                             : reduction_extra.p+(offset-boundary);
#ifdef BAGEL_CAS_REDUCE_FUSED
    if (t.parts) {
      const bool raw_rhs=cb && reduction_ready[1] && !t.packed_rhs;
#ifdef BAGEL_CAS_LOAD_MMA
      if (cb && t.parts==2 && t.depth==oz2::reduction::streamed::pitch &&
          streamed_reduction.apply<Count,Timer>(blas.h,hw.sm,n,o,depth,alpha,x+t.start,y+t.start,
              t.start ? one : beta,dst,ops.work.p,ops.work.count,buf,reduction_ready[1],
              ops.tmp.p,ops.tmp.count,planning_log,t.bytes[1],&t.packed_rhs)) continue;
#endif
      if (cb) t.packed_rhs=false;
      if (oz2::reduction::product<Count>(blas.h,n,o,t.depth,depth,alpha,x+t.start,y+t.start,
          t.start ? one : beta,dst,ops.work.p,ca ? buf : nullptr,cb ? buf : nullptr,
          ca && reduction_ready[0],raw_rhs,t.parts,ops.work.count)) continue;
      // An unsupported compact shape cannot reuse the shorter A encoding
      // via the library. Recompute this tile without a cache.
      t.parts=0;
      t.off[0]=t.off[1]=0;
      gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,t.depth,
          &alpha,x+t.start,depth,y+t.start,depth,t.start ? &one : &beta,dst,rows,mods,true,ops.work.p);
      continue;
    }
#endif
    gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,o,t.depth,
        &alpha,x+t.start,depth,y+t.start,depth,t.start ? &one : &beta,dst,rows,mods,true,
        ops.work.p,ca ? buf : nullptr,cb ? buf : nullptr,ca,cb,
        ca && reduction_ready[0],cb && reduction_ready[1]);
  }
  check(cudaGetLastError());
  if (reduction_ready[side]) ++reduction_hits[side];
  reduction_ready[side]=true;
  return true;
}

bool reduce_cached(int rows,int cols,int depth,double alpha,const double* x,
                   const double* y,double beta,double* dst) {
  if (reduction_tiles.empty() || reduction_mods!=mods || rows!=n || cols!=o ||
      depth!=q*o || dst!=result.p) return false;
  if (mods==14) return reduce_tiles<14>(rows,cols,depth,alpha,x,y,beta,dst);
  if (mods==18) return reduce_tiles<18>(rows,cols,depth,alpha,x,y,beta,dst);
  return false;
}

// Avoid reforming L T for each direction when the previous macro had
// enough trials. Restrict G to the unused tail of the resident panel.
struct PairPlan {
  size_t used=0,previous=0,trials=0,builds=0,hits=0;
  double direct_ms=0,build_ms=0,apply_ms=0;
  bool checked=false,valid=false,ready=false;
} pair_plan;

bool pair_response() {
  auto& p=pair_plan;
  ++p.trials;
  if (!p.used || p.used>=panel.count || !width || size_t(o)*o>(panel.count-p.used)/m ||
      size_t(n)*o>ops.tmp.count || n>4096 || o>256 || !p.previous) return false;
  const size_t count=size_t(n)*o;
  auto g=panel.p+p.used;
  auto apply=[&](double* out) {
    cas_apply_pairs<<<dim3((n+3)/4,o),128>>>(g,trial.p,out,n,o,m);
    check(cudaGetLastError());
  };
  if (!p.ready) {
    if (p.trials!=1 || (p.checked && !p.valid)) return false;
    const double direct=p.direct_ms;
    const double build=p.checked ? p.build_ms : hw.cost(int(m),o*o,q)*1.e-6;
    const double action=p.checked ? p.apply_ms : plan::roof_ms(hw,8.*count*count,2.*count*count,hw.fp64,1);
    if (!plan::valid_rate(direct) || !(build+action*p.previous<.9*direct*p.previous)) return false;
    auto build_pairs=[&] { dense(false,int(m),o*o,q,1.,tri.p,rhs.p,0.,g); };
    if (!p.checked) {
      // First trial stays on the original path. Compare the entire term
      // and calibrate both products, excluding the GEMM shape probe.
      Timer start,mid,stop;
      start.record();
      transform(o);
      dense(true,n,o,q*o,-.25,lx.p,rhs.p,0.,result.p);
      stop.record();
      check(cudaEventSynchronize(stop.t));
      p.direct_ms=stop.since(start);
      build_pairs();
      start.record();
      build_pairs();
      mid.record();
      apply(ops.tmp.p);
      stop.record();
      vector<double> primary(count),candidate(count);
      result.download(primary.data(),count);
      ops.tmp.download(candidate.data(),count);
      p.build_ms=mid.since(start);
      p.apply_ms=stop.since(mid);
      double error=0.,norm=0.;
      for (size_t j=0;j<count;++j) {
        const double e=primary[j]-candidate[j];
        error+=e*e;
        norm+=primary[j]*primary[j];
      }
      p.checked=true;
      p.valid=std::isfinite(norm) && error<=1.e-22*std::max(1.,norm) &&
              p.build_ms>0. && p.apply_ms>0. && p.direct_ms>p.apply_ms;
      p.ready=p.valid;
      planning_log << "  CUDA_CAS_PAIRS mods=" << mods << " direct_ms=" << p.direct_ms
                   << " build_ms=" << p.build_ms << " apply_ms=" << p.apply_ms
                   << " error=" << std::sqrt(error) << " valid=" << p.valid << '\n';
      return true;
    }
    build_pairs();
    ++p.builds;
    p.ready=true;
  }
  apply(result.p);
  ++p.hits;
  return true;
}

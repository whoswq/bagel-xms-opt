// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu. L(Q,mu,nu) is symmetric in its last two
// indices. Expand one AO panel, use it immediately and recycle the workspace.
// RHF stores only the surviving pairs. Its map also addresses a shared
// zero slot for screened pairs, so it suffices to gather one triangle.
__global__ void cas_adopt_white(const double* packed,const int* map,int stride,
                                double* dst,int n,int q,size_t pairs,bool transposed) {
  const int j=blockIdx.x;
  const size_t base=triangle(j);
  for (int i=threadIdx.x;i<=j;i+=blockDim.x) {
    const int index=map[j*n+i];
    for (int p=blockIdx.y;p<q;p+=gridDim.y)
      dst[transposed ? size_t(p)*pairs+base+i : (base+i)*q+p]=packed[size_t(p)*stride+index];
  }
}

__global__ void cas_expand(const double* tri, double* panel, int q, int n, int start) {
  int mu = blockIdx.x, nu = start + blockIdx.y;
  size_t hi = max(mu, nu);
  size_t pair = hi * (hi + 1) / 2 + min(mu, nu);
  size_t dst = size_t(n) * blockIdx.y + mu;
  for (int i = threadIdx.x; i < q; i += blockDim.x) panel[dst*q+i] = tri[pair*q+i];
}

__global__ void cas_unpack_sources(const double* src, double* dst, int n, size_t pairs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= n || j >= n) return;
  size_t hi = max(i, j);
  dst[(size_t(blockIdx.z)*n+j)*n+i] = src[blockIdx.z*pairs+hi*(hi+1)/2+min(i,j)];
}

#ifdef BAGEL_GEMMUL8
// Expand only one auxiliary panel when FP64 wins the half-transform probe.
__global__ void cas_aux_rows(const double* tri, const int* map, double* dst, int n, int stride) {
  int row=blockIdx.x;
  tri+=size_t(row/n)*stride;
  map+=size_t(row%n)*n;
  for (int j=threadIdx.x;j<n;j+=blockDim.x) dst[size_t(row)*n+j]=tri[map[j]];
}

// Pack multiple AO columns into one Ozaki II product. Read contiguous
// auxiliary indices and transpose in shared memory for contiguous AO rows.
__global__ void cas_rows(const double* tri, double* dst, int q, int n, int start) {
  __shared__ double tile[32][33];
  int x = threadIdx.x, y = threadIdx.y;
  int m0 = blockIdx.x*32, p0 = blockIdx.y*32, j = start + blockIdx.z;
  for (int t=y; t<32; t+=8) {
    int i = m0+t;
    size_t hi = max(i,j);
    if (i<n && p0+x<q) tile[t][x] = tri[(hi*(hi+1)/2+min(i,j))*q+p0+x];
  }
  __syncthreads();
  for (int t=y; t<32; t+=8)
    if (m0+x<n && p0+t<q) dst[(size_t(blockIdx.z)*q+p0+t)*n+m0+x] = tile[x][t];
}
__global__ void cas_reorder(const double* src, double* dst, int q, int k) {
  int i = blockIdx.x, j = blockIdx.y;
  for (int p=threadIdx.x;p<q;p+=blockDim.x)
    dst[(size_t(j)*k+i)*q+p] = src[(size_t(i)*gridDim.y+j)*q+p];
}
#endif

__global__ void cas_add_packed(const double* jpacked, double* fock, int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y;
  if (i<n && j<n) fock[size_t(j)*n+i]+=jpacked[triangle(max(i,j))+min(i,j)];
}

__global__ void cas_finish_active(const double* jpacked,double* k,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y;
  if (i<n && j<=i) {
    const double x=.5*(k[size_t(i)*n+j]+k[size_t(j)*n+i])+jpacked[triangle(i)+j];
    k[size_t(i)*n+j]=k[size_t(j)*n+i]=x;
  }
}

__global__ void cas_add_lower(const double* gram, double* fock, int n) {
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  int j = blockIdx.y*blockDim.y+threadIdx.y;
  if (i<n && j<n) fock[size_t(j)*n+i]+=gram[size_t(min(i,j))*n+max(i,j)];
}

// Squared column norms of (Q,i,v), accumulated directly into the
// closed-virtual diagonal. The q*nclosed*nvirtual array never leaves CUDA.
__global__ void cas_diagonal(const double* h, int q, int nv, double* vc) {
  __shared__ double sums[256];
  int i=blockIdx.x, v=blockIdx.y;
  const double* x = h+(size_t(v)*gridDim.x+i)*q;
  double s=0.;
  for (int p=threadIdx.x; p<q; p+=blockDim.x) s += x[p]*x[p];
  sums[threadIdx.x]=s;
  __syncthreads();
  for (int step=128; step; step>>=1) {
    if (threadIdx.x<step) sums[threadIdx.x]+=sums[threadIdx.x+step];
    __syncthreads();
  }
  if (!threadIdx.x) vc[size_t(i)*nv+v] += 12.*sums[0];
}

// Diagonal of X^T S X needs only the symmetric pair products of X.
// Each warp writes consecutive packed pairs of one orbital.
__global__ void cas_pair_products(const double* x, int n, size_t pairs, double* dst) {
  int j=blockIdx.x, v=blockIdx.y;
  x+=size_t(v)*n;
  dst+=size_t(v)*pairs+triangle(j);
  double xj=x[j];
  for (int i=threadIdx.x; i<=j; i+=blockDim.x) dst[i]=x[i]*xj*(i==j ? 1. : 2.);
}

// Orbital gradient in RotFile order. Q is d by a, including virtual rows.
__global__ void cas_gradient(const double* fc,const double* fa,const double* gamma,
                             const double* qxr,double* grad,int c,int a,int v) {
  const int at=blockIdx.x*blockDim.x+threadIdx.x;
  const int o=c+a,d=o+v;
  if (at>=c*a+v*o) return;
  if (at>=c*a+v*a) {
    const int k=at-c*a-v*a;
    const int pos=o+k%v+d*(k/v);
    grad[at]=4.*(fc[pos]+fa[pos]);
    return;
  }
  const bool closed=at<c*a;
  const int row=closed ? at%c : o+(at-c*a)%v;
  const int col=closed ? at/c : (at-c*a)/v;
  const int pos=row+d*(c+col);
  double g=closed ? 4.*(fc[pos]+fa[pos]) : 0.;
  const double sign=closed ? -2. : 2.;
  g+=sign*qxr[row+d*col];
  for (int j=0;j<a;++j) g+=sign*gamma[j+a*col]*fc[row+d*(c+j)];
  grad[at]=g;
}

__global__ void cas_empty() {}

#ifdef BAGEL_GEMMUL8_PACKED
__global__ void cas_compare_panel(const double* x, const double* y, size_t count, int* mismatch) {
  size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (i<count && (x[i]!=y[i] || !isfinite(x[i]))) atomicExch(mismatch,1);
}
#endif

#include <src/multi/casscf/cuda/df/trial.cuh>
#include <src/multi/casscf/cuda/orbital/update.cuh>
#include <src/multi/casscf/cuda/df/raw.cuh>
#include <src/multi/casscf/cuda/orbital/micro.cuh>
class ResidentCasDF final : public CasDF {
  friend const double* caspt2_whitened(CasDF&,bool&);
  friend Nevpt2Factors finish_nevpt2_df(CasDF&,int,int,int,const double*,double*,double*,double*);
  const Traffic initial_traffic=traffic;
  Blas blas;
  const int q, n, c, a, o;
  const size_t m;
  int batch, bw;
  Buffer<> tri, panel, trial, lx, lo, rhs, tmp, swapped, result;
  const double* host_triangle = nullptr;
  plan::ResponseStorage storage{};
  // lo and lx exchange addresses at orbital updates. Never cache these
  // non-owning views across such an exchange.
  double* projection() const { return storage.reuse_p ? lx.p+2*storage.slot : tmp.p; }
  double* permutation() const { return storage.reuse_s ? lx.p+storage.slot : swapped.p; }
  Buffer<> densities;
  bool active_ready = false, pending_cc = false, closed_ready = false, prepared = false, with_q = false;
  bool pending_ca = false, pending_ac = false;
  const int setup_moduli, iteration_moduli;
  int orbital_moduli, mods;
  int width=0;
  struct Timer {
    cudaEvent_t t{};
    Timer() { check(cudaEventCreate(&t)); }
    ~Timer() { cudaEventDestroy(t); }
    void record() { check(cudaEventRecord(t)); }
    float since(const Timer& start) {
      float ms;
      check(cudaEventElapsedTime(&ms,start.t,t));
      return ms;
    }
  };
  plan::Hardware hw;
  std::ostringstream planning_log;
  std::map<int,plan::Projection> routes;
  // Extra encodings are dispensable. Never displace a live tensor or
  // make a formerly feasible calculation fail because of a cache miss.
  static bool try_cache(Buffer<unsigned char>& cache,size_t bytes) {
    if (bytes==0) return true;
    auto status=cudaMalloc(&cache.p,bytes);
    if (status==cudaErrorMemoryAllocation) {
      cudaGetLastError();
      cache.p=nullptr;
      return false;
    }
    check(status);
    cache.count=bytes;
    traffic.live+=bytes;
    traffic.peak=std::max(traffic.peak,traffic.live);
    return true;
  }

  // Calibrate on the active device without allocating any benchmark
  // buffers. The response slabs have no live data during construction.
  void calibrate(int device) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop,device));
    hw.sm=prop.multiProcessorCount;
    hw.l2=prop.l2CacheSize;
    size_t bytes=std::min(lo.count*sizeof(double),std::max(size_t(16)<<20,4*hw.l2));
    check(cudaMemset(lx.p,0,bytes));
    Timer t0,t1;
    t0.record();
    for (int i=0;i<4;++i) check(cudaMemcpyAsync(lo.p,lx.p,bytes,cudaMemcpyDeviceToDevice));
    t1.record();
    check(cudaEventSynchronize(t1.t));
    double ms=t1.since(t0);
    if (ms>0) hw.bandwidth=8.*bytes/(ms*1e6);
    cas_empty<<<1,1>>>();
    // A single host deschedule during enqueue can otherwise determine the
    // solver for the entire geometry. Use the median of independent batches.
    constexpr int launches=64;
    std::array<double,3> intervals;
    for (double& us:intervals) {
      t0.record();
      for (int i=0;i<launches;++i) cas_empty<<<1,1>>>();
      t1.record();
      check(cudaEventSynchronize(t1.t));
      us=t1.since(t0)*1000./launches;
    }
    std::sort(intervals.begin(),intervals.end());
    hw.launch_us=intervals[intervals.size()/2];
    // A small square FP64 probe also provides a rate for plain CUDA.
    int r=std::min(1024,int(std::sqrt(double(std::min({panel.count,bytes/8,lo.count})))));
    const double one=1.,zero=0.;
    auto product=[&] {
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,r,r,r,&one,lo.p,r,lx.p,r,&zero,panel.p,r));
    };
    product();
    t0.record();
    product();
    t1.record();
    check(cudaEventSynchronize(t1.t));
    ms=t1.since(t0);
    if (ms>0) hw.fp64=2.*r*r*r/(ms*1e6);
#ifdef BAGEL_GEMMUL8_PACKED
    // Use the same input type, accumulator and API as the residue products.
    int d=std::min(2048,r*2)/128*128;
    if (ozaki && d>=256 && size_t(d)*d*sizeof(int)<=panel.count*sizeof(double)) {
      const int one_i=1,zero_i=0;
      auto integer=[&]() {
        return cublasGemmStridedBatchedEx(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,d,d,d,
            &one_i,lo.p,CUDA_R_8I,d,0,lx.p,CUDA_R_8I,d,0,&zero_i,panel.p,CUDA_R_32I,d,0,
            1,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT);
      };
      if (integer()==CUBLAS_STATUS_SUCCESS) {
        t0.record();
        for (int i=0;i<4;++i) check(integer());
        t1.record();
        check(cudaEventSynchronize(t1.t));
        ms=t1.since(t0);
        if (ms>0) hw.int8=8.*d*d*d/(ms*1e6);
      }
    }
#endif
    const DeviceRates sample{hw.sm,hw.bandwidth,hw.fp64,hw.int8,hw.launch_us,hw.l2};
    device_rates(device,&sample);
    std::cout << "  CUDA_CAS_DEVICE sm=" << hw.sm << " l2_bytes=" << hw.l2
              << " copy_GBs=" << hw.bandwidth << " fp64_GFLOPs=" << hw.fp64
              << " int8_GOPs=" << hw.int8 << " launch_us=" << hw.launch_us
              << " launch_min_us=" << intervals.front() << " launch_max_us=" << intervals.back() << std::endl;
  }
#ifdef BAGEL_GEMMUL8
  oz2::Ops ops;
  bool ozaki = false;
  // Probes belong to the phase in which they ran. Count completed Ozaki
  // products separately, including later uses of a cached selection.
  const char* phase="";
  size_t phase_halves=0, phase_dense=0;
  void log_phase() {
    if (ozaki && iteration_moduli)
      planning_log << "  CUDA_CAS_USAGE" << phase << " mods=" << mods
                   << " ozaki_half=" << phase_halves << " ozaki_dense=" << phase_dense << '\n';
  }
  void switch_phase(int count,const char* next) {
    log_phase();
    phase_halves=phase_dense=0;
    phase=next;
    reset_reduction();
    warm=false;
    mods=orbital_moduli=count;
    ops.w=ops.h=ops.k=mods;
  }
  // Measure both paths once per actual GEMM shape. The two exchange
  // reductions have the same shape, so the accumulating call can reuse
  // the overwrite call's choice without touching its input.
  struct Rate {
    const char* phase="";
    int moduli=18, sample_m=0, sample_k=0;
    float native_ms = 0, tensor_ms = 0;
    bool tensor() const { return tensor_ms > 0 && tensor_ms < native_ms; }
  };
  using Shape = std::tuple<bool,int,int,int,int>;
  std::map<Shape,Rate> rates;
#ifdef BAGEL_SOURCE_18
  // L is immutable and indexed by AO pair. Its 18-modulus row shifts
  // are reusable for every L W tile with an unsplit auxiliary dimension.
  Buffer<unsigned char> source_scale;
  bool source_planned=false, source_ready=false;
  size_t source_hits=0;
  void plan_source(int mb,int pitch) {
    source_planned=true;
    const size_t bytes=m*sizeof(int16_t);
    if (!pitch || hw.int8<=0 || traffic.live>=ops.limit || bytes>ops.limit-traffic.live) return;
    // Test a small slab of the actual tensor, retaining its leading
    // dimension and pitch. Both encodings fit in dead GEMM scratch.
    const size_t extent=std::max(size_t(32),2*hw.l2/(sizeof(double)*q));
    const int nr=int(std::min(size_t(mb),extent));
    const size_t plane=oz2::gm::common::padding(nr)*pitch;
    const size_t code=18*plane+oz2::gm::common::padding(nr)*sizeof(int16_t);
    if (2*code+sizeof(int)>ops.work.count || !try_cache(source_scale,bytes)) return;
    auto ref=ops.work.p, alt=ref+code;
    auto flag=reinterpret_cast<int*>(alt+code);
    auto regular=[&] {
      oz2::gm::common::matptr_t<int8_t,false> low{reinterpret_cast<int8_t*>(ref)};
      auto shift=reinterpret_cast<int16_t*>(ref+18*plane);
      oz2::gm::scaling::fast::scaling<double,oz2::i8,18>(nullptr,CUBLAS_OP_N,CUBLAS_SIDE_LEFT,
          nr,q,tri.p,m,low,pitch,plane,shift);
    };
    auto candidate=[&](bool ready) {
      oz2::dn18::encode(tri.p,int(m),nr,q,pitch,alt,reinterpret_cast<int16_t*>(source_scale.p),ready);
    };
    regular(); candidate(false);
    Timer start,mid,end;
    start.record(); regular(); mid.record(); candidate(true); end.record();
    check(cudaMemsetAsync(flag,0,sizeof(int)));
    oz2::dn18::compare<<<(nr*(pitch/4)+255)/256,256>>>(reinterpret_cast<unsigned*>(ref),
        reinterpret_cast<unsigned*>(alt),nr,pitch/4,int(plane/4),flag);
    check(cudaGetLastError());
    int mismatch=0;
    check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
    const float library=mid.since(start), cached=end.since(mid);
    if (mismatch || !(cached>0 && cached<library)) source_scale.clear();
    planning_log << "  CUDA_CAS_SOURCE pilot_rows=" << nr << " pitch=" << pitch
                 << " library_ms=" << library << " cached_ms=" << cached << " mismatch=" << mismatch
                 << " selected=" << (source_scale.p ? "dp4a" : "library") << std::endl;
  }
#endif
  // Bound INT32 reductions and cap the size of each encoded panel.
  // Retile for the available workspace before writing any output.
  bool tensor_gemm(bool trans, int rows, int cols, int depth, double alpha,
                   const double* x, const double* y, double beta, double* dst,
                   int full_rows, int full_depth) {
    const double one=1.;
    const int ld = trans ? full_depth : full_rows;
    int kb=std::min(depth,65536);
    auto tile=plan::encoding_tile(rows,cols,kb);
    if (!tile.rows) return false;
    int mb=tile.rows,nb=tile.cols;
    auto multiply = [&](int i,int j,int r,int nr,int nc,int nk,void* work,void* code=nullptr) {
      return gemmul8::gemm<double>(blas.h,trans?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,nr,nc,nk,
          &alpha,x+(trans ? size_t(i)*ld+r : size_t(r)*ld+i),ld,y+size_t(j)*full_depth+r,full_depth,
          r ? &one : &beta,dst+size_t(j)*full_rows+i,full_rows,mods,true,work,code,nullptr,
          code!=nullptr,false,code!=nullptr,false);
    };
    for (;;) {
      size_t bytes=size_t(multiply(0,0,0,mb,nb,kb,nullptr).at(0));
      // CI/Schur allocations can exhaust the allowance after DF planning.
      // A tile that fits the workspace already owned needs no new bytes.
      // The optional AO-pair contraction may retile, never grow scratch.
      const bool optional=x==tri.p && y==rhs.p;
      if (bytes && (bytes<=ops.work.count || (!optional && traffic.live<ops.limit &&
                    bytes-ops.work.count<=ops.limit-traffic.live))) {
        ops.work.resize(bytes);
        break;
      }
      int& largest=mb>=kb && mb>=nb ? mb : (kb>=nb ? kb : nb);
      if (!(largest/=2)) return false;
    }
#ifdef BAGEL_SOURCE_18
    bool source=width && mods==18 && !trans && x==tri.p && rows==int(m) && full_rows==rows &&
                depth==q && full_depth==depth && kb==q;
    if (source && !source_planned) {
      auto sizes=multiply(0,0,0,mb,nb,kb,nullptr);
      plan_source(mb,oz2::encoding_stride(q,mb,18,size_t(sizes.at(1)),true));
    }
    source=source && source_scale.p;
#endif
    for (int i=0;i<rows;i+=mb)
      for (int j=0;j<cols;j+=nb)
        for (int r=0;r<depth;r+=kb) {
          int nr=std::min(mb,rows-i), nc=std::min(nb,cols-j), nk=std::min(kb,depth-r);
          auto sizes=multiply(i,j,r,nr,nc,nk,nullptr);
          if (size_t(sizes.at(0))>ops.work.count)
            throw runtime_error("Unexpected Ozaki II tail workspace");
#ifdef BAGEL_SOURCE_18
          if (source) {
            int pitch=oz2::encoding_stride(q,nr,18,size_t(sizes.at(1)),true);
            if (pitch) {
              size_t code=oz2::gm::common::padding(nr)*(18*size_t(pitch)+sizeof(int16_t));
              auto saved=reinterpret_cast<int16_t*>(source_scale.p)+i;
              oz2::dn18::encode(x+i,ld,nr,q,pitch,ops.work.p,saved,source_ready);
              multiply(i,j,r,nr,nc,nk,ops.work.p+code,ops.work.p);
              continue;
            }
            source=false;
          }
#endif
          multiply(i,j,r,nr,nc,nk,ops.work.p);
        }
#ifdef BAGEL_SOURCE_18
    if (source) {
      if (source_ready) ++source_hits;
      source_ready=true;
    }
#endif
    check(cudaGetLastError());
    return true;
  }
  Buffer<int> amap;
  Buffer<int16_t> shifts;
  // Every phase changes the encoding. Reuse the same exponent buffer.
  bool warm=false;
  // The packed half-transform never reads panel. Between pair updates
  // the panel can hold the invariant residue planes of L_O instead.
  bool encoded_lo=false;
#ifdef BAGEL_CAS_FUSED_EPILOGUE
  oz2::project::Route projected;
#endif
  bool project_cached() {
    const int qo=q*o;
#ifdef BAGEL_CAS_FUSED_EPILOGUE
    // The exponent vector and the IMMA fragment layout depend on the
    // current count. Replan only on a count change, not on orbital updates.
    if (projected.moduli!=mods) {
      projected.reset(mods);
      encoded_lo=false;
    }
#endif
    if (!width || n<32) return false;
    const double one=1., zero=0.;
    auto call=[&](void* work,void* data,bool reuse) {
      return gemmul8::gemm<double>(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,qo,o,n,&one,
          lo.p,qo,trial.p,n,&zero,projection(),qo,mods,true,work,data,nullptr,true,false,reuse,false);
    };
    auto sizes=call(nullptr,nullptr,false);
    size_t bytes=size_t(sizes.at(1)), total=size_t(sizes.at(0));
    if (!bytes || bytes>panel.count*sizeof(double) || total<bytes || total-bytes+512>ops.work.count)
      return false;
#ifdef BAGEL_CAS_FUSED_EPILOGUE
    auto probe=[&]<unsigned Count>() {
      return projected.run<Count,Timer>(blas.h,n,q,o,c,lo.p,trial.p,panel.p,bytes,ops.work.p,ops.work.count,
          projection(),permutation(),lx.p,encoded_lo,direct_cc,
          [&](bool reuse){ call(ops.work.p,panel.p,reuse); },planning_log);
    };
    if ((mods==14 && probe.operator()<14>()) || (mods==18 && probe.operator()<18>())) {
      check(cudaGetLastError());
      encoded_lo=true;
      return true;
    }
#endif
    call(ops.work.p,panel.p,encoded_lo);
    check(cudaGetLastError());
    encoded_lo=true;
    return true;
  }
#include <src/multi/casscf/cuda/df/reduce.cuh>
#ifdef BAGEL_GEMMUL8_PACKED
#include <src/multi/casscf/cuda/df/schedule.cuh>
#endif
  void transform_ozaki(int k) {
    const double one=1., zero=0.;
    for (int start=0; start<n;) {
      int b = std::min({batch, n-start, std::max(1,131072/q)});
      for (;;) {
        int rows = q*b;
        ops.tmp.resize(size_t(rows)*k);
        cas_rows<<<dim3((n+31)/32,(q+31)/32,b),dim3(32,8)>>>(tri.p,panel.p,q,n,start);
        check(cudaGetLastError());
        if (ops.run([&](void* work) {
              return gemmul8::gemm<double>(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,k,n,&one,
                  panel.p,n,trial.p,n,&zero,ops.tmp.p,rows,mods,true,work);
            })) break;
        b /= 2;
        if (!b) throw runtime_error("Insufficient CUDA CASSCF Ozaki workspace");
      }
      cas_reorder<<<dim3(k,b),256>>>(ops.tmp.p,lx.p+size_t(start)*q*k,q,k);
      check(cudaGetLastError());
      start += b;
    }
    ++halves;
  }
#endif
  void dense(bool trans,int rows,int cols,int depth,double alpha,
             const double* x,const double* y,double beta,double* dst) {
    if (host_triangle && x==tri.p) {
      // L^T W writes disjoint pair rows. L D reduces over pairs, so only
      // its first panel may apply the caller's beta to the destination.
      if (width || (trans ? (rows!=int(m) || depth!=q) : (rows!=q || depth!=int(m))))
        throw runtime_error("Invalid streamed DF projection");
      const double one=1.;
      for (size_t first=0;first<m;) {
        const int count=int(std::min(m-first,tri.count/q));
        tri.upload(host_triangle+first*q,size_t(count)*q);
        if (trans)
          check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,count,cols,q,
                            &alpha,tri.p,q,y,q,&beta,dst+first,rows));
        else
          check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,cols,count,
                            &alpha,tri.p,q,y+first,depth,first ? &one : &beta,dst,q));
        first+=count;
      }
      return;
    }
    auto native = [&](int h,int k) {
      check(cublasDgemm(blas.h,trans?CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,h,cols,k,
                        &alpha,x,trans?depth:rows,y,depth,&beta,dst,rows));
    };
#ifdef BAGEL_GEMMUL8
    if (ozaki && cols>1 && depth>=32) {
      bool cacheable=!trans && x==lo.p && y==trial.p && dst==projection();
      auto tensor = [&](int h,int k){
        if (trans && h==rows && k==depth && reduce_cached(rows,cols,depth,alpha,x,y,beta,dst)) return true;
        if (cacheable && h==rows && project_cached()) return true;
        return tensor_gemm(trans,h,cols,k,alpha,x,y,beta,dst,rows,depth);
      };
      Shape key(trans,rows,cols,depth,mods);
      auto pos=rates.find(key);
      if (pos==rates.end() && beta==0.) {
        // Probe a few waves, retaining the real strides and panel shape.
        // Never time a partial product over a live accumulation.
        // Bound the FP64 sample to about two milliseconds at the
        // calibrated rate. A transposed A must keep its full leading
        // dimension, so sample k there and rows for a normal A.
        int h=rows,k=trans ? std::min(65536,depth) : depth;
        if (hw.fp64>0) {
          const double extent=hw.fp64*1.e6/(double(cols)*(trans ? rows : depth));
          const int wave=256*std::max(1,hw.sm);
          const int limit=256*std::max(4,int(std::min(double(wave),extent)/256));
          if (trans) k=std::min(k,limit);
          else if (rows>2*limit) h=limit;
        }
        Timer begin,mid,end;
        begin.record();
        native(h,k);
        mid.record();
        bool ran=tensor(h,k);
        end.record();
        check(cudaEventSynchronize(end.t));
        auto& rate=rates[key];
        rate.phase=phase;
        rate.moduli=mods;
        rate.sample_m=h;
        rate.sample_k=k;
        rate.native_ms=mid.since(begin);
        if (ran) rate.tensor_ms=end.since(mid);
#ifdef BAGEL_CAS_FUSED_EPILOGUE
        // Amortize a full projection probe over one cold and one warm
        // direction, excluding the other layouts and correctness checks.
        if (ran && cacheable && h==rows && projected.moduli==mods && projected.cold_ms>0)
          rate.tensor_ms=.5f*(projected.cold_ms+projected.warm_ms);
#endif
        double work=2.*h*cols*k/1e6;
        if (rate.native_ms>0) hw.fp64=std::max(hw.fp64,work/rate.native_ms);
        if (rate.tensor_ms>0) hw.ozaki=std::max(hw.ozaki,work/rate.tensor_ms);
        if (h==rows && k==depth && (!ran || rate.tensor())) {
          if (iteration_moduli && ran) ++phase_dense;
          return;
        }
        pos=rates.find(key);
      }
      if (pos!=rates.end() && pos->second.tensor() && tensor(rows,depth)) {
        if (iteration_moduli) ++phase_dense;
        return;
      }
    }
#endif
    native(rows,depth);
  }
  bool direct_cc=false;
  size_t steps = 0, halves = 0;
  // Record a warm sample periodically. The existing blocking result copy
  // completes the events without adding synchronization inside a response.
  std::unique_ptr<Timer[]> telemetry;
  size_t samples=0;
  double stage_ms[5]={};
  double first_ms=0, warm_ms=0;
  void transform(int k) {
    if (host_triangle) {
      // A single copy per auxiliary stripe. Its complete AO square fits
      // the expansion panel. Strided GEMM writes directly to L(Q,k,AO).
      const double one=1.,zero=0.;
      const size_t stripe=panel.count/(size_t(n)*n);
      for (int first=0;first<q;) {
        const int rows=int(std::min(size_t(q-first),stripe));
        const size_t row_bytes=size_t(rows)*sizeof(double);
        check(cudaMemcpy2D(tri.p,row_bytes,host_triangle+first,size_t(q)*sizeof(double),
                           row_bytes,m,cudaMemcpyHostToDevice));
        traffic.h2d+=m*row_bytes;
        cas_expand<<<dim3(n,n),256>>>(tri.p,panel.p,rows,n,0);
        check(cudaGetLastError());
        check(cublasDgemmStridedBatched(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,k,n,
            &one,panel.p,rows,static_cast<long long>(rows)*n,trial.p,n,0,
            &zero,lx.p+first,q,static_cast<long long>(q)*k,n));
        first+=rows;
      }
      ++halves;
      return;
    }
#ifdef BAGEL_GEMMUL8
#ifdef BAGEL_GEMMUL8_PACKED
    if (width) {
      if (!prefer_native(k)) {
        packed(k);
        if (iteration_moduli) ++phase_halves;
        return;
      }
      for (int start=0;start<q;start+=width) {
        int b=std::min(q-start,width);
        native_aux(start,b,k);
        oz2::transpose_blocks<<<dim3((n+31)/32,(b+31)/32,k),dim3(32,8)>>>(ops.tmp.p,lx.p+start,n,q,b);
        check(cudaGetLastError());
      }
      ++halves;
      return;
    }
#endif
    if (ozaki) {
      transform_ozaki(k);
      if (iteration_moduli) ++phase_halves;
      return;
    }
#endif
    const double one = 1., zero = 0.;
    for (int start = 0; start < n; start += batch) {
      int b = std::min(n-start, batch);
      cas_expand<<<dim3(n,b),256>>>(tri.p, panel.p, q, n, start);
      check(cudaGetLastError());
      check(cublasDgemmStridedBatched(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, q,k,n,
          &one, panel.p,q, static_cast<long long>(q)*n, trial.p,n,0, &zero,
          lx.p+size_t(start)*q*k,q, static_cast<long long>(q)*k,b));
    }
    ++halves;
  }
  // Use existing response buffers before any orbitals have been loaded.
  // Each raw AO column contributes exactly its upper triangle.
  void whiten(const double* raw, const double* metric, double* host_copy) {
    if (size_t(q)*q>lo.count) throw runtime_error("CUDA CASSCF metric exceeds orbital workspace");
    lo.upload(metric,size_t(q)*q);
    const double one=1.,zero=0.;
    // Stream triangular rows into alternating regions of the existing
    // scratch buffer. The default stream owns GEMMul8 and the transpose.
    // An event protects each region until its last GEMM has read it.
    struct Upload {
      cudaStream_t s{};
      ~Upload() { if (s) cudaStreamDestroy(s); }
    } upload;
    Timer copied,used[2];
    size_t capacity=std::min(panel.count,lx.count)/q;
    if (panel.count/q/2>=size_t(n) && m>size_t(n)*2) {
      check(cudaStreamCreateWithFlags(&upload.s,cudaStreamNonBlocking));
      capacity=std::min({capacity,panel.count/q/2,std::max(size_t(n),size_t(16384))});
    }
    int slot=0;
    for (int first=0;first<n;) {
      size_t base=triangle(first);
      double* input=panel.p+slot*capacity*q;
      if (upload.s) check(cudaStreamWaitEvent(upload.s,used[slot].t,0));
      int last=first;
      while (last<n && triangle(last+1)-base<=capacity) {
        size_t bytes=size_t(q)*(last+1)*sizeof(double);
        check(cudaMemcpyAsync(input+(triangle(last)-base)*q,raw+size_t(last)*n*q,
                              bytes,cudaMemcpyHostToDevice,upload.s));
        traffic.h2d+=bytes;
        ++last;
      }
      if (upload.s) {
        check(cudaEventRecord(copied.t,upload.s));
        check(cudaStreamWaitEvent(nullptr,copied.t,0));
      }
      int cols=int(triangle(last)-base);
      double* dst=width ? lx.p : (host_triangle ? tri.p : tri.p+base*q);
#ifdef BAGEL_GEMMUL8
      if (ozaki && q<=65536)
        ops.whiten(blas.h,false,q,cols,lo.p,input,dst);
      else
#endif
        check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,cols,q,&one,lo.p,q,input,q,&zero,dst,q));
      if (upload.s) {
        used[slot].record();
        slot^=1;
      }
      if (host_copy) {
        size_t bytes=size_t(q)*cols*sizeof(double);
        check(cudaMemcpy(host_copy+base*q,dst,bytes,cudaMemcpyDeviceToHost));
        traffic.d2h+=bytes;
      }
      if (width)
        check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,cols,q,&one,dst,q,&zero,dst,q,tri.p+base,int(m)));
      first=last;
    }
  }
  void adopt(double* host_copy) {
    const double one=1.,zero=0.;
    if (lease.whitened) {
      // No second whitening, no full-sized temporary and no host staging.
      if (width)
        check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,int(m),q,&one,lease.raw,q,
                          &zero,lease.raw,q,tri.p,int(m)));
      else
        check(cudaMemcpyAsync(tri.p,lease.raw,m*q*sizeof(double),cudaMemcpyDeviceToDevice));
    } else if (lease.packed) {
      cas_adopt_white<<<dim3(n,std::min(q,65535)),256>>>(lease.packed,lease.map,lease.stride,
                                                        tri.p,n,q,m,width!=0);
      check(cudaGetLastError());
      if (lease.packed_owner) {
        check(cudaStreamSynchronize(nullptr));
        const size_t before=traffic.live;
        lease.packed_owner.reset();
        lease.packed=nullptr;
        lease.map=nullptr;
        size_t free,total;
        check(cudaMemGetInfo(&free,&total));
        // Keep the absolute cap. Releasing the RHF planes reduces live,
        // making the same bytes available to subsequent optional caches.
        const size_t released=before>traffic.live ? before-traffic.live : 0;
        allocation_limit=std::min(allocation_limit,traffic.live+free);
#ifdef BAGEL_GEMMUL8
        if (ozaki) ops.limit=allocation_limit;
#endif
        planning_log << "  CUDA_CAS_LEASE_RELEASE bytes=" << released << '\n';
      }
    } else {
      // Streaming RHF may have discarded some whitened planes. Transform
      // the resident triangle in place in our output layout, without host
      // staging. A transposed consumer reuses the idle response slab.
#ifdef BAGEL_GEMMUL8
      bool saved=false;
#endif
      for (size_t first=0;first<m;) {
        const int cols=int(std::min(m-first,lx.count/q));
        const auto input=lease.raw+first*q;
        auto dst=width ? lx.p : tri.p+first*q;
#ifdef BAGEL_GEMMUL8
        if (ozaki && q<=65536)
          ops.whiten(blas.h,false,q,cols,lease.metric,input,dst,&saved);
        else
#endif
          check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,q,cols,q,&one,
                            lease.metric,q,input,q,&zero,dst,q));
        if (width)
          check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,cols,q,&one,dst,q,&zero,dst,q,tri.p+first,int(m)));
        first+=cols;
      }
    }
    if (host_copy) {
      if (width) {
        for (size_t first=0;first<m;) {
          const int cols=int(std::min(m-first,lx.count/q));
          check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,q,cols,&one,tri.p+first,int(m),
                            &zero,tri.p+first,int(m),lx.p,q));
          lx.download(host_copy+first*q,size_t(cols)*q);
          first+=cols;
        }
      } else tri.download(host_copy,m*q);
    }
    std::cout << "  CUDA_CAS_LEASE raw_bytes=" << m*q*sizeof(double)
              << " packed_reuse=" << (lease.stride>0) << " host_copy=" << bool(host_copy)
              << " prewhitened=" << lease.whitened << std::endl;
  }
 public:
#include <src/multi/casscf/cuda/df/active.cuh>
#include <src/multi/casscf/cuda/df/raw_methods.cuh>
  const plan::Hardware& hardware() const override { return hw; }
  bool fast_preconditioner() const override { return mods==14; }
  bool streamed() const override { return host_triangle!=nullptr; }
  ResidentCasDF(int device, double fraction, int q_, int n_, int c_, int a_, bool use_ozaki,
                const double* host, const double* metric, double* host_copy,CasDFLease input_lease,
                CasDFHostStore spill, bool fast)
      : q(q_), n(n_), c(c_), a(a_),
        o(plan::valid_df_dimensions(n,q,c,a) ? c+a : 0), m(o ? size_t(n)*(n+1)/2 : 0),
        setup_moduli(gpu::ozaki::Policy::critical),
        iteration_moduli(fast ? 14 : gpu::ozaki::Policy::correction),
        orbital_moduli(setup_moduli), mods(setup_moduli) {
    if (!(fraction > 0 && fraction <= 1) || !o)
      throw runtime_error("Invalid CUDA CASSCF dimensions or memory fraction");
    lease=std::move(input_lease);
    if (lease.owner || lease.raw || lease.metric || lease.packed || lease.map || lease.packed_owner || lease.whitened) {
      if (!lease.owner || !lease.raw || (lease.whitened ? (lease.metric || lease.packed) : !lease.metric) ||
          lease.device!=device || lease.q!=q || lease.n!=n ||
          bool(lease.packed)!=bool(lease.map) || (lease.packed && (lease.stride<=0 || size_t(lease.stride)>m+1)) ||
          (!lease.packed && (lease.packed_owner || lease.stride)) ||
          cas_df_min_bytes(q,n,c,a)==std::numeric_limits<size_t>::max())
        throw runtime_error("Invalid RHF to CASSCF DF lease");
      raw_half.block=RawHalf::initial_block;
    } else if (!host) throw runtime_error("Missing host or device CASSCF DF tensor");
    check(cudaSetDevice(device));
    check(cublasCreate(&blas.h));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    // The RHF lease is already excluded from cudaMemGetInfo's free count.
    // Apply the requested fraction once to the joint capacity, then pay
    // for both the geometry-lifetime and the transient RHF buffers.
    const size_t held=lease.raw ? (m+(lease.metric ? size_t(q) : 0)+lease.stride)*q*sizeof(double)
        + (lease.map ? size_t(n)*n*sizeof(int) : 0) : 0;
    const size_t budget=MemoryBudget{free,total}.remaining(fraction,held)/sizeof(double);
    const size_t cap=held+budget*sizeof(double);
    if (!budget && held) throw CasDFCapacity("RHF DF lease exceeds CUDA CASSCF memory budget");
    allocation_limit=traffic.live+budget*sizeof(double);
    if (lease.raw)
      planning_log << "  CUDA_CAS_BUDGET limit_bytes=" << cap << " lease_bytes=" << held
                   << " available_bytes=" << budget*sizeof(double) << '\n';
    auto layout=plan::resident_layout(n,q,c,a,budget,use_ozaki);
    if (!layout.batch && !lease.raw && spill.triangle) {
      const bool present=spill.triangle->size()==m*q;
      layout=plan::streamed_layout(n,q,c,a,budget,present ? m*q*sizeof(double) : spill.bytes);
      if (layout.batch) {
        if (metric) {
          if (!present) spill.triangle->resize(m*q);
          host_triangle=spill.triangle->data();
        } else {
          host_triangle=host; // already whitened and owned by PackedWhitenedDF
        }
        planning_log << "  CUDA_CAS_STREAM reason=memory host_bytes=" << m*q*sizeof(double)
                     << " panel_bytes=" << layout.panel*sizeof(double) << '\n';
      }
    }
    if (!layout.batch)
      throw CasDFCapacity("Insufficient memory for CASSCF DF panels and response cache");
#ifdef BAGEL_GEMMUL8
    ozaki=layout.ozaki;
    if (iteration_moduli) phase=" phase=setup";
    ops.w=ops.h=ops.k=orbital_moduli;
    if (ozaki) ops.limit=allocation_limit;
#else
    if (use_ozaki) throw runtime_error("CUDA CASSCF requires GEMMul8 for Ozaki II");
#endif
    const size_t qo=size_t(q)*o, aa=size_t(a)*a;
    storage=layout.storage;
    batch=layout.batch;
    bw=layout.source_batch;
    densities.resize(aa+aa*aa);
    tri.resize(host_triangle ? layout.panel : m*q);
    panel.resize(layout.panel);
    trial.resize(size_t(n)*o);
    result.resize(size_t(n)*o);
    lx.resize(qo*n);
    lo.resize(qo*n);
    rhs.resize(qo*o);
    tmp.resize(storage.tmp);
    swapped.resize(storage.swapped);
    planning_log << "  CUDA_CAS_STORAGE reuse_p=" << storage.reuse_p
                 << " reuse_s=" << storage.reuse_s << " saved_bytes=" << layout.saved*sizeof(double)
                 << " slot_bytes=" << storage.slot*sizeof(double) << '\n';
    calibrate(device);
#ifdef BAGEL_GEMMUL8_PACKED
    if (ozaki) plan_packed();
#endif
    if (host_triangle) {
      if (metric) whiten(host,metric,spill.triangle->data());
      if (host_copy && host_copy!=host_triangle) std::copy_n(host_triangle,m*q,host_copy);
    } else if (lease.raw) {
      adopt(host_copy);
    } else if (metric) {
      whiten(host,metric,host_copy);
    } else if (width) {
      const double one=1.,zero=0.;
      for (size_t first=0;first<m;) {
        int cols=int(std::min(m-first,panel.count/q));
        panel.upload(host+first*q,size_t(cols)*q);
        check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,cols,q,&one,panel.p,q,&zero,panel.p,q,
                          tri.p+first,int(m)));
        first+=cols;
      }
    } else
      tri.upload(host,m*q);
    std::cout << "  CUDA_CASSCF "
#ifdef BAGEL_GEMMUL8
              << (ozaki ? "OzakiII-"+std::to_string(orbital_moduli)+" trial_moduli="+std::to_string(orbital_moduli) : "FP64")
#else
              << "FP64"
#endif
              << " df_bytes=" << tri.count*sizeof(double)
              << " streamed=" << streamed()
              << " cache_bytes=" << (layout.fixed+layout.panel)*sizeof(double)
              << " ao_panel=" << batch << " source_panel=" << bw << " packed_aux=" << width << std::endl;
  }
  void begin_iterations() override {
#ifdef BAGEL_GEMMUL8
    if (!ozaki || !iteration_moduli) return;
    switch_phase(iteration_moduli," phase=iteration");
    std::cout << "  CUDA_CAS_PHASE setup_moduli=" << setup_moduli
              << " iteration_moduli=" << orbital_moduli << " trial_moduli=" << orbital_moduli << std::endl;
#endif
  }
  bool begin_correction() override {
#ifdef BAGEL_GEMMUL8
    if (ozaki && mods==14) {
      switch_phase(gpu::ozaki::Policy::correction," phase=correction");
      return true;
    }
#endif
    return false;
  }
  void begin_pt2() override {
#ifdef BAGEL_GEMMUL8
    if (ozaki && iteration_moduli) switch_phase(setup_moduli," phase=pt2");
#endif
  }
  ~ResidentCasDF() override {
    // Shared counters include CI and any downstream work before handoff
    // release. These are lifetime deltas, not disjoint per-kernel totals.
    if (traffic.h2d>=initial_traffic.h2d && traffic.d2h>=initial_traffic.d2h)
      std::cout << "  CUDA_CAS_TRAFFIC scope=lease_lifetime h2d_bytes=" << traffic.h2d-initial_traffic.h2d
                << " d2h_bytes=" << traffic.d2h-initial_traffic.d2h
                << " job_peak_bytes=" << traffic.peak << std::endl;

#ifdef BAGEL_GEMMUL8
    log_phase();
#endif
    std::cout << planning_log.str();
    if (orbital_calls) std::cout << "  CUDA_CAS_HESSIAN steps=" << orbital_calls
        << " fused=" << finish_hits << " updates=" << orbital_updates << " uploads=" << orbital_uploads << " cache_bytes=" << orbital_storage.count << std::endl;
    std::cout << "  CUDA_CAS_RAW_HITS " << raw_half.hits << " rotations=" << raw_half.rotations
              << " core=" << core_calls << " eri=" << raw_half.second_hits << " staged=" << raw_half.staged << " projections=" << fock_projections << " active=" << active_builds << std::endl;
    if (raw_half.deferred_writes)
      std::cout << "  CUDA_CAS_DEFERRED writes=" << raw_half.deferred_writes
                << " downloads=" << raw_half.materializations
                << " saved_bytes=" << (raw_half.deferred_writes-raw_half.materializations)*raw_half.deferred.count
                << std::endl;
#ifdef BAGEL_SOURCE_18
    if (source_planned) std::cout << "  CUDA_CAS_SOURCE_REUSE hits=" << source_hits
                                  << " cached_bytes=" << source_scale.count << std::endl;
#endif
#ifdef BAGEL_CAS_FUSED_EPILOGUE
    if (projected.planned) std::cout << "  CUDA_CAS_PROJECT_HITS " << projected.hits << std::endl;
#endif
    if (samples) {
      std::cout << "  CUDA_CAS_PROFILE samples=" << samples << " first_ms=" << first_ms
                << " warm_mean_ms=" << warm_ms/(steps-1);
      const char* labels[]={"half","term2","project","swap","term1"};
      for (int i=0;i<5;++i) std::cout << " " << labels[i] << "_ms=" << stage_ms[i]/samples;
      std::cout << std::endl;
    }
#ifdef BAGEL_GEMMUL8
#ifdef BAGEL_GEMMUL8_PACKED
#ifdef BAGEL_CAS_ORBITAL_IMMA
    if (orbital_hits14 || orbital_hits18)
      std::cout << "  CUDA_CAS_ORBITAL_HITS " << orbital_hits14+orbital_hits18
                << " mods14=" << orbital_hits14 << " mods18=" << orbital_hits18 << std::endl;
#endif
#endif
    log_reduction(std::cout);
    for (const auto& entry : rates) {
      const auto& shape=entry.first;
      const auto& rate=entry.second;
      std::cout << "  CUDA_CAS_GEMM trans=" << std::get<0>(shape)
                << " m=" << std::get<1>(shape) << " n=" << std::get<2>(shape)
                << " k=" << std::get<3>(shape) << " sample_m=" << rate.sample_m
                << " sample_k=" << rate.sample_k << " native_ms=" << rate.native_ms
                << " ozaki_ms=" << rate.tensor_ms
                << " selected=" << (rate.tensor() ? "ozaki"+std::to_string(rate.moduli) : "fp64")
                << rate.phase << std::endl;
    }
#endif
    std::cout << "  CUDA_CASSCF half_transforms=" << halves << " exchange_trials=" << steps << std::endl;
  }
  void half(const double* x, int ld, int k, double* out) override {
    if (ld < n || k < 1 || k > o) throw runtime_error("Invalid CUDA CAS half-transform");
    staged_operand=false;
    check(cudaMemcpy2D(trial.p,n*sizeof(double),x,ld*sizeof(double),n*sizeof(double),k,cudaMemcpyHostToDevice));
    traffic.h2d+=size_t(n)*k*sizeof(double);
    transform(k);
    lx.download(out,size_t(q)*n*k);
  }
#ifdef BAGEL_GEMMUL8
  // The triangular reconstruction has a separate CUDA module. For a small
  // Gram update use the calibrated native rate to avoid loading it and
  // encoding both sides of a short product. Scale the crossover in time.
  bool tensor_gram(int k) const {
    return ozaki && (hw.fp64<=0 || double(n)*n*q*k > 2.e6*hw.fp64);
  }
#endif
  void gram(int k, double factor, double* fock) override {
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    const double one=1.;
    size_t nn = size_t(n)*n;
#ifdef BAGEL_GEMMUL8
    if (tensor_gram(k)) {
      ops.k=orbital_moduli;
      ops.gram(blas.h,n,q*k,lx.p,panel.p,factor);
      lx.upload(fock,nn);
      cas_add_lower<<<dim3((n+31)/32,(n+7)/8),dim3(32,8)>>>(panel.p,lx.p,n);
      check(cudaGetLastError());
      lx.download(fock,nn);
      return;
    }
#endif
    panel.upload(fock,nn);
    check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,q*k,&factor,lx.p,q*k,lx.p,q*k,&one,panel.p,n));
    panel.download(fock,nn);
  }
  // Keep the compact Q,i,mu array until diagonal() uses it. Both buffers
  // have q*o*n elements, so ownership can be exchanged without copying.
  bool build_fock(const double* x, int k, double exchange, double coulomb,
                  double* fock, bool keep) override {
    if (k<1 || k>o || (keep && k!=c)) return false;
    const size_t nn=size_t(n)*n;
    const double one=1.,zero=0.;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    trial.upload(x,size_t(n)*k);
    stage_raw_tail();
    transform(k);
    if (keep) {
      raw_half.mirror=nullptr;
      std::swap(lo.p,lx.p);
      active_ready=false;
      pending_cc=pending_ca=pending_ac=false;
      closed_ready=true;
      raw_half.current_closed=raw_half.pending;
      prepared=false;
    }
    const double* h=keep ? lo.p : lx.p;
    if (coulomb!=0.) {
      check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,k,n,&coulomb,trial.p,n,&zero,trial.p,n,result.p,k));
      check(cublasDgemv(blas.h,CUBLAS_OP_N,q,k*n,&one,h,q,result.p,1,&zero,tmp.p,1));
    }
#ifdef BAGEL_GEMMUL8
    if (tensor_gram(k)) {
      ops.k=orbital_moduli;
      ops.gram(blas.h,n,q*k,h,panel.p,exchange);
    } else
#endif
      check(cublasDsyrk(blas.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,n,q*k,&exchange,h,q*k,&zero,panel.p,n));
    lx.upload(fock,nn);
    cas_add_lower<<<dim3((n+31)/32,(n+7)/8),dim3(32,8)>>>(panel.p,lx.p,n);
    if (coulomb!=0.) {
      dense(!width,int(m),1,q,one,tri.p,tmp.p,zero,panel.p);
      cas_add_packed<<<dim3((n+31)/32,(n+7)/8),dim3(32,8)>>>(panel.p,lx.p,n);
    }
    check(cudaGetLastError());
    lx.download(fock,nn);
    return true;
  }
  void copy_closed(double* out) override {
    if (!closed_ready) throw runtime_error("Missing CASSCF closed half transform");
    const size_t row=size_t(q)*c*sizeof(double);
    check(cudaMemcpy2D(out,row,lo.p,prepared ? size_t(q)*o*sizeof(double) : row,
                       row,n,cudaMemcpyDeviceToHost));
    traffic.d2h+=row*n;
  }
  void copy_ca(double* out) override {
    if (!pending_ca) throw runtime_error("Missing resident CA block");
    const size_t bytes=size_t(q)*c*a*sizeof(double);
    check(cudaMemcpy(out,rhs.p+size_t(q)*c*c,bytes,cudaMemcpyDeviceToHost));
    traffic.d2h+=bytes;
  }
  void diagonal(const double* lc, const double* v, int nv, double* vc,
                const double* occ, double* cc, double* ca, bool diagonal_cc) override {
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    const double one=1., zero=0.;
    int qc=q*c;
    if (nv<1 || nv>n-o) throw runtime_error("Invalid CUDA CASSCF virtual dimension");
    pending_cc=pending_ca=pending_ac=false;
    if (lc) {
      active_ready=false;
      lo.upload(lc,size_t(qc)*n);
      closed_ready=true;
    } else if (!closed_ready || prepared) {
      throw runtime_error("Missing compact CASSCF closed half transform");
    }
    prepared=false;
    // Extend L_C V to L_C [C A V] once while L_C is resident.
    int offset=occ ? o : 0;
    if (occ) panel.upload(occ,size_t(n)*o);
    check(cudaMemcpy(panel.p+size_t(n)*offset,v,size_t(n)*nv*sizeof(double),cudaMemcpyHostToDevice));
    traffic.h2d+=size_t(n)*nv*sizeof(double);
    result.upload(vc,size_t(c)*nv);
    dense(false,qc,offset+nv,n,one,lo.p,panel.p,zero,lx.p);
    if (occ) {
      if (diagonal_cc) {
        // Until pairs(), rhs is free. Save the contiguous CC/CA columns.
        const size_t bytes=size_t(qc)*sizeof(double);
        check(cudaMemcpyAsync(rhs.p,lx.p,bytes*(ca ? c : o),cudaMemcpyDeviceToDevice));
        check(cudaMemcpy2D(cc,q*sizeof(double),lx.p,(size_t(qc)+q)*sizeof(double),
                           q*sizeof(double),c,cudaMemcpyDeviceToHost));
        traffic.d2h+=bytes;
        pending_cc=true;
        pending_ca=!ca;
      } else lx.download(cc,size_t(qc)*c);
      if (ca) {
        const size_t bytes=size_t(qc)*a*sizeof(double);
        check(cudaMemcpy(ca,lx.p+size_t(qc)*c,bytes,cudaMemcpyDeviceToHost));
        traffic.d2h+=bytes;
      }
    }
    cas_diagonal<<<dim3(c,nv),256>>>(lx.p+size_t(qc)*offset,q,nv,result.p);
    check(cudaGetLastError());
    result.download(vc,size_t(c)*nv);
  }
  void sources(const double* w, int count, double* out) override {
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    const double one = 1., zero = 0.;
    for (int first=0; first<count; first+=bw) {
      int b = std::min(count-first,bw);
      tmp.upload(w+size_t(first)*q,size_t(q)*b);
      dense(!width,int(m),b,q,one,tri.p,tmp.p,zero,panel.p);
      cas_unpack_sources<<<dim3((n+31)/32,(n+7)/8,b),dim3(32,8)>>>(panel.p,lx.p,n,m);
      check(cudaGetLastError());
      lx.download(out+size_t(first)*n*n,size_t(n)*n*b);
    }
  }
  bool project_sources(const double* w, const double* virt, int nv,
                       const double* closed, double* vd, double* cd) override {
    const int count=c+2*a;
    if (nv<=0 || nv>n-o || size_t(count)*q>tmp.count) return false;
    auto pos=routes.find(nv);
    if (pos==routes.end()) {
      int io=int(std::min<size_t>(swapped.count/std::max(n,2*a),65535));
      int cap=int(std::min<size_t>(lx.count/m,io));
      auto best=plan::choose(hw,int(m),q,c,a,nv,panel.count,cap,io);
      pos=routes.emplace(nv,best).first;
      planning_log << "  CUDA_CAS_PATH virtual=" << ((best.left&1) ? "density" : "source")
                << " closed=" << ((best.left&2) ? "density" : "source")
                << " capacity=" << best.tile << " source_capacity=" << best.source_tile
                << " ozaki_GFLOPs=" << hw.ozaki
                << " estimates_ms";
      for (double cost:best.scores) planning_log << " " << cost/1e6;
      planning_log << std::endl;
    }
    const auto& path=pos->second;
    int cap=path.tile;
    if (!cap) return false;
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
#endif
    tmp.upload(w,size_t(q)*count);
    // The two paths use the same scratch. Do all D^T L first, then
    // reuse the union of L W panels for any remaining projections.
    auto project=[&](const double* coeff,int len,int first,int cols,double* out,bool left,int base) {
      const int limit=left ? cap : path.source_tile;
      int chunks=(len+limit-1)/limit, tile=(len+chunks-1)/chunks;
      double* density=lx.p;
      if (!left && size_t(tile)*m>lx.count) {
        const int end=(path.left&2) ? o : count;
        density=panel.p+m*(end-base);
      }
      for (int j=0; j<len; j+=tile) {
        int b=std::min(tile,len-j);
        swapped.upload(coeff+size_t(n)*j,size_t(n)*b);
        cas_pair_products<<<dim3(n,b),128>>>(swapped.p,n,m,density);
        check(cudaGetLastError());
        if (left) {
          dense(bool(width),q,b,int(m),1.,tri.p,lx.p,0.,panel.p);
          dense(true,b,cols,q,1.,panel.p,tmp.p+size_t(first)*q,0.,swapped.p);
        } else {
          dense(true,b,cols,int(m),1.,density,panel.p+m*(first-base),0.,swapped.p);
        }
        check(cudaMemcpy2D(out+j,size_t(len)*sizeof(double),swapped.p,size_t(b)*sizeof(double),
                           size_t(b)*sizeof(double),cols,cudaMemcpyDeviceToHost));
        traffic.d2h+=size_t(b)*cols*sizeof(double);
      }
    };
    if (path.left&1) project(virt,nv,0,o,vd,true,0);
    if (path.left&2) project(closed,c,c,2*a,cd,true,0);
    if (path.left!=3) {
      int base=(path.left&1) ? c : 0, end=(path.left&2) ? o : count;
      dense(!width,int(m),end-base,q,1.,tri.p,tmp.p+size_t(base)*q,0.,panel.p);
      if (!(path.left&1)) project(virt,nv,0,o,vd,false,base);
      if (!(path.left&2)) project(closed,c,c,2*a,cd,false,base);
    }
    return true;
  }
  void pairs(const double* lc, const double* la, const double* cc, const double* ca, const double* ac,
             const double* gamma, const double* rdm2, const double* aa_g, bool reuse_closed) override {
#ifdef BAGEL_GEMMUL8
    invalidate_reduction();
    pair_plan.previous=pair_plan.trials;
    pair_plan.trials=0;
#endif
    size_t qc = size_t(q)*c, qa = size_t(q)*a, qo = qc+qa;
    auto put = [qo](double* dst, const double* src, size_t rows, int cols) {
      check(cudaMemcpy2D(dst,qo*sizeof(double),src,rows*sizeof(double),rows*sizeof(double),cols,cudaMemcpyHostToDevice));
      traffic.h2d+=rows*cols*sizeof(double);
    };
    // A combined diagonal() already loaded the exact LC of this macro
    // step. Projecting sources never touches lo. Repack into the equally
    // sized trial slab and exchange the buffers without an extra allocation.
    if (reuse_closed) {
      if (!closed_ready || prepared) throw runtime_error("Missing compact closed DF pairs");
      check(cudaMemcpy2D(lx.p,qo*sizeof(double),lo.p,qc*sizeof(double),qc*sizeof(double),n,
                         cudaMemcpyDeviceToDevice));
      if (!la) {
        if (!active_ready) throw runtime_error("Missing resident active half");
        check(cudaMemcpy2D(lx.p+qc,qo*sizeof(double),lo.p+qc*n,qa*sizeof(double),
                           qa*sizeof(double),n,cudaMemcpyDeviceToDevice));
      }
      std::swap(lx.p,lo.p);
    } else {
      if (!lc || !la) throw runtime_error("Incomplete host CASSCF pair input");
      put(lo.p,lc,qc,n);
    }
    if (la) put(lo.p+qc,la,qa,n);
    active_ready=true;
    // The old X is dead and the compact LC/LA have moved to lo.
    // Use the first slot to assemble the invariant pair matrix.
    auto pairs=lx.p;
    auto unpack=[&](double* dst,const double* src,size_t rows,int cols) {
      check(cudaMemcpy2DAsync(dst,qo*sizeof(double),src,rows*sizeof(double),
                              rows*sizeof(double),cols,cudaMemcpyDeviceToDevice));
    };
    if (cc) put(pairs,cc,qc,c);
    else {
      if (!reuse_closed || !pending_cc || (!ca && !pending_ca))
        throw runtime_error("Missing resident closed pair blocks");
      unpack(pairs,rhs.p,qc,ca ? c : o);
    }
    if (ca) put(pairs+qo*c,ca,qc,a);
    else if (cc) throw runtime_error("Missing host CA block");
    if (ac) put(pairs+qc,ac,qa,c);
    else {
      if (!reuse_closed || !pending_ac) throw runtime_error("Missing resident AC block");
      unpack(pairs+qc,rhs.p+qc*o,qa,c);
    }
    pending_cc=pending_ca=pending_ac=false;
    with_q=gamma!=nullptr;
    if (with_q) {
      if (!rdm2 || !aa_g) throw runtime_error("Incomplete active response data");
      size_t aa=size_t(a)*a;
      densities.upload(gamma,aa);
      check(cudaMemcpy(densities.p+aa,rdm2,aa*aa*sizeof(double),cudaMemcpyHostToDevice));
      traffic.h2d+=aa*aa*sizeof(double);
      put(pairs+qo*c+qc,aa_g,qa,a);
    }
    cas_pair_rhs<<<dim3(o,o),256>>>(pairs,rhs.p,q,c,a,with_q ? densities.p : nullptr);
    check(cudaGetLastError());
    raw_half.mirror=nullptr;
    orbital_ready=false;
    closed_ready = prepared = true;
  }
  const double* resident_pairs() const override {
    if (!prepared) throw runtime_error("Missing resident CASSCF pairs for CI coupling");
    return lo.p;
  }
#include <src/multi/casscf/cuda/orbital/hessian.cuh>
#include <src/multi/casscf/cuda/orbital/micro_methods.cuh>
  void response(const double* tc, const double* ta, double* yc, double* ya) override {
    if (!prepared) throw runtime_error("Missing CUDA CASSCF pair cache");
    const auto begin=Clock::now();
    size_t nc = size_t(n)*c, na = size_t(n)*a;
    trial.upload(tc,nc);
    check(cudaMemcpy(trial.p+nc,ta,na*sizeof(double),cudaMemcpyHostToDevice));
    traffic.h2d+=na*sizeof(double);
    response_device();
    result.download(yc,nc);
    check(cudaMemcpy(ya,result.p+nc,na*sizeof(double),cudaMemcpyDeviceToHost));
    traffic.d2h+=na*sizeof(double);
    finish_response(begin);
  }
private:
#include <src/multi/casscf/cuda/df/trial_methods.cuh>
};
std::unique_ptr<CasDF> make_cas_df(int device, double fraction, int q, int n, int c, int a, bool ozaki,
                                   const double* input, const double* metric, double* host_copy,CasDFLease lease,
                                   CasDFHostStore spill, bool fast) {
  return std::unique_ptr<CasDF>(new ResidentCasDF(device,fraction,q,n,c,a,ozaki,input,metric,host_copy,
                                                 std::move(lease),spill,fast));
}

// The final energy consumer borrows the immutable AO triangle only.
// Keep its lifetime tied to the CASSCF owner, including exceptional exits.
const double* caspt2_whitened(CasDF& df,bool& transposed) {
  auto& d=dynamic_cast<ResidentCasDF&>(df);
  if (d.streamed()) throw runtime_error("CASPT2 cannot borrow an incomplete DF panel");
  transposed=d.width!=0;
  return d.tri.p;
}

#include <src/multi/casscf/cuda/df/nevpt2.cuh>

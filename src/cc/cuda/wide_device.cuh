// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/ccsd.h>
#include <src/cc/ladder.h>
#include <src/cc/cuda/z.cuh>
#include <src/cc/wide.h>
#include <src/cc/wide_pairs.h>
#include <src/util/cuda/ozaki.cuh>
#include <climits>
#include <cstring>
#include <iostream>

namespace bagel { namespace cc { namespace wide {
namespace {
using gpu::check;

// Row-major local submatrices. Streamed inputs are repacked, so a pointer
// equal to the previous tile never implies that its encoding is reusable.
struct Product {
  cublasHandle_t handle;
  Engine::Counters& stats;
  std::unique_ptr<gpu::ozaki::Route> route;
  size_t budget=0;
  int residues=0;
  size_t splits=0;

  void select(int moduli,size_t bytes) {
    route.reset();
    budget=bytes;
    residues=moduli;
    splits=0;
    if (moduli && bytes) route=std::make_unique<gpu::ozaki::Route>(1,bytes,moduli);
  }

  void gemm(char ta,char tb,int m,int n,int k,double alpha,
            const double* a,const double* b,double beta,double* c) {
#ifdef BAGEL_GEMMUL8
    // For an untransposed row-major A, cutting rows needs no copy or
    // reduction and keeps beta local to a unique C panel. Estimate the
    // encoding plus trial output. The exact library query remains binding.
    if (route && budget<(2ul<<30) && ta=='N' && alpha==1. && (beta==0. || beta==1.) &&
        std::min({m,n,k})>=512 && n<=65535 && k<=65536) {
      const size_t encoded=2u*residues;
      const size_t fixed=encoded*n*k,per=encoded*k+16ul*n;
      const size_t fit=budget>fixed ? (budget-fixed)/per : 0;
      if (fit>=256 && fit<size_t(m)) {
        const int groups=(m+fit-1)/fit, rows=1+(m-1)/groups;
        if (double(rows)*n*k>=gpu::ozaki::Route::default_min_work) {
          ++splits;
          for (size_t first=0;first<size_t(m);first+=rows)
            block(ta,tb,std::min(rows,m-int(first)),n,k,alpha,a+first*k,b,beta,c+first*n);
          return;
        }
      }
    }
#endif
    block(ta,tb,m,n,k,alpha,a,b,beta,c);
  }

  void block(char ta,char tb,int m,int n,int k,double alpha,
             const double* a,const double* b,double beta,double* c) {
    const auto left=tb=='T' ? CUBLAS_OP_T:CUBLAS_OP_N;
    const auto right=ta=='T' ? CUBLAS_OP_T:CUBLAS_OP_N;
    auto native=[&] {
      check(cublasDgemm(handle,left,right,n,m,k,&alpha,b,tb=='T'?k:n,
                        a,ta=='T'?m:k,&beta,c,n));
    };
    if (route && alpha==1. && (beta==0. || beta==1.) && std::min(m,n)>=64 &&
        k>=512 && double(m)*n*k>=gpu::ozaki::Route::default_min_work) {
      if (ta=='T') route->gemm_with_native<true,64>(handle,left,n,m,k,b,a,c,beta!=0.,false,budget,native);
      else route->gemm_with_native<false,64>(handle,left,n,m,k,b,a,c,beta!=0.,false,budget,native);
    } else native();
    ++stats.launches;
    stats.flops+=2.*m*n*k;
  }
};

template<class Op> __global__ void wide_map(size_t count,Op op) {
  for (size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x)
    op(i);
}

// Fuse the two traces of Z. Remove the disconnected t1*t1 term via
// their much smaller v-by-v intermediate, as in wide_residual.h.
struct TraceZ {
  size_t o,v;
  const double* z;
  double* r;
  __device__ void operator()(size_t ia) const {
    const size_t i=ia/v,a=ia%v;
    double value=r[ia];
    for (size_t k=0;k<o;++k)
      value+=2.*z[((k*o+k)*o+i)*v+a]-z[((k*o+i)*o+k)*v+a];
    r[ia]=value;
  }
};

// Only the device-resident residual needs the complete (ki|ac) layout.
// Expand once from the two unordered-pair axes in its idle scratch.
struct ExpandOOVV {
  int o,v;
  size_t p;
  const double* src;
  double* dst;
  __device__ void operator()(size_t i) const {
    const int ac=i%(v*v),ki=i/(v*v);
    dst[i]=src[size_t(packed(ki/o,ki%o))*p+packed(ac/v,ac%v)];
  }
};
struct TracePQ {
  size_t o,v;
  const double *p,*q;
  double* f;
  __device__ void operator()(size_t ac) const {
    double value=0.;
    for (size_t k=0;k<o;++k)
      value+=2.*q[(k*o+k)*v*v+ac]-p[(k*v*v+ac%v*v+ac/v)*o+k];
    f[ac]=value;
  }
};

// Only a single occupied slab is expanded, with contiguous stores along a.
struct ExpandOV {
  int v,p;
  const double* pairs;
  double* out;
  __device__ void operator()(size_t i) const {
    const size_t kd=i/(v*v);
    const int ca=i%(v*v);
    out[i]=pairs[kd*p+packed(ca/v,ca%v)];
  }
};

// In a transposed packed panel adjacent d share the same (ca).
struct ExpandPairRows {
  int v;
  const double* panel;
  double* out;
  __device__ void operator()(size_t i) const {
    const int d=i/(v*v),ca=i%(v*v);
    out[i]=panel[size_t(packed(ca/v,ca%v))*v+d];
  }
};

struct GatherPairRows {
  int v,q;
  size_t start;
  const double* vv;
  double* panel;
  __device__ void operator()(size_t i) const {
    const int row=start+i/q,a=first(row),b=row-triangular(a);
    panel[i]=vv[(size_t(a)*v+b)*q+i%q];
  }
};

// Try a complete residual first, then just the particle ladder. DIIS and
// amplitudes at rest retain the host/file-backed storage policy in both.
// No full ovvv is required. The staging buffer belongs to the first lane.
struct DeviceResidual {
  static constexpr bool device=true;
  enum class Kind { none,channels,gram,stripes,host_pack,triangular };
  Kind kind=Kind::none;
  PairPlan pair;
  Product& op;
  cudaStream_t stream;
  double* staging;
  size_t capacity;
  gpu::Buffer<> arena;
  size_t o=0,v=0,q=0,x=0,n=0,p=0,h=0,rows=0,width=0,group=0;
  double *oooo=nullptr,*ovoo=nullptr,*ovov=nullptr,*oovv=nullptr,*fov=nullptr,*foo=nullptr,*fvv=nullptr;
  double *ov=nullptr,*vv=nullptr,*t=nullptr,*r=nullptr,*scratch=nullptr,*store=nullptr,*tmp=nullptr;
  double *ov_pairs=nullptr,*mixed_work=nullptr;
  size_t overlap=0;

  DeviceResidual(Product& product,cudaStream_t queue,double* buffer,size_t words)
    : op(product), stream(queue), staging(buffer), capacity(words) {}

  // Never pass an mmap page to an asynchronous CUDA operation.
  void transfer(double* dst,const double* src,size_t words,bool upload) {
    for (size_t i=0;i<words;i+=capacity) {
      const size_t count=std::min(capacity,words-i),bytes=count*sizeof(double);
      if (upload) {
        std::memcpy(staging,src+i,bytes);
        check(cudaMemcpyAsync(dst+i,staging,bytes,cudaMemcpyHostToDevice,stream));
        op.stats.h2d+=bytes;
      } else {
        check(cudaMemcpyAsync(staging,src+i,bytes,cudaMemcpyDeviceToHost,stream));
        op.stats.d2h+=bytes;
      }
      check(cudaStreamSynchronize(stream));
      if (!upload) std::memcpy(dst+i,staging,bytes);
    }
  }

  template<class F> void map(size_t count,F f) {
    const int blocks=std::min<size_t>(65535,(count+255)/256);
    wide_map<<<blocks,256,0,stream>>>(count,f);
    check(cudaGetLastError());
  }

  void gemm(char a,char b,size_t m,size_t ncol,size_t k,double alpha,
            const double* lhs,const double* rhs,double beta,double* out) {
    op.gemm(a,b,m,ncol,k,alpha,lhs,rhs,beta,out);
  }

  // Only tau is live when the particle ladder starts. At B.mixed the
  // generator supplies the shorter unused tail, after the live Z, P, Q.
  bool plan(bool full,size_t available) {
    const size_t integrals=o*o*o*o+x*o*o+2*x*x+x+o*o+v*v+(x+v*v)*q;
    const size_t fixed=full ? integrals+2*n+residual_size(o,v) : 0;
    if (fixed>=available) return false;
    overlap=full ? residual_size(o,v)-x*x : 0;
    const size_t tail=full ? residual_mixed_tail(o,v) : 0;
    const size_t room=available-fixed+overlap, cube=v*v*v, factors=v*v*q;
    const size_t amplitudes=2*h*p+(full ? 0:x*x);
    if (amplitudes>=room) return false;
    // Rebuild adjacent occupied slabs of (kd|ca) in a single multiply.
    group=full ? std::min(o,std::max<size_t>(1,std::min(room/8,size_t(1)<<24)/cube)) : 0;
    const size_t strip=overlap+std::max(group*cube,tail)-tail;
    if (strip>room) return false;
    const size_t pp=p*p, pack=p*q, raw=full ? 0:factors;
    const size_t band=std::min<size_t>(p,4096);
    const size_t cache=std::max(2*pp,pack);
    size_t permanent=0,words=0;
    // Packed DF strips use the actual output as scratch after packing
    // tau. Only nonresident products need the extra host transfer slab.
    const size_t input=full ? 0:x*x;
    const size_t occupied=x*x+x+v*q+o*o*v+2*o*v*v+cube+p*v;
    pair=PairPlan{};
    if (pack+input<room && p>=512 && pp>room)
      pair=PairPlan(o,v,q,room-pack-input);
    if (pair.width) {
      kind=Kind::triangular;
      rows=pair.width;
      // When the residual is resident, regenerate packed vv in dead
      // directional scratch. Otherwise keep it across all applications.
      permanent=full ? 0:pack;
      words=std::max(strip,pack+input+pair.words);
      if (!full && pack+occupied<=room) words=std::max(words,pack+occupied);
    } else if (cache<=room && std::max({pp,raw,strip,amplitudes+2*h*band})<=room-cache) {
      kind=Kind::channels;
      rows=band;
      permanent=cache;
      words=permanent+std::max({pp,raw,strip,amplitudes+2*h*rows});
    } else if (pp<=room && std::max({pack+raw,strip,amplitudes+2*(h+p)})<=room-pp) {
      kind=Kind::gram;
      permanent=pp;
      rows=std::min(band,(room-pp-amplitudes)/(2*(h+p)));
      words=pp+std::max({pack+raw,strip,amplitudes+2*rows*(h+p)});
    } else {
      // For a<=a_max only b<=a_max is needed. Use one contiguous
      // segment of unordered ab rows, with all cd as the summation axis.
      const size_t per=cube+2*v*(p+h);
      if (raw>=room || std::max(strip,amplitudes+per)>room-raw) return false;
      kind=Kind::stripes;
      permanent=raw;
      width=std::min({v,size_t(32),(room-raw-amplitudes)/per});
      rows=width*v;
      words=raw+std::max(strip,amplitudes+width*per);
    }
    // Use only surplus space beyond the selected ladder and CRT reserve.
    // (kd|ca) = (kd|ac) halves both the setup product and persistent data.
    const size_t extra=full && kind!=Kind::stripes && kind!=Kind::triangular && x<=(room-words)/p ? x*p : 0;
    try {
      arena.resize(fixed-overlap+words+extra);
    } catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      kind=Kind::none;
      return false;
    }
    tmp=arena.p+fixed-overlap;
    mixed_work=tmp+(overlap-tail);
    store=tmp+(words-permanent);
    if (extra) ov_pairs=tmp+words;
    return true;
  }

  // If even one full stripe and the expanded doubles do not fit, pack
  // tau on the host. Only rows b0..b0+take of a single a are live. The
  // two output rectangles fit in the existing pinned lane.
  bool plan_packed(size_t available) {
    const size_t persistent=v*v*q+2*h*p, per=v*v+2*(p+h);
    if (persistent>=available) return false;
    rows=std::min({v,(available-persistent)/per,capacity/(2*h)});
    if (!rows) return false;
    try { arena.resize(persistent+rows*per); }
    catch (const std::runtime_error&) {
      if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      return false;
    }
    group=width=overlap=0;
    tmp=arena.p;
    store=tmp+2*h*p+rows*per;
    kind=Kind::host_pack;
    return true;
  }

  bool packed_ladder(const double* tau,double* out) {
    if (kind!=Kind::host_pack) return false;
    transfer(tmp,tau,2*h*p,true);
    double *y=tmp+2*h*p,*channels=y+2*h*rows,*gram=channels+2*p*rows;
    for (size_t a=0;a<v;++a) {
      for (size_t b=0;b<=a;b+=rows) {
        const size_t take=std::min(rows,a+1-b),first=pairs(a)+b;
        gemm('N','T',v,take*v,q,1.,vv+a*v*q,vv+b*v*q,0.,gram);
        map(take*p,Channels{int(v),int(p),int(first),int(a),take*p,gram,channels,int(take),int(b)});
        for (int c=0;c<2;++c)
          gemm('N','T',h,take,p,1.,tmp+c*h*p,channels+c*take*p,0.,y+c*h*take);
        const size_t bytes=2*h*take*sizeof(double);
        check(cudaMemcpyAsync(staging,y,bytes,cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        op.stats.d2h+=bytes;
        for (size_t ij=0;ij<2*h;++ij)
          std::copy_n(staging+ij*take,take,out+ij*p+first);
      }
    }
    return true;
  }

  void prepare(const Data& d,size_t available,size_t reserve,bool ladder_only=false) {
    o=d.o; v=d.v; q=d.q; x=o*v; n=x+x*x; p=pairs(v); h=pairs(o);
    // Local product dimensions remain LP64. The general striped engine
    // handles wider parent matrices and the lowest device budgets.
    if (std::max({o*v*v,o*o*v,o*o*o,v*v,q})>size_t(INT_MAX) ||
        ((ladder_only || (!plan(true,available-reserve) && !(reserve && plan(true,available)))) &&
         !plan(false,available-reserve) && !(reserve && plan(false,available)) &&
         !plan_packed(available))) {
      std::cout<<"CC_WIDE_LADDER mode=host_channels resident_residual=0"<<std::endl;
      return;
    }
    double* cur=arena.p;
    auto put=[&](const double* src,size_t count) {
      auto ptr=cur;
      transfer(ptr,src,count,true);
      cur+=count;
      return ptr;
    };
    if (group) {
      oooo=put(d.oooo,o*o*o*o); ovoo=put(d.ovoo,x*o*o);
      ovov=put(d.ovov,x*x);
      if (d.oovv_packed) { oovv=cur; cur+=x*x; }
      else oovv=put(d.oovv,x*x);
      fov=put(d.fov,x); foo=put(d.foo,o*o); fvv=put(d.fvv,v*v);
      ov=put(d.ov,x*q); vv=put(d.vv,v*v*q);
      t=cur; r=t+n; scratch=r+n;
      if (d.oovv_packed) {
        transfer(scratch,d.oovv,h*p,true);
        map(x*x,ExpandOOVV{int(o),int(v),p,scratch,oovv});
      }
    }
    if (kind==Kind::triangular) {
      if (!group) {
        // Build only the packed lower triangle, once, without a second
        // vv buffer. Each source row prefix is contiguous.
        for (size_t a=0;a<v;++a) transfer(store+pairs(a)*q,d.vv+a*v*q,(a+1)*q,true);
      }
      std::cout<<"CC_WIDE_LADDER mode=triangular resident_residual="<<bool(group)
               <<" rows="<<pair.width<<" bytes="<<8*arena.count<<std::endl;
      return;
    }
    if (kind==Kind::host_pack) {
      vv=store;
      transfer(vv,d.vv,v*v*q,true);
      std::cout<<"CC_WIDE_LADDER mode=host_pack resident_residual=0 rows="<<rows
               <<" bytes="<<8*arena.count<<std::endl;
      return;
    }
    const bool cached=kind==Kind::channels;
    double* packed=cached ? store:tmp;
    if (!group) {
      vv=kind==Kind::stripes ? store : (cached ? tmp : packed+p*q);
      transfer(vv,d.vv,v*v*q,true);
    }
    if (kind!=Kind::stripes) {
      double* gram=cached ? tmp:store;
      map(p*q,PackVV{int(v),int(q),vv,packed});
      if (ov_pairs) gemm('N','T',x,p,q,1.,ov,packed,0.,ov_pairs);
      const double one=1.,zero=0.;
      check(cublasDsyrk(op.handle,CUBLAS_FILL_MODE_UPPER,CUBLAS_OP_T,p,q,&one,packed,q,&zero,gram,p));
      ++op.stats.launches;
      op.stats.flops+=double(p)*(p+1)*q;
      if (cached) map(p*p,Channels{int(v),int(p),0,-2,p*p,gram,store});
    }
    std::cout<<"CC_WIDE_LADDER mode="<<(cached?"channels":kind==Kind::gram?"gram":"df_stripes")
             <<" resident_residual="<<(group!=0)<<" rows="<<rows<<" df_width="<<width
             <<" occupied_block="<<group<<" ov_pairs="<<(ov_pairs!=nullptr)
             <<" local32="<<(group && local32())<<" shared_bytes="<<8*overlap
             <<" bytes="<<8*arena.count<<std::endl;
  }

  void ladder(double* out,const double* tau) {
    if (kind==Kind::triangular) {
      double* factors=group ? tmp+pair.words : store;
      if (group) map(p*q,PackVV{int(v),int(q),vv,factors});
      pair_ladder(*this,pair,factors,tau,out,tmp+(group ? 0:x*x));
      return;
    }
    double* packed=tmp+(group ? 0:x*x);
    double* y=packed+2*h*p;
    double* panel=y+2*h*rows;
    map(h*p,PackTau{int(o),int(v),int(p),h*p,tau,packed});
    size_t a=0;
    for (size_t first=0;first<p;) {
      size_t take=std::min(rows,p-first);
      const double* channels=store;
      size_t pitch=p*p;
      if (kind==Kind::gram) {
        channels=panel;
        pitch=take*p;
        map(pitch,Channels{int(v),int(p),int(first),-2,pitch,store,panel});
      } else if (kind==Kind::stripes) {
        const size_t count=std::min(width,v-a),end=a+count;
        take=pairs(end)-first;
        pitch=take*p;
        channels=panel;
        double* gram=panel+2*pitch;
        gemm('N','T',count*v,end*v,q,1.,vv+a*v*q,vv,0.,gram);
        map(pitch,Channels{int(v),int(p),int(first),int(a),pitch,gram,panel,int(end)});
        a=end;
      } else channels+=first*p;
      for (int c=0;c<2;++c)
        gemm('N','T',h,take,p,1.,packed+c*h*p,channels+c*pitch,0.,y+c*h*take);
      map(h*take,Scatter{int(o),int(v),int(take),int(first),h*take,y,out});
      first+=take;
    }
  }

  // For a host-resident Jacobian or residual the striped ladder leaves
  // [tmp,store) idle and vvQ resident. Keep tau and t1 across all k.
  // A whole v^2 contraction may exceed the encoded GEMM dimensions.
  // Place the unordered virtual pair on the row axis and stream it in
  // contiguous panels. Keep the complete occupied slab only for P,Q,Z.
  bool build_slab(const double* df,const double* pairs,double* slab,size_t space) {
    const size_t cube=v*v*v,block=std::min<size_t>(8192,p);
    if (space<cube+p*v+(pairs ? 0:block*q)) return false;
    double* rows=slab+cube;
    double* buffer=rows+p*v;
    for (size_t j=0;j<p;j+=block) {
      const size_t take=std::min(block,p-j);
      if (!pairs) map(take*q,GatherPairRows{int(v),int(q),j,vv,buffer});
      gemm('N','T',take,v,q,1.,pairs ? pairs+j*q : buffer,df,0.,rows+j*v);
    }
    map(cube,ExpandPairRows{int(v),rows,slab});
    return true;
  }

  bool sliced_z(const double* tau,double* slab,double* z,size_t space) {
#ifdef BAGEL_GEMMUL8
    const size_t v2=v*v,cube=v*v2,oo=o*o;
    if (!op.route || v2<=65536 || space<=cube || std::min(oo,v)<64 ||
        std::max(oo,v)>65535) return false;
    const size_t step=std::min<size_t>(8192,(space-cube)/oo);
    // Do not pay for a D2D gather if even the trial output and one
    // residue per modulus cannot fit, or if no panel would be probed.
    if (step<512 || double(oo)*v*step<gpu::ozaki::Route::default_min_work ||
        op.budget<8*oo*v+op.residues*step*(oo+v)) return false;
    double* panel=slab+cube;
    for (size_t i=0;i<v2;i+=step) {
      const size_t n=std::min(step,v2-i);
      check(cudaMemcpy2DAsync(panel,n*sizeof(double),tau+i,v2*sizeof(double),
                              n*sizeof(double),oo,cudaMemcpyDeviceToDevice,stream));
      gemm('N','N',oo,v,n,1.,panel,slab+i*v,i ? 1.:0.,z);
    }
    return true;
#else
    return false;
#endif
  }

  // Only the three contracted outputs cross back to the host.
  bool mixed_host(const Data& d,const double* t1,const double* tau,double* z,double* a,double* b) {
    const bool triangle=kind==Kind::triangular;
    if (group || (!triangle && kind!=Kind::stripes) || d.o!=o || d.v!=v || d.q!=q) return false;
    const size_t v2=v*v,cube=v2*v,oov=o*o*v,ovv=o*v2;
    const size_t need=x*x+x+v*q+oov+2*ovv+cube;
    const size_t room=store-tmp;
    if (need>room || (triangle && p*v>room-need)) return false;
    double* dtau=tmp;
    double* dt1=dtau+x*x;
    double* dov=dt1+x;
    double* dz=dov+v*q;
    double* dp=dz+oov;
    double* dq=dp+ovv;
    double* slab=dq+ovv;
    transfer(dtau,tau,x*x,true);
    transfer(dt1,t1,x,true);
    // When the two extra panels fit, form only the unordered (ca)
    // columns and expand the current occupied slab in device memory.
    const bool compact=triangle || p*(q+v)<=room-need;
    double* packed=triangle ? store:slab+cube;
    if (compact && !triangle) map(p*q,PackVV{int(v),int(q),vv,packed});
    Product fp64{op.handle,op.stats,nullptr,0};
    for (size_t k=0;k<o;++k) {
      transfer(dov,d.ov+k*v*q,v*q,true);
      if (triangle) {
        if (!build_slab(dov,store,slab,store-slab))
          throw std::logic_error("Missing packed EOM mixed panel");
      } else if (compact) {
        double* pairs=packed+p*q;
        fp64.gemm('N','T',v,p,q,1.,dov,packed,0.,pairs);
        map(cube,ExpandOV{int(v),int(p),pairs,slab});
      } else {
        fp64.gemm('N','T',v,v2,q,1.,dov,vv,0.,slab);
      }
      if (!triangle || !sliced_z(dtau,slab,dz,store-slab))
        fp64.gemm('N','N',o*o,v,v2,1.,dtau,slab,0.,dz);
      fp64.gemm('N','T',v2,o,v,1.,slab,dt1,0.,dp);
      fp64.gemm('N','N',o,v2,v,1.,dt1,slab,0.,dq);
      transfer(z+k*oov,dz,oov,false);
      transfer(a+k*ovv,dp,ovv,false);
      transfer(b+k*ovv,dq,ovv,false);
    }
    return true;
  }

  void mixed(const double* t1,const double* tau,double* z,double* a,double* b,double* r1) {
    const size_t vv2=v*v,cube=vv2*v,oo=o*o;
    const double one=1.,zero=0.;
    const bool grouped=ov_pairs && op.route &&
        z_detail::contract<true>(*this,o,v,store-mixed_work,op.budget,tau,ov_pairs,z,mixed_work);
    for (size_t k=0;k<o;k+=group) {
      const size_t num=std::min(group,o-k);
      if (ov_pairs) map(num*cube,ExpandOV{int(v),int(p),ov_pairs+k*v*p,mixed_work});
      else if (kind!=Kind::triangular || num!=1 ||
               !build_slab(ov+k*v*q,nullptr,mixed_work,store-mixed_work))
        gemm('N','T',num*v,vv2,q,1.,ov+k*v*q,vv,0.,mixed_work);
      // Three views of the same DF slab. The exchange and trace terms
      // are completed before reusing the slab in the next residual.
      if (!grouped && !(kind==Kind::triangular && num==1 &&
                         sliced_z(tau,mixed_work,z+k*oo*v,store-mixed_work))) {
        check(cublasDgemmStridedBatched(op.handle,CUBLAS_OP_N,CUBLAS_OP_N,
                v,oo,vv2,&one,mixed_work,v,cube,tau,vv2,0,&zero,z+k*oo*v,v,oo*v,num));
        ++op.stats.launches;
        op.stats.flops+=2.*num*cube*oo;
      }
      gemm('N','T',num*vv2,o,v,1.,mixed_work,t1,0.,a+k*vv2*o);
      check(cublasDgemmStridedBatched(op.handle,CUBLAS_OP_N,CUBLAS_OP_N,
              vv2,o,v,&one,mixed_work,vv2,cube,t1,v,0,&zero,b+k*o*vv2,vv2,o*vv2,num));
      ++op.stats.launches;
      op.stats.flops+=2.*num*cube*o;
    }
    map(x,TraceZ{o,v,z,r1});
    map(vv2,TracePQ{o,v,a,b,mixed_work});
    gemm('N','T',o,v,v,-1.,t1,mixed_work,1.,r1);
  }

  bool local32() const {
    // The largest generated map indexes oooo, ooov or oovv. All arena
    // bases, DF addressing, and host/file extents stay 64 bit.
    const size_t side=std::max(x,o*o);
    return side<=UINT_MAX/side;
  }
  template<bool Narrow> void compute() {
    residual<DeviceResidual,true,Narrow>(*this,o,v,t,t+x,oooo,ovoo,ovov,oovv,nullptr,
                                         fov,foo,fvv,r,r+x,scratch);
  }
  void evaluate(const double* host_t,double* host_r) {
    transfer(t,host_t,n,true);
    if (local32()) compute<true>();
    else compute<false>();
    transfer(host_r,r,n,false);
  }
};

} // namespace
} } }

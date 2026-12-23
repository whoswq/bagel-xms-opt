// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Include after epilogue.cuh. Reuse the GEMMul8 encoding of L_O when ready.
// Each off-diagonal closed-closed pair contributes 2 P_ij directly to
// S_ji. Leave the diagonal to trace and reserve the prefix used by db.
#ifdef BAGEL_CAS_FUSED_EPILOGUE
#include "project_mma.cuh"
namespace bagel::gpu::oz2::project {
template<unsigned Count> struct Layout {
  static_assert(Count==14 || Count==18);
  size_t ld,a,b,c,c_offset;
  Layout(int rows,int cols,int pitch):
      ld(gm::common::padding(rows)),a(ld*pitch),b(size_t(pitch)*cols),c(ld*cols),
      c_offset(gm::common::padding(b*Count+size_t(cols)*sizeof(int16_t))) {}
  size_t bytes() const { return c_offset+c*Count*sizeof(int32_t); }
};

// Each grouped CRT leaf consumes the integer products directly.
template<unsigned Count> struct Products {
  using Plan=gm::common::crt_group_plan<i8,Count,false>;
  using Tree=gm::undo_scaling::crt::node<Plan,0,Plan::count>;
  static constexpr bool complex=false;
  const int32_t* ptr;
  unsigned index,stride;
  template<unsigned I> __device__ __forceinline__ uint2 load() const {
    constexpr unsigned first=Plan::groups.first[I],end=Plan::groups.first[I+1];
    const gm::mod::crt_group_input<i8,Count,false,first,end> in{ptr+size_t(first)*stride,index,stride};
    return {gm::mod::crt_group_value<i8,Count,false,first,end>(in),0};
  }
};

template<unsigned Count,bool Audit,bool Packed=false>
__global__ void restore(const void* products,const int16_t* sa,const int16_t* sb,
                        double* tmp,double* swapped,int q,int c,int o,unsigned ld,
                        const double* ref,int* status) {
  const unsigned row=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
  if (row>=q*o) return;
  const unsigned i=row/unsigned(q), p=row-i*q, a=o-c, dst=i*o+j;
  const size_t src=size_t(j)*(q*o)+row;
  const bool direct=i<c && j<c && i!=j && dst>=a*a;
  const size_t at=direct ? size_t(dst)*q+p : src;
  auto out=direct ? swapped : tmp;
  if constexpr (Audit) {
    const double x=direct ? 2.*ref[src] : ref[src];
    if (out[at]!=x || !isfinite(x)) atomicExch(status,1);
  } else {
    double v;
#ifdef BAGEL_CAS_LOAD_MMA
    if constexpr (Packed) {
      const unsigned idx=(row&~31u)+4*(row&7u)+((row>>3)&3u)+j*ld;
      v=gm::undo_scaling::reconstruct_from_crt<double,i8,Count>(
          static_cast<const int8_t*>(products)+idx,ld*unsigned(o),gm::undo_scaling::crt_tail<i8>{},idx);
    } else
#endif
    {
      using Tree=typename Products<Count>::Tree;
      const Products<Count> raw{static_cast<const int32_t*>(products),row+j*ld,ld*unsigned(o)};
      const auto value=Tree::reconstruct(raw);
      constexpr auto modulus=Tree::modulus;
      v=gm::undo_scaling::crt::centered_double(value.re,modulus);
    }
    const double x=gm::undo_scaling::rescale_crt<double>(v,int(sa[row])+int(sb[j]));
    out[at]=direct ? 2.*x : x;
  }
}

struct Route {
  bool planned=false, enabled=false, fragments=false;
  int moduli=0;
  float cold_ms=0,warm_ms=0;
  size_t hits=0;
  void reset(int count) {
    moduli=count;
    planned=enabled=fragments=false;
    cold_ms=warm_ms=0;
  }
  // Only the first response is probed. It returns the ordinary product,
  // so the outer FP64-vs-Ozaki sample remains free to overwrite it.
  template<unsigned Count,class Timer,class F,class Log>
  bool run(cublasHandle_t h,int n,int q,int o,int c,const double* lo,const double* trial,
           void* code,size_t bytes,unsigned char* work,size_t capacity,
           double* tmp,double* swapped,double* scratch,bool& ready,bool& direct,
           F library,Log& log) {
    // GEMMul8 cannot consume the register-fragment cache. Invalidate
    // it on any early exit, including a change of workspace eligibility.
    auto fallback=[&] {
      if (fragments) ready=fragments=enabled=false;
      return false;
    };
    if (planned && !enabled) return fallback();
    const int rows=q*o, pitch=encoding_stride(n,rows,Count,bytes,true);
    if (pitch<n || pitch>65536 || pitch%32 || o>65535) return fallback();
    const Layout<Count> l(rows,o,pitch);
    if (!gm::common::use_grouped_crt(l.c) || l.bytes()>capacity) return fallback();
#ifdef BAGEL_CAS_LOAD_MMA
    const bool fits=o<=packed::columns && l.c<=0xffffffffu/Count &&
        l.c_offset+size_t(Count)*pitch*packed::columns+Count*l.c<=capacity;
    if (fragments && !fits) return fallback();
#endif
    auto a=static_cast<int8_t*>(code);
    auto b=reinterpret_cast<int8_t*>(work);
    auto products=reinterpret_cast<int32_t*>(work+l.c_offset);
    auto sa=reinterpret_cast<int16_t*>(a+Count*l.a);
    auto sb=reinterpret_cast<int16_t*>(b+Count*l.b);
    auto encode=[&] {
#ifdef BAGEL_CAS_LOAD_MMA
      if (fragments) return packed::encode<Count>(l,rows,n,pitch,lo,a,sa);
#endif
      gm::common::matptr_t<int8_t,false> lhs{a};
      gm::scaling::fast::scaling<double,i8,Count>(nullptr,CUBLAS_OP_N,CUBLAS_SIDE_LEFT,
          rows,n,lo,rows,lhs,pitch,l.a,sa);
    };
    const dim3 grid((rows+255U)/256,o);
    auto candidate=[&](double* dst) {
      gm::common::matptr_t<int8_t,false> rhs{b};
      gm::scaling::fast::scaling<double,i8,Count>(nullptr,CUBLAS_OP_N,CUBLAS_SIDE_RIGHT,
          n,o,trial,n,rhs,pitch,l.b,sb);
#ifdef BAGEL_CAS_LOAD_MMA
      if (fragments) {
        auto residue=packed::multiply<Count>(l,o,pitch,a,b);
        restore<Count,false,true><<<grid,256>>>(residue,sa,sb,dst,swapped,q,c,o,l.ld,nullptr,nullptr);
        return true;
      }
#endif
      const int one=1,zero=0;
      auto status=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,int(l.ld),o,pitch,
          &one,a,CUDA_R_8I,pitch,l.a,b,CUDA_R_8I,pitch,l.b,
          &zero,products,CUDA_R_32I,int(l.ld),l.c,Count,CUBLAS_COMPUTE_32I,CUBLAS_GEMM_DEFAULT);
      if (status==CUBLAS_STATUS_INVALID_VALUE || status==CUBLAS_STATUS_NOT_SUPPORTED) return false;
      if (status!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("CASSCF projection multiply failed");
      restore<Count,false><<<grid,256>>>(products,sa,sb,dst,swapped,q,c,o,l.ld,nullptr,nullptr);
      return true;
    };
    if (planned) {
      if (!ready) encode();
      enabled=candidate(tmp);
      direct=enabled;
      hits+=enabled;
      return enabled || fallback();
    }
    planned=true;
    Timer begin,start,mid,end;
    begin.record();
    if (!ready) encode();
    start.record();
    library(true);
    mid.record();
    auto check=[](cudaError_t status) {
      if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    auto probe=[&](int& mismatch) {
      if (!candidate(scratch)) {
        check(cudaEventSynchronize(mid.t));
        return 0.f;
      }
      end.record();
      auto flag=reinterpret_cast<int*>(work);
      check(cudaMemsetAsync(flag,0,sizeof(int)));
      restore<Count,true><<<grid,256>>>(nullptr,nullptr,nullptr,scratch,swapped,q,c,o,l.ld,tmp,flag);
      check(cudaGetLastError());
      check(cudaMemcpy(&mismatch,flag,sizeof(int),cudaMemcpyDeviceToHost));
      return end.since(mid);
    };
    int mismatch=0;
    const float fused=probe(mismatch), normal=mid.since(start);
    enabled=!mismatch && fused>0 && fused<normal;
    const float regular=ready ? 0.f : start.since(begin);
    warm_ms=enabled ? fused : normal;
    cold_ms=regular+warm_ms;
    log << "  CUDA_CAS_PROJECT mods=" << Count << " library_ms=" << normal << " fused_ms=" << fused
        << " mismatch=" << mismatch << " encode_ms=" << regular;
#ifdef BAGEL_CAS_LOAD_MMA
    if (fits && packed::available(pitch)) {
      fragments=true;
      start.record();
      encode();
      mid.record();
      int failed=0;
      const float mma=probe(failed), packing=mid.since(start);
      const float best=enabled ? fused : normal;
      // Charge the encoding once for a cold and a warm projection.
      fragments=!failed && mma>0 && mma<1.1*best && packing+2*mma<regular+2*best;
      if (fragments) {
        enabled=true;
        warm_ms=mma;
        cold_ms=packing+mma;
      }
      else encode(); // restore GEMMul8 planes for the legacy paths
      log << " pack_ms=" << packing << " mma_ms=" << mma
          << " mma_mismatch=" << failed;
    }
#endif
    log << " cold_ms=" << cold_ms << " selected=" << (fragments ? "imma" : enabled ? "direct" : "library") << '\n';
    return true;
  }
};
} // namespace bagel::gpu::oz2::project
#endif

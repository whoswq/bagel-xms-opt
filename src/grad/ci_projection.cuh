// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/ci_projection.h>
#include <src/pt2/cuda/csf_pairs.cuh>
#include <src/util/cuda/ozaki.cuh>
#include <cstdio>

namespace bagel { namespace cas_response {
namespace {

__global__ void ci_transpose(int rows, int p, const double* src, double* dst) {
  __shared__ double tile[32][33];
  const int x=threadIdx.x, y=threadIdx.y;
  const int i=blockIdx.x*32, j=blockIdx.y*32;
  for (int k=y; k<32; k+=8)
    if (i+x<rows && j+k<p) tile[k][x]=src[i+x+rows*(j+k)];
  __syncthreads();
  for (int k=y; k<32; k+=8)
    if (j+x<p && i+k<rows) dst[j+x+p*(i+k)]=tile[x][k];
}

// Output q uses E_{q,i} times the projected column at the reverse of i.
// Give each dot a fixed reduction tree, then sum over i in host order.
__global__ void ci_direct_dots(int n, int rows, int count, int panels,
                               const double* e, const double* projected, double* dots, bool prior) {
  const int i=blockIdx.x, q=blockIdx.y;
  const int c=i/n+n*(i%n), j=max(i,q);
  const double* a=e+(j*(j+1)/2+min(i,q))*count;
  const double* b=projected+c*panels*rows;
  double sum=0.;
  for (int k=threadIdx.x; k<count; k+=blockDim.x) sum+=a[k]*b[k];
  // Preserve the original 128,64,...,1 addition tree. The first warp
  // combines the eight stripes without a barrier at each level.
  __shared__ double partial[256];
  const int t=threadIdx.x;
  partial[t]=sum;
  __syncthreads();
  if (t<32) {
    const double a0=partial[t]+partial[t+128], a1=partial[t+32]+partial[t+160];
    const double a2=partial[t+64]+partial[t+192], a3=partial[t+96]+partial[t+224];
    sum=(a0+a2)+(a1+a3);
    for (int stride=16;stride;stride/=2) sum+=__shfl_down_sync(0xffffffff,sum,stride);
    if (!t) {
      double& dst=dots[i+q*n*n];
      dst=prior ? dst+sum : sum;
    }
  }
}

// Expand only the small right operand. Block g of the CPU representation
// stores width*np columns of triangular length T((g+1)*width), except
// for its tail. The sum of preceding lengths gives its packed offset.
__global__ void ci_expand(int p,int pairs,int width,int np,const double* src,double* dst) {
  const int c=blockIdx.y, g=c/(width*np), end=min(p,(g+1)*width);
  const int k=end*(end+1)/2;
  const size_t prefix=size_t(width)*np*width*g*(g+1)*(width*(2*g+1)+3)/12;
  const size_t base=prefix+size_t(c-g*width*np)*k;
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<pairs;i+=blockDim.x*gridDim.x)
    dst[size_t(c)*pairs+i]=i<k ? src[base+i] : 0.;
}

__global__ void ci_direct_finish(int p, const double* dots, double* out) {
  const int q=blockIdx.x*blockDim.x+threadIdx.x;
  if (q>=p) return;
  double sum=0.;
  for (int i=0; i<p; ++i) sum+=dots[i+p*q];
  out[q]=sum;
}

template<bool SlabProduct>
__global__ void ci_project_finish(int rows, int p, int panels, int slab,
                                  const uint64_t* off, const uint32_t* col, const double* val,
                                  const double* ket, const double* zero, const double* product,
                                  const double* extra, double* out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x, s=blockIdx.y;
  if (r>=rows) return;
  // Scalar columns keep their full row stride in both layouts.
  double sum=product[(p*panels+s)*rows+r];
  if (extra && !s) sum+=extra[p*rows+r];
  sum+=zero[s]*ket[r];
  for (int ij=0; ij<p; ++ij) {
    const int row=ij*rows+r;
    double part=0.;
    for (uint64_t k=off[row]; k<off[row+1]; ++k) {
      const int j=col[k];
      // A CSR edge may cross any slab boundary. Read the compact product
      // at its source, including the shorter final slab. No scatter or
      // intermediate copy to a full-height column-major array is needed.
      const int begin=SlabProduct ? (j/slab)*slab : 0;
      const int ld=SlabProduct ? min(rows-begin,slab) : rows;
      const int base=begin*p+ij*ld;
      double v=product[base*panels+s*ld+(j-begin)];
      if (extra && !s) v+=extra[base+(j-begin)];
      part+=val[k]*v;
    }
    sum+=part;
  }
  out[r+rows*s]=sum;
}

// Host tables and all address arithmetic stay wide. Only the immutable
// device copy of the streamed row offsets may use 32 bits.
struct RowCsr {
  struct Offsets {
    const uint64_t* wide;
    const uint32_t* narrow;
    __device__ uint64_t operator[](size_t row) const {
      return narrow ? narrow[row] : wide[row];
    }
  } offsets;
  const uint32_t* columns;
  const double* values;
};

// Build D transposed directly. F replaces D in place once f:D and
// all first-pass products have been consumed. Each thread owns a row
// of the orbital matrix, including every entry read by its correction.
__global__ void ci_singles(int rows,int p,RowCsr ops,const double* ket,double* d) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int ij=blockIdx.y;
  const size_t row=size_t(ij)*rows+r;
  double v=0.;
  for (auto l=ops.offsets[row];l<ops.offsets[row+1];++l)
    v+=ops.values[l]*ket[ops.columns[l]];
  d[size_t(r)*p+ij]=v;
}

__global__ void ci_fock_singles(int rows,int n,RowCsr ops,const double* weighted,
                                const double* fock,double* d) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int k=blockIdx.y;
  double* line=d+size_t(r)*n*n+k;
  double orig[16];
  for (int j=0;j<n;++j) orig[j]=line[n*j];
  for (int l=0;l<n;++l) {
    const size_t row=size_t(k+n*l)*rows+r;
    double v=0.;
    for (auto i=ops.offsets[row];i<ops.offsets[row+1];++i)
      v+=ops.values[i]*weighted[ops.columns[i]];
    for (int j=0;j<n;++j) v-=fock[l+n*j]*orig[j];
    line[n*l]=v;
  }
}

// Accumulate a source interval into all destination rows. No atomics,
// no assumption about the symmetry or row locality of the CSR.
__global__ void ci_gather_rows(int rows,int p,int panels,int begin,int count,int slab,RowCsr ops,
                               const double* prod,double* out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x,s=blockIdx.y;
  if (r>=rows) return;
  double sum=0.;
  for (int j=0;j<p;++j) {
    const size_t row=size_t(j)*rows+r;
    double part=0.;
    for (auto l=ops.offsets[row];l<ops.offsets[row+1];++l) {
      const unsigned i=ops.columns[l]-begin;
      if (i>=unsigned(count)) continue;
      const int first=slab ? (int(i)/slab)*slab : 0;
      const int ld=slab ? min(slab,count-first) : count;
      const auto idx=size_t(first)*p*panels+size_t(j*panels+s)*ld+(i-first);
      part+=ops.values[l]*prod[idx];
    }
    sum+=part;
  }
  if (r>=begin && r-begin<count) sum+=prod[size_t(count)*(p*panels+s)+(r-begin)];
  out[size_t(s)*rows+r]+=sum;
}

__global__ void ci_zero_columns(int rows,const double* ket,const double* w,double* out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x,s=blockIdx.y;
  if (r<rows) out[size_t(s)*rows+r]+=ket[r]*w[s];
}

size_t prefix_words(int p,int width) {
  size_t words=0;
  for (int i=0;i<p;i+=width) {
    const int end=std::min(p,i+width);
    words+=size_t(end-i)*end*(end+1)/2;
  }
  return words;
}

// Both row layouts consume the same canonical triangular prefixes. The
// scalar tail keeps the outer stride, even for a compact slab product.
struct ProjectionColumns {
  int p, width, states, panels;
  const double* rhs;
  double* dense;
  bool joined=false, slab_product=false, mixed=false;

  int pairs() const { return p*(p+1)/2; }
  int step() const { return dense ? width*std::max(1,32/(width*panels)) : width; }
  const double* packed() const { return rhs+states*pairs(); }

  void prepare() const {
    if (!dense) return;
    ci_expand<<<dim3((pairs()+255)/256,p*panels),256,0,cudaStreamPerThread>>>(
        p,pairs(),width,panels,packed(),dense);
    check(cudaGetLastError());
    if (joined)
      check(cudaMemcpyAsync(dense+size_t(p)*panels*pairs(),rhs,size_t(states)*pairs()*sizeof(double),
                            cudaMemcpyDeviceToDevice,cudaStreamPerThread));
  }
};

} // namespace

// Only immutable inputs may survive a change of derivative target. The
// triangular E slab and the INT8 workspace are deliberately not leased.
struct CIProjectionInputs {
  const uint64_t* offsets=nullptr;
  const uint32_t* columns=nullptr;
  const double* values=nullptr;
  const double* source=nullptr;
  size_t words=0;
  gpu::Buffer<uint64_t> off;
  gpu::Buffer<uint32_t> off32, col;
  gpu::Buffer<> val, df;
  ~CIProjectionInputs() {
    if (words) {
      cudaSetDevice(session->opt.device);
      session->release(words);
    }
  }
};

struct CIProjection::Impl {
  ZWorkspace lease;
  int n, rows, moduli;
  size_t slab, cap, outer=0;
  size_t fp64=0, compact=0, expanded=0, fused=0, reserved=0, reused=0;
  size_t slab_trials=0, slab_mixed=0;
  bool shared=false;
  std::shared_ptr<const CIProjectionInputs> inputs;
  std::unique_ptr<gpu::ozaki::Route> route;
  template<class Native>
  void product(Context& x,int count,int cols,int pairs,const double* panel,const double* right,
               double* dst,bool slab_product,size_t before,Native native) {
    // The panel is overwritten even at the same address. Compare
    // with the grouped FP64 prefix products for this exact count.
    if (!route) route.reset(new gpu::ozaki::Route(1,cap*8,moduli));
    const size_t limit=std::min(cap,x.cap-x.pinned+reserved);
    const size_t spare=limit-std::min(limit,x.scratch.count);
    const size_t probes=route->stats.ozaki_probes;
    route->gemm_with_native(x.blas.h,CUBLAS_OP_N,count,cols,pairs,panel,
                              right,dst,false,false,spare*8,native);
    if (slab_product) {
      slab_trials+=route->stats.ozaki_probes-probes;
      slab_mixed+=route->stats.ozaki_calls-before;
    }
    const size_t now=(route->bytes()+7)/8;
    if (now<reserved) x.release(reserved-now);
    else x.pinned+=now-reserved;
    reserved=now;
    x.peak=std::max(x.peak,x.pinned+x.scratch.count);
  }

  void multiply(Context& x,const ProjectionColumns& cols,int start,int count,int outer_rows,
                const double* panel,double* target,double* dots,bool prior) {
    const double one=1., zero=0.;
    const int p=cols.p, pairs=cols.pairs(), ns=cols.states, np=cols.panels, step=cols.step();
    const int ldout=cols.slab_product ? count : outer_rows;
    double* dst=target+(cols.slab_product ? size_t(start)*p*np : start);
    if (!cols.joined)
      check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,count,ns,pairs,&one,
                        panel,count,cols.rhs,pairs,&zero,target+size_t(outer_rows)*p*np+start,outer_rows));
    else ++fused;

    // FP64 skips structural zeros after each prefix. The mixed product
    // uses the complete right panel and compares with this path.
    const double* right=cols.dense ? cols.dense : cols.packed();
    const auto native=[&] {
      const double* block=right;
      for (int j=0;j<p;j+=step) {
        const int end=std::min(p,j+step), k=end*(end+1)/2;
        const int ncol=(end-j)*np+((cols.joined && end==p) ? ns : 0);
        const int ld=cols.dense ? pairs : k;
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,count,ncol,k,&one,
                          panel,count,block,ld,&zero,dst+ldout*j*np,ldout));
        block+=size_t(ld)*ncol;
      }
    };
    if (cols.dense) ++expanded; else ++compact;
    const size_t before=route ? route->stats.ozaki_calls : 0;
    if (cols.mixed) product(x,count,p*np,pairs,panel,right,dst,cols.slab_product,before,native);
    else native();
    if (!route || route->stats.ozaki_calls==before) fp64+=(p+step-1)/step;
    if (dots) {
      ci_direct_dots<<<dim3(p,p),256,0,cudaStreamPerThread>>>(
          n,ldout,count,np,panel,dst+ldout*ns,dots,prior);
      check(cudaGetLastError());
    }
  }

  ~Impl() {
    if (inputs) {
      cudaSetDevice(session->opt.device);
      session->release(reserved);
      const auto stats=route ? route->stats : gpu::ozaki::Stats{};
      std::printf("CAS_RESPONSE_CI compact=%zu expanded=%zu requested=%d int8_calls=%zu fp64_calls=%zu "
                  "probes=%zu rejected=%zu error=%.6g ratio=%.4g scratch_bytes=%zu "
                  "shared=%d cached_df_bytes=%zu reused_bytes=%zu fused_scalar=%zu "
                  "slab_probes=%zu slab_int8=%zu\n",
                  compact,expanded,moduli,
                  stats.ozaki_calls,fp64,stats.ozaki_probes,stats.ozaki_rejected,
                  stats.ozaki_error,stats.ozaki_ratio,reserved*8,int(shared),inputs->df.count*8,reused*8,fused,
                  slab_trials,slab_mixed);
    }
  }
};

CIProjection::CIProjection()=default;
CIProjection::~CIProjection()=default;

void release_projection_scratch() {
  if (!enabled()) return;
  try {
    check(cudaSetDevice(session->opt.device));
    session->scratch.clear();
  } catch (const std::exception&) {
    session->failed();
  }
}

bool CIProjection::attach(int n, int rows, size_t max_slab, size_t budget,
                          const vector<uint64_t>& offsets, const vector<uint32_t>& columns,
                          const vector<double>& values, bool fast,
                          std::shared_ptr<const CIProjectionInputs>* lease, const vector<double>* state_df,
                          size_t row_limit) {
  if (!enabled() || data_ || n<1 || n>16 || rows<=0 || !max_slab) return false;
  const int p=n*n, pairs=p*(p+1)/2;
  if (rows>INT_MAX/(row_limit ? p : 4*p+8) || size_t(rows)*p<131072 || !eligible(rows,p,pairs) ||
      offsets.size()!=size_t(rows)*p+1 || columns.size()!=values.size() ||
      offsets.back()!=values.size() || columns.empty()) return false;
  Context& x=*session;
  try {
    check(cudaSetDevice(x.opt.device));
    std::unique_ptr<Impl> a(new Impl);
    const bool narrow=row_limit && values.size()<=UINT32_MAX;
    const size_t fixed=(narrow ? (offsets.size()+1)/2 : offsets.size())+
                       (columns.size()+1)/2+values.size();
    if (row_limit) {
      // This CSR is released with this target. No D/F panel or CSR
      // lease survives the temporary increase of the response budget.
      const size_t need=fixed+size_t(rows)*(p+3)+std::min(max_slab,row_limit)*pairs;
      if (budget && need>budget/8) return false;
      a->lease.prepare_streamed(0,need);
      a->outer=std::min(row_limit,size_t(rows));
      lease=nullptr;
      state_df=nullptr;
    }
    const double* source=state_df ? state_df->data() : nullptr;
    if (lease && *lease) {
      const auto& old=**lease;
      if (old.offsets!=offsets.data() || old.columns!=columns.data() || old.values!=values.data() ||
          old.off.count!=offsets.size() || old.col.count!=columns.size() || old.source!=source ||
          (old.df.count && old.df.count!=state_df->size())) lease->reset();
    }
    const size_t live=lease && *lease ? (*lease)->words : 0;
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    const double fraction=row_limit && x.opt.automatic_streamed_ci ? .75 : x.opt.fraction;
    const size_t cap=std::min(x.cap-x.pinned+live,
        gpu::MemoryBudget{avail+(x.scratch.count+live)*8,total}.available(fraction,budget)/8);
    if (row_limit ? fixed+size_t(rows)*(p+3)+pairs>cap :
        std::max(live,fixed)+size_t(rows)*(6*p+8)+size_t(4*p+4)*pairs+
        std::min<size_t>({max_slab,size_t(rows),1024})*pairs>cap) return false;
    a->n=n;
    a->rows=rows;
    a->moduli=x.opt.ozaki2 ? (fast ? 14 : x.opt.moduli) : 0;
    a->slab=std::min<size_t>({max_slab,size_t(rows),size_t(INT_MAX/pairs)});
    if (live) {
      a->inputs=*lease;
      a->shared=true;
      a->reused=fixed;
      x.reused+=fixed;
    } else {
      auto in=std::make_shared<CIProjectionInputs>();
      in->offsets=offsets.data();
      in->columns=columns.data();
      in->values=values.data();
      in->source=source;
      // Limit cross-target retention. Preserve room for the complete E
      // slab and a multi-column product before admitting D/F to the cache.
      const size_t keep=cap/8;
      const size_t panel=a->slab*pairs+size_t(rows)*(6*p+8)+size_t(4*p+4)*pairs;
      const bool cache=lease && source && fixed<=keep && state_df->size()<=keep-fixed &&
                       fixed+state_df->size()+panel<=cap;
      const size_t words=fixed+(cache ? state_df->size() : 0);
      if (x.scratch.count>x.cap-x.pinned-words) x.scratch.clear();
      if (narrow) {
        // The validated offsets are monotonic with last element = nnz.
        // Bound the staging copy even for a multi-GiB host CSR.
        vector<uint32_t> tile(std::min<size_t>(offsets.size(),1u<<20));
        in->off32.resize(offsets.size());
        for (size_t i=0; i<offsets.size(); i+=tile.size()) {
          const size_t k=std::min(tile.size(),offsets.size()-i);
          std::copy_n(offsets.data()+i,k,tile.data());
          check(cudaMemcpy(in->off32.p+i,tile.data(),k*sizeof(uint32_t),cudaMemcpyHostToDevice));
          gpu::device_traffic().h2d+=k*sizeof(uint32_t);
        }
      } else in->off.upload(offsets);
      in->col.upload(columns);
      in->val.upload(values);
      if (cache) in->df.upload(*state_df);
      in->words=words;
      x.h2d+=words;
      x.pinned+=words;
      a->inputs=in;
      if (lease && words<=keep) *lease=in;
    }
    a->cap=cap-a->inputs->words;
    x.peak=std::max(x.peak,x.pinned+x.scratch.count);
    data_=std::move(a);
    return true;
  } catch (const std::exception&) {
    cudaGetLastError();
    return false;
  }
}

bool CIProjection::project(int states, int width, bool direct, const double* ket,
                           const double* first, const double* second, const vector<double>& weights,
                           vector<double>& result) {
  if (!data_ || data_->outer || !enabled() || !ket || !first || states<1 || states>64) return false;
  auto& a=*data_;
  const int n=a.n, rows=a.rows, p=n*n, pairs=p*(p+1)/2;
  const int panels=states+int(direct), other=int(second!=nullptr);
  if (width<1 || width>p || rows>INT_MAX/(states+p*panels)) return false;
  const size_t block_words=prefix_words(p,width);
  if (weights.size()!=size_t(states)*(1+p+pairs)+panels*block_words+
      other*(pairs+block_words)) return false;
  const size_t outputs=size_t(rows)*states+(direct ? p : 0);
  const size_t scratch=weights.size()+size_t(rows)*(1+2*p+states+p*panels+other*(1+p))+
                       (direct ? p*p : 0)+outputs;
  if (scratch>=a.cap-a.reserved) return false;
  const size_t room=a.cap-a.reserved-scratch;
  int slab=std::min(a.slab,room/pairs);
  if (!slab) return false;
  // Keep the leading dimension aligned without adding another pass.
  const int aligned=slab/128*128;
  if (slab<rows && aligned && (rows-1)/aligned==(rows-1)/slab) slab=aligned;
  Context& x=*session;
  try {
    // Never shorten a CSF slab to make room for padding or INT8.
    const size_t panel_words=size_t(slab)*pairs, dense_words=size_t(p)*panels*pairs;
    const bool widen=width<p && dense_words<=room-panel_words &&
                     (width<32 || (x.opt.ozaki2 && p*panels>=128));
    const size_t scalar_words=size_t(states)*pairs;
    // GEMMul8 requires a compact leading dimension. Keep each orbital
    // product contiguous until direct4 and the final CSR gather consume
    // it. This reuses the full-height product allocation, even on a
    // rejected probe. The scalar trace remains a separate FP64 column.
    bool slab_product=false;
#ifdef BAGEL_GEMMUL8
    slab_product=x.opt.ozaki2 && slab<rows && slab>=128 && slab<=65535 &&
                 pairs>=512 && p*panels>=128 && (widen || width==p) &&
                 double(slab)*p*panels*pairs>=gpu::ozaki::Route::default_min_work;
#endif
    const bool combine=!slab_product && widen && slab<rows && scalar_words<=room-panel_words-dense_words;
    if (!x.reserve(scratch+panel_words+(widen ? dense_words : 0)+(combine ? scalar_words : 0))) return false;
    const auto& in=*a.inputs;
    const gpu::CiCsr ops{in.off.p,in.col.p,in.val.p,in.val.count};
    double* w=x.scratch.p;
    double* c=w+weights.size();
    double* tmp=c+rows;
    double* trans=tmp+rows*p;
    double* prod=trans+rows*p;
    double* extra=prod+rows*(states+panels*p);
    double* dots=extra+other*rows*(p+1);
    double* out=dots+(direct ? p*p : 0);
    double* panel=out+outputs;
    double* dense=panel+panel_words;
    x.upload(w,weights.data(),weights.size());
    x.upload(c,ket,rows);
    const double one=1.;
    const double* rhs=w+states*(1+p);
    double flops=0.;
    for (int pass=0; pass<=other; ++pass) {
      const int ns=pass ? 1 : states, np=pass ? 1 : panels;
      double* target=pass ? extra : prod;
      const double* src=pass ? second : first;
      const size_t length=size_t(rows)*p;
      const uintptr_t address=reinterpret_cast<uintptr_t>(src);
      const uintptr_t base=reinterpret_cast<uintptr_t>(in.source);
      const size_t offset=(address-base)/sizeof(double);
      const double* d=tmp;
      if (in.df.count>=length && address>=base && offset<=in.df.count-length) {
        d=in.df.p+offset;
        if (a.shared) {
          a.reused+=length;
          x.reused+=length;
        }
      } else x.upload(tmp,src,length);
      ci_transpose<<<dim3((rows+31)/32,(p+31)/32),dim3(32,8),0,cudaStreamPerThread>>>(rows,p,d,trans);
      check(cudaGetLastError());
      const bool trial=x.opt.ozaki2 && (slab==rows || slab_product) && pairs>=512 && p*np>=128 &&
                       double(slab)*p*np*pairs>=gpu::ozaki::Route::default_min_work;
      const int span=width*std::max(1,32/(width*np));
      const bool expand=widen && (span>width || trial);
      ProjectionColumns columns{p,width,ns,np,rhs,expand ? dense : nullptr};
      columns.joined=combine && expand;
      columns.slab_product=slab_product;
      columns.mixed=trial && (expand || width==p);
      columns.prepare();
      // Report the original triangular workload independently of padding.
      flops+=2.*rows*(ns*pairs+np*block_words);
      for (int start=0; start<rows; start+=slab) {
        const int count=std::min(rows-start,slab);
        gpu::csf_pairs<true><<<gpu::csf_prefix_grid(count,p),dim3(32,8),0,cudaStreamPerThread>>>(
            n,rows,start,count,ops,trans,panel);
        check(cudaGetLastError());
        a.multiply(x,columns,start,count,rows,panel,target,direct && !pass ? dots : nullptr,start!=0);
      }
      if (!pass) {
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,ns,p,&one,d,rows,
                          w+states,p,&one,prod+rows*p*np,rows));
        flops+=2.*rows*ns*p;
      }
      rhs+=ns*pairs+np*block_words;
    }
    if (direct) {
      ci_direct_finish<<<(p+127)/128,128,0,cudaStreamPerThread>>>(p,dots,out+rows*states);
      check(cudaGetLastError());
    }
    if (slab_product)
      ci_project_finish<true><<<dim3((rows+127)/128,states),128,0,cudaStreamPerThread>>>(
          rows,p,panels,slab,in.off.p,in.col.p,in.val.p,c,w,prod,other ? extra : nullptr,out);
    else
      ci_project_finish<false><<<dim3((rows+127)/128,states),128,0,cudaStreamPerThread>>>(
          rows,p,panels,slab,in.off.p,in.col.p,in.val.p,c,w,prod,other ? extra : nullptr,out);
    check(cudaGetLastError());
    if (!x.download("ci_projection",flops,out,outputs)) return false;
    result.assign(x.result.begin(),x.result.begin()+outputs);
    return true;
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

bool CIProjection::project_rows(int states,int width,bool direct,const double* ket,const double* fock,
                                const vector<double>& weights,vector<double>& result) {
  if (!data_ || !data_->outer || !enabled() || !ket || states<1 || states>64) return false;
  auto& a=*data_;
  const int n=a.n,rows=a.rows,p=n*n,pairs=p*(p+1)/2,panels=states+int(direct);
  if (width<1 || width>p) return false;
  const size_t block_words=prefix_words(p,width);
  if (weights.size()!=size_t(states)*(1+p+pairs)+panels*block_words+
      (fock ? pairs+block_words : 0)) return false;
  const size_t outputs=size_t(rows)*states+(direct ? p : 0);
  const size_t fixed=weights.size()+outputs+size_t(rows)*(1+p)+(direct ? p*p : 0)+
                     (fock ? size_t(rows)+p : 0);
  const size_t cols=p*panels+states;
  if (fixed>=a.cap || pairs+cols>a.cap-fixed) return false;
  const size_t room=a.cap-fixed;
  const size_t slab=std::min({a.slab,a.outer,room/(pairs+cols)});
  const size_t dense=cols*pairs;
  const bool expand=width<32 && dense<=room-slab*(pairs+cols);
  const size_t outer=std::min({a.outer,(room-slab*pairs-(expand ? dense : 0))/cols,
                               size_t(INT_MAX)/cols});
  if (outer<slab) return false;
  const size_t words=fixed+slab*pairs+outer*cols+(expand ? dense : 0);
  Context& x=*session;
  try {
    if (words>a.cap-a.reserved) {
      a.route.reset();
      x.release(a.reserved);
      a.reserved=0;
    }
    if (!x.reserve(words)) return false;
    const auto& in=*a.inputs;
    const RowCsr ops{{in.off.p,in.off32.p},in.col.p,in.val.p};
    double* w=x.scratch.p;
    double* c=w+weights.size();
    double* trans=c+rows;
    double* out=trans+size_t(rows)*p;
    double* dots=out+outputs;
    double* f=dots+(direct ? p*p : 0);
    double* weighted=f+(fock ? p : 0);
    double* panel=weighted+(fock ? rows : 0);
    double* prod=panel+slab*pairs;
    double* pad=prod+outer*cols;
    x.upload(w,weights.data(),weights.size());
    x.upload(c,ket,rows);
    const double one=1.,zero=0.;
    ci_singles<<<dim3((rows+127)/128,p),128,0,cudaStreamPerThread>>>(rows,p,ops,c,trans);
    check(cudaGetLastError());
    check(cublasDgemm(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,rows,states,p,&one,trans,p,
                      w+states,p,&zero,out,rows));
    ci_zero_columns<<<dim3((rows+127)/128,states),128,0,cudaStreamPerThread>>>(rows,c,w,out);
    check(cudaGetLastError());
    double flops=2.*rows*states*p;
    const double* rhs=w+states*(1+p);
    for (int pass=0;pass<=int(fock!=nullptr);++pass) {
      if (pass) {
        x.upload(f,fock,p);
        check(cublasDgemv(x.blas.h,CUBLAS_OP_T,p,rows,&one,trans,p,f,1,&zero,weighted,1));
        ci_fock_singles<<<dim3((rows+127)/128,n),128,0,cudaStreamPerThread>>>(
            rows,n,ops,weighted,f,trans);
        check(cudaGetLastError());
      }
      const int ns=pass ? 1 : states,np=pass ? 1 : panels;
      // Ozaki writes a contiguous output per inner slab. The scalar
      // columns retain the outer leading dimension in a separate tail.
      const bool trial=expand && x.opt.ozaki2 && slab>=128 && slab<=65535 &&
                       pairs>=512 && p*np>=128 &&
                       double(slab)*p*np*pairs>=gpu::ozaki::Route::default_min_work;
      ProjectionColumns columns{p,width,ns,np,rhs,expand ? pad : nullptr};
      columns.joined=expand && !trial;
      columns.slab_product=trial;
      columns.mixed=trial;
      columns.prepare();
      flops+=2.*rows*(ns*pairs+np*block_words);
      for (size_t start=0;start<size_t(rows);start+=outer) {
        const int len=std::min(outer,rows-start);
        for (int i=0;i<len;i+=int(slab)) {
          const int count=std::min(int(slab),len-i);
          gpu::csf_pairs<true><<<gpu::csf_prefix_grid(count,p),dim3(32,8),0,cudaStreamPerThread>>>(
              n,rows,start+i,count,ops,trans,panel);
          check(cudaGetLastError());
          a.multiply(x,columns,i,count,len,panel,prod,direct && !pass ? dots : nullptr,start!=0 || i!=0);
        }
        ci_gather_rows<<<dim3((rows+127)/128,ns),128,0,cudaStreamPerThread>>>(
            rows,p,np,start,len,trial ? int(slab) : 0,ops,prod,out);
        check(cudaGetLastError());
      }
      rhs+=ns*pairs+np*block_words;
    }
    if (direct) {
      ci_direct_finish<<<(p+127)/128,128,0,cudaStreamPerThread>>>(p,dots,out+size_t(rows)*states);
      check(cudaGetLastError());
    }
    if (!x.download("ci_projection",flops,out,outputs)) return false;
    result.assign(x.result.begin(),x.result.begin()+outputs);
    std::printf("CAS_RESPONSE_CI_ROWS rows=%d states=%d outer=%zu slab=%zu bytes=%zu direct=%d fock=%d offset_bits=%d\n",
                rows,states,outer,slab,8*(words+in.words),int(direct),int(fock!=nullptr),in.off32.p ? 32 : 64);
    return true;
  } catch (const std::exception&) {
    x.failed();
    return false;
  }
}

bool CIProjection::compare(const vector<double>& result, const vector<double>& ref) {
  if (!data_ || result.empty() || result.size()!=ref.size()) return false;
  auto& record=session->counts["ci_projection"];
  for (size_t start=0; start<result.size(); ) {
    const size_t end=std::min(start+data_->rows,result.size());
    ResponseNorm norm;
    norm.add(result.data()+start,ref.data()+start,end-start);
    if (!norm.check_response(record)) {
      data_.reset();
      return false;
    }
    start=end;
  }
  return true;
}

} } // bagel::cas_response

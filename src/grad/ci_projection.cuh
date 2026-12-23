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
__global__ void ci_direct_dots(int n, int rows, int start, int count, int panels,
                               const double* e, const double* projected, double* dots) {
  const int i=blockIdx.x, q=blockIdx.y;
  const int c=i/n+n*(i%n), j=max(i,q);
  const double* a=e+(j*(j+1)/2+min(i,q))*count;
  const double* b=projected+c*panels*rows+start;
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
      dst=start ? dst+sum : sum;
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

__global__ void ci_project_finish(int rows, int p, int states, int panels,
                                  const uint64_t* off, const uint32_t* col, const double* val,
                                  const double* ket, const double* zero, const double* product,
                                  const double* extra, double* out) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x, s=blockIdx.y;
  if (r>=rows) return;
  double sum=product[s*rows+r];
  if (extra && !s) sum+=extra[r];
  sum+=zero[s]*ket[r];
  for (int ij=0; ij<p; ++ij) {
    const int row=ij*rows+r;
    const double* src=product+(states+ij*panels+s)*rows;
    double part=0.;
    for (uint64_t k=off[row]; k<off[row+1]; ++k) {
      double v=src[col[k]];
      if (extra && !s) v+=extra[(ij+1)*rows+col[k]];
      part+=val[k]*v;
    }
    sum+=part;
  }
  out[r+rows*s]=sum;
}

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
  gpu::Buffer<uint32_t> col;
  gpu::Buffer<> val, df;
  ~CIProjectionInputs() {
    if (words) {
      cudaSetDevice(session->opt.device);
      session->pinned-=words;
    }
  }
};

struct CIProjection::Impl {
  int n, rows, moduli;
  size_t slab, cap;
  size_t fp64=0, compact=0, expanded=0, reserved=0, reused=0;
  bool shared=false;
  std::shared_ptr<const CIProjectionInputs> inputs;
  std::unique_ptr<gpu::ozaki::Route> route;
  ~Impl() {
    if (inputs) {
      cudaSetDevice(session->opt.device);
      session->pinned-=reserved;
      const auto stats=route ? route->stats : gpu::ozaki::Stats{};
      std::printf("CAS_RESPONSE_CI compact=%zu expanded=%zu requested=%d int8_calls=%zu fp64_calls=%zu "
                  "probes=%zu rejected=%zu error=%.6g ratio=%.4g scratch_bytes=%zu "
                  "shared=%d cached_df_bytes=%zu reused_bytes=%zu\n",
                  compact,expanded,moduli,
                  stats.ozaki_calls,fp64,stats.ozaki_probes,stats.ozaki_rejected,
                  stats.ozaki_error,stats.ozaki_ratio,reserved*8,int(shared),inputs->df.count*8,reused*8);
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
                          std::shared_ptr<const CIProjectionInputs>* lease, const vector<double>* state_df) {
  if (!enabled() || data_ || n<1 || n>16 || rows<=0 || !max_slab) return false;
  const int p=n*n, pairs=p*(p+1)/2;
  if (rows>INT_MAX/(4*p+8) || size_t(rows)*p<131072 || !eligible(rows,p,pairs) ||
      offsets.size()!=size_t(rows)*p+1 || columns.size()!=values.size() ||
      offsets.back()!=values.size() || columns.empty()) return false;
  Context& x=*session;
  try {
    check(cudaSetDevice(x.opt.device));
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
    const size_t cap=std::min(x.cap-x.pinned+live,
        gpu::MemoryBudget{avail+(x.scratch.count+live)*8,total}.available(x.opt.fraction,budget)/8);
    const size_t fixed=offsets.size()+(columns.size()+1)/2+values.size();
    if (std::max(live,fixed)+size_t(rows)*(6*p+8)+size_t(4*p+4)*pairs+
        std::min<size_t>({max_slab,size_t(rows),1024})*pairs>cap) return false;
    std::unique_ptr<Impl> a(new Impl);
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
      in->off.upload(offsets);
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
  if (!data_ || !enabled() || !ket || !first || states<1 || states>64) return false;
  auto& a=*data_;
  const int n=a.n, rows=a.rows, p=n*n, pairs=p*(p+1)/2;
  const int panels=states+int(direct), other=int(second!=nullptr);
  if (width<1 || width>p || rows>INT_MAX/(states+p*panels)) return false;
  size_t block_words=0;
  for (int i=0; i<p; i+=width) {
    const int end=std::min(p,i+width);
    block_words+=size_t(end-i)*end*(end+1)/2;
  }
  if (weights.size()!=size_t(states)*(1+p+pairs)+panels*block_words+
      other*(pairs+block_words)) return false;
  const size_t outputs=size_t(rows)*states+(direct ? p : 0);
  const size_t scratch=weights.size()+size_t(rows)*(1+2*p+states+p*panels+other*(1+p))+
                       (direct ? p*p : 0)+outputs;
  if (scratch>=a.cap-a.reserved) return false;
  const size_t room=a.cap-a.reserved-scratch;
  const int slab=std::min(a.slab,room/pairs);
  if (!slab) return false;
  Context& x=*session;
  try {
    // Never shorten a CSF slab to make room for padding or INT8.
    const size_t panel_words=size_t(slab)*pairs, dense_words=size_t(p)*panels*pairs;
    const bool widen=width<p && dense_words<=room-panel_words &&
                     (width<32 || (x.opt.ozaki2 && p*panels>=128));
    if (!x.reserve(scratch+panel_words+(widen ? dense_words : 0))) return false;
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
    const double one=1.,zero=0.;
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
      const double* packed=rhs+ns*pairs;
      const bool trial=x.opt.ozaki2 && slab==rows && pairs>=512 && p*np>=128 &&
                       double(rows)*p*np*pairs>=gpu::ozaki::Route::default_min_work;
      const int span=width*std::max(1,32/(width*np));
      const bool expand=widen && (span>width || trial);
      if (expand) {
        ci_expand<<<dim3((pairs+255)/256,p*np),256,0,cudaStreamPerThread>>>(p,pairs,width,np,packed,dense);
        check(cudaGetLastError());
      }
      // Report the original triangular workload independently of padding.
      flops+=2.*rows*(ns*pairs+np*block_words);
      for (int start=0; start<rows; start+=slab) {
        const int count=std::min(rows-start,slab);
        gpu::csf_pairs<true><<<gpu::csf_prefix_grid(count,p),dim3(32,8),0,cudaStreamPerThread>>>(
            n,rows,start,count,ops,trans,panel);
        check(cudaGetLastError());
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,count,ns,pairs,&one,
                          panel,count,rhs,pairs,&zero,target+start,rows));
        double* dst=target+start+rows*ns;
        // Merge neighbouring prefixes up to a warp of columns. FP64
        // skips the remaining structural zeros at the end of each band.
        const int step=expand ? span : width;
        auto native=[&] {
          const double* block=expand ? dense : packed;
          for (int i=0; i<p; i+=step) {
            const int end=std::min(p,i+step), k=end*(end+1)/2, cols=(end-i)*np;
            const int ld=expand ? pairs : k;
            check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,count,cols,k,&one,
                              panel,count,block,ld,&zero,dst+rows*i*np,rows));
            block+=size_t(ld)*cols;
          }
        };
        if (expand) ++a.expanded; else ++a.compact;
        const size_t before=a.route ? a.route->stats.ozaki_calls : 0;
        if (trial && (expand || width==p)) {
          // Only a complete slab has the dense leading dimension needed
          // by GEMMul8. The panel is overwritten even at the same address.
          if (!a.route) a.route.reset(new gpu::ozaki::Route(1,a.cap*8,a.moduli));
          const size_t limit=std::min(a.cap,x.cap-x.pinned+a.reserved);
          const size_t spare=limit-std::min(limit,x.scratch.count);
          a.route->gemm_with_native(x.blas.h,CUBLAS_OP_N,rows,p*np,pairs,panel,
                                    expand ? dense : packed,dst,false,false,spare*8,native);
          const size_t now=(a.route->bytes()+7)/8;
          x.pinned=x.pinned-a.reserved+now;
          a.reserved=now;
          x.peak=std::max(x.peak,x.pinned+x.scratch.count);
        } else native();
        if (!a.route || a.route->stats.ozaki_calls==before) a.fp64+=(p+step-1)/step;
        if (direct && !pass) {
          ci_direct_dots<<<dim3(p,p),256,0,cudaStreamPerThread>>>(
              n,rows,start,count,np,panel,target+rows*(ns+states),dots);
          check(cudaGetLastError());
        }
      }
      if (!pass) {
        check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,ns,p,&one,d,rows,
                          w+states,p,&one,prod,rows));
        flops+=2.*rows*ns*p;
      }
      rhs+=ns*pairs+np*block_words;
    }
    if (direct) {
      ci_direct_finish<<<(p+127)/128,128,0,cudaStreamPerThread>>>(p,dots,out+rows*states);
      check(cudaGetLastError());
    }
    ci_project_finish<<<dim3((rows+127)/128,states),128,0,cudaStreamPerThread>>>(
        rows,p,states,panels,in.off.p,in.col.p,in.val.p,c,w,prod,other ? extra : nullptr,out);
    check(cudaGetLastError());
    if (!x.download("ci_projection",flops,out,outputs)) return false;
    result.assign(x.result.begin(),x.result.begin()+outputs);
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
    long double aa=0.,bb=0.,dd=0.;
    for (size_t i=start; i<end; ++i) {
      const long double u=result[i],v=ref[i];
      aa+=u*u; bb+=v*v; dd+=(u-v)*(u-v);
    }
    ++record.checked;
    const double err=std::sqrt(dd);
    record.max_error=std::max(record.max_error,err);
    if (!std::isfinite(err) || err>1.e-11*std::sqrt(std::max({1.L,aa,bb}))) {
      ++record.failed;
      data_.reset();
      return false;
    }
    start=end;
  }
  return true;
}

} } // bagel::cas_response

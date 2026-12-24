// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/z_ci.h>
#include <type_traits>
#include <src/multi/casscf/cuda/ci/ci.h>
#include <src/grad/z_gram.cuh>

// Included after the response session and its memory accounting.
namespace bagel { namespace cas_response {
namespace {

// Use the same root grouping for excitation and final reduction.
template<class Launch>
void dispatch_z_roots(int states,Launch launch) {
  if (states%3==0) launch(std::integral_constant<int,3>{});
  else if (states%2==0) launch(std::integral_constant<int,2>{});
  else launch(std::integral_constant<int,1>{});
}

// Read each CSR entry once for several roots. Keep independent accumulators
// so that the order of the products in each row does not change.
template<int Roots>
__global__ void z_excite(int n,int rows,const uint64_t* offsets,const uint32_t* columns,
                         const double* values,const double* z,double* ord,double* packed) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  const int j=blockIdx.y/n, i=blockIdx.y%n, first=blockIdx.z*Roots;
  if (r>=rows || i>j) return;
  const int a=r+rows*(i+n*j), b=r+rows*(j+n*i);
  const int q=n*(n+1)/2;
  double x[Roots]={},y[Roots]={};
  for (uint64_t k=offsets[a];k<offsets[a+1];++k) {
    const double v=values[k];
    const int col=columns[k];
    #pragma unroll
    for (int l=0;l<Roots;++l) x[l]+=v*z[col+(first+l)*rows];
  }
  if (i!=j) {
    for (uint64_t k=offsets[b];k<offsets[b+1];++k) {
      const double v=values[k];
      const int col=columns[k];
      #pragma unroll
      for (int l=0;l<Roots;++l) y[l]+=v*z[col+(first+l)*rows];
    }
  }
  #pragma unroll
  for (int l=0;l<Roots;++l) {
    const int s=first+l;
    ord[a+s*n*n*rows]=x[l];
    if (i!=j) ord[b+s*n*n*rows]=y[l];
    packed[r+rows*(i+j*(j+1)/2+s*q)]=x[l]+y[l];
  }
}

// Both Hamiltonians have been applied. The roots and directions use
// identical ordered links, with a separate state shift for each root.
template<int Roots,int Batch>
__global__ void z_reduce(int n,int rows,int states,const uint64_t* offsets,const uint32_t* columns,
                         const double* values,const double* w,const double* z,const double* shifts,
                         double scale,double* image) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  const int first=blockIdx.y*Roots;
  if (r>=rows) return;
  const int q=n*(n+1)/2;
  const size_t stride=size_t(rows)*(q+1);
  double sum[Roots*Batch];
  #pragma unroll
  for (int l=0;l<Roots*Batch;++l) {
    const int s=first+l%Roots;
    const size_t lane=s+(l/Roots)*states;
    sum[l]=w[lane*stride+q*rows+r]+shifts[s]*z[lane*rows+r];
  }
  for (int j=0;j<n;++j)
    for (int i=0;i<n;++i) {
      const int a=r+rows*(i+n*j);
      const int u=max(i,j);
      const double* col=w+rows*(min(i,j)+u*(u+1)/2);
      for (uint64_t k=offsets[a];k<offsets[a+1];++k) {
        const double v=values[k];
        const double* entry=col+columns[k];
        #pragma unroll
        for (int l=0;l<Roots*Batch;++l)
          sum[l]+=v*entry[(first+l%Roots+(l/Roots)*states)*stride];
      }
    }
  #pragma unroll
  for (int l=0;l<Roots*Batch;++l)
    image[r+rows*(first+l%Roots+(l/Roots)*states)]=sum[l]*scale;
}
} // namespace

struct ZCI::Impl {
  int n,rows,p,q,states,batch;
  int splits=-1;
  size_t words=0;
  unsigned checked=0;
  ZWorkspace lease;
  std::unique_ptr<gpu::CasGenerators> graph;
  size_t streamed_words=0, partial_words=0;
  gpu::Buffer<uint64_t> offsets;
  gpu::Buffer<uint32_t> columns;
  gpu::Buffer<> values,refs,trial_z,work;
  vector<double> h;
  // The batched route borrows the pending Hamiltonian panel. The streamed
  // route reserves a smaller set of partial products alongside one root.
  void gram(Context& x,int roots,const double* ord,const double* right,
            double* product,double* pending,size_t room) {
    const ZGram shape{rows,p,q+1,roots};
    const auto library=[&] {
      const double one=1.,zero=0.;
      check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,q+1,rows,&one,
            ord,rows,rows*p,right,rows,rows*(q+1),&zero,product,p,p*(q+1),roots));
    };
    const auto split=[&](double* dst) {
      shape.multiply(splits,ord,right,pending,dst);
    };
    if (splits>0) return split(product);
    if (splits==0) return library();
    splits=rows<4096 || rows/p<3 ? 0 : shape.choose(x,room);
    if (!splits) return library();
    if (!shape.probe(x,ZGram::Audit::Roots,splits,pending,product,library,split)) splits=0;
  }
  // The last column produces the one-electron action in the same GEMM.
  void pack(const double* h1,const double* h2) {
    h.resize(q*(q+1));
    for (int i=0;i<q*q;++i) h[i]=0.5*h2[i];
    std::copy_n(h1,q,h.data()+q*q);
  }
  bool prepare_streamed(Context& x,const gpu::CiCsr& ex,const vector<vector<double>>& reference) {
    if (n<2 || n>14 || rows>(1<<22) || states>3 || !ex.nnz || ex.nnz>UINT_MAX) return false;
    const size_t r=rows,m=r*states,g=p*(q+1);
    // One packed pair index per row, one 5-byte link per edge and a
    // dictionary of at most 65536 doubles. No Davidson or determinant maps.
    const size_t graph_max=(4*(r*q+1)+5*ex.nnz+7)/8+65536;
    const size_t resident=graph_max+5*m;
    partial_words=r*(q+1)/16;
    streamed_words=r*(p+q+1)+states*g+q*(q+1)+partial_words;
    const size_t final_words=2*r*p+states*p*(p+1);
    const size_t staging=(std::min<size_t>(r+1,1u<<20)*8+
                          std::min<size_t>(ex.nnz,1u<<23)*12+7)/8;
    const size_t needed=std::max({streamed_words,final_words,staging});
    lease.prepare_streamed(resident,needed);
    if (resident>x.cap/3 || resident+needed>x.cap-x.pinned) {
      ++x.misses;
      return false;
    }
    check(cudaSetDevice(x.opt.device));
    // The graph builder streams verification tiles from the host table.
    // Release any old transient buffer before its CUB scan and row checks.
    x.scratch.clear();
    const auto before=gpu::device_traffic();
    graph=gpu::make_cas_generators(n,rows,states,ex);
    x.h2d+=(gpu::device_traffic().h2d-before.h2d+7)/8;
    x.d2h+=(gpu::device_traffic().d2h-before.d2h+7)/8;
    if (!graph || graph->bytes()>graph_max*8) return false;
    refs.resize(m);
    trial_z.resize(2*m);
    work.resize(2*m);
    for (int s=0;s<states;++s) x.upload(refs.p+s*r,reference[s].data(),r);
    words=(graph->bytes()+7)/8+5*m;
    x.pinned+=words;
    x.peak=std::max(x.peak,x.pinned);
    std::printf("CAS_RESPONSE_Z_STREAMED rows=%d roots=%d edges=%zu graph_bytes=%zu resident_bytes=%zu "
                "trial_bytes=%zu final_bytes=%zu verified=1\n",
                rows,states,ex.nnz,graph->bytes(),words*8,streamed_words*8,final_words*8);
    return true;
  }
  // Ordered and packed columns have different meanings. Release the ordered
  // projection after its Gram and reuse the storage for the Hamiltonian.
  void sigma(Context& x,const double* c,const double* hdev,double* out) {
    const double one=1.,zero=0.;
    double* w=x.scratch.p;
    double* packed=w+size_t(rows)*p;
    graph->project(c,packed);
    check(cublasDgemm(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,q+1,q,&one,
                      packed,rows,hdev,q,&zero,w,rows));
    graph->reduce(w,packed,out);
  }
  bool stream_trial(Context& x,const vector<double>& weights,const vector<const double*>& z,
                    const double* h1,const double* h2,vector<double>& sum) {
    if (!x.reserve(streamed_words)) return false;
    const size_t r=rows,m=r*states,g=p*(q+1);
    double* ord=x.scratch.p;
    double* right=ord+r*p;
    double* product=right+r*(q+1);
    double* hdev=product+states*g;
    if (h1) {
      pack(h1,h2);
      x.upload(hdev,h.data(),h.size());
    }
    sum.assign(batch*g,0.);
    for (int b=0;b<batch;++b) {
      double* trial=trial_z.p+b*m;
      x.upload(trial,z[b],m);
      for (int s=0;s<states;++s) {
        const double* c=refs.p+s*r;
        graph->ordered(trial+s*r,ord);
        graph->project(c,right);
        check(cudaMemcpyAsync(right+r*q,c,r*sizeof(double),cudaMemcpyDeviceToDevice,cudaStreamPerThread));
        gram(x,1,ord,right,product+s*g,hdev+q*(q+1),partial_words);
        if (h1) sigma(x,trial+s*r,hdev,work.p+b*m+s*r);
      }
      if (!x.download("z_ci_trial",2.*m*(q+1)*(p+(h1 ? q : 0)),product,states*g)) return false;
      for (int s=0;s<states;++s)
        for (size_t k=0;k<g;++k) sum[b*g+k]+=weights[s]*x.result[s*g+k];
    }
    return true;
  }
  bool stream_finish(Context& x,const vector<const double*>& h1,const vector<const double*>& h2,
                     const vector<double>& shifts,double lambda,vector<double>& image) {
    const size_t r=rows,m=r*states;
    if (!x.reserve(r*(p+q+1)+q*(q+1))) return false;
    double* induced=x.scratch.p+r*(p+q);
    double* hdev=induced+r;
    const double scale=1./(lambda*lambda);
    for (int b=0;b<batch;++b) {
      pack(h1[b],h2[b]);
      x.upload(hdev,h.data(),h.size());
      for (int s=0;s<states;++s) {
        const size_t offset=b*m+s*r;
        sigma(x,refs.p+s*r,hdev,induced);
        double* out=work.p+offset;
        check(cublasDaxpy(x.blas.h,rows,&lambda,induced,1,out,1));
        check(cublasDaxpy(x.blas.h,rows,&shifts[s],trial_z.p+offset,1,out,1));
        check(cublasDscal(x.blas.h,rows,&scale,out,1));
      }
    }
    if (!x.download("z_ci_image",2.*m*q*(q+1)*batch,work.p,m*batch)) return false;
    image.assign(x.result.begin(),x.result.begin()+m*batch);
    checked|=1u<<batch;
    return true;
  }
  ~Impl() {
    if (words) {
      cudaSetDevice(session->opt.device);
      session->release(words);
    }
  }
};

ZCI::ZCI()=default;
ZCI::~ZCI()=default;

bool ZCI::streamed() const {
  return data_ && bool(data_->graph);
}

bool ZCI::checking() const {
  return verify_enabled() || !(data_->checked & (1u<<data_->batch));
}

bool ZCI::compare(const char* name,const double* a,const double* b,size_t count) {
  ResponseNorm norm;
  norm.add(a,b,count);
  if (!norm.check_response(session->counts[name])) {
    if (data_ && data_->splits>0) {
      data_->splits=0;
      data_->checked=0;
      return false;
    }
    disabled_=true;
    data_.reset();
    return false;
  }
  return true;
}

bool ZCI::trial(int n,int rows,const vector<double>& weights,
                const vector<uint64_t>& off,const vector<uint32_t>& col,const vector<double>& val,
                const vector<vector<double>>& pairs,const vector<vector<double>>& refs,
                const vector<const double*>& z,const double* h1,const double* h2,vector<double>& gram) {
  if (disabled_ || !enabled() || z.empty() || z.size()>2 || n<1 || n>32 ||
      rows<1 || weights.empty() || weights.size()>65535) return false;
  const int p=n*n,q=n*(n+1)/2,states=weights.size(),batch=z.size();
  const size_t m=size_t(rows)*states,g=size_t(p)*(q+1);
  if (m>INT_MAX || m*q<65536 || !eligible(rows*states,p,q) ||
      (!h1 && !streamed()) || bool(h1)!=bool(h2)) return false;
  Context& x=*session;
  try {
    const size_t temp=m*(p+q)+states*g+q*(q+1);
    if (!data_) {
      const size_t resident=off.size()+(col.size()+1)/2+val.size()+m*(q+1+2*(q+2));
      if (off.size()!=size_t(rows)*p+1 || col.size()!=val.size() || off.back()!=val.size() ||
          (!pairs.empty() && pairs.size()!=weights.size()) || refs.size()!=weights.size()) return false;
      for (int s=0;s<states;++s)
        if ((!pairs.empty() && pairs[s].size()!=size_t(rows)*q) || refs[s].size()!=size_t(rows)) return false;
      auto d=std::make_unique<Impl>();
      d->n=n; d->rows=rows; d->p=p; d->q=q; d->states=states; d->batch=batch;
      if (pairs.empty() || m>INT_MAX/size_t(p+q+2) || resident+temp>x.cap-x.pinned || resident>x.cap/3) {
        if (!d->prepare_streamed(x,{off.data(),col.data(),val.data(),val.size()},refs)) {
          disabled_=true;
          return false;
        }
        data_=std::move(d);
        return data_->stream_trial(x,weights,z,h1,h2,gram);
      }
      if (x.scratch.count>x.cap-x.pinned-resident) x.scratch.clear();
      const bool joined=batch==2 && temp+states*g<=x.cap-x.pinned-resident;
      if (!x.reserve(temp+(joined ? states*g : 0))) return false;
      d->offsets.upload(off);
      d->columns.upload(col);
      d->values.upload(val);
      x.h2d+=off.size()+(col.size()+1)/2+val.size();
      d->refs.resize(m*(q+1));
      d->trial_z.resize(m*2);
      d->work.resize(2*m*(q+1));
      for (int s=0;s<states;++s) {
        double* dst=d->refs.p+s*rows*(q+1);
        x.upload(dst,pairs[s].data(),rows*q);
        x.upload(dst+rows*q,refs[s].data(),rows);
      }
      d->words=resident;
      x.pinned+=resident;
      x.peak=std::max(x.peak,x.pinned+x.scratch.count);
      data_=std::move(d);
    }
    auto& d=*data_;
    if (d.n!=n || d.rows!=rows || d.states!=states) return false;
    d.batch=batch;
    if (d.graph) return d.stream_trial(x,weights,z,h1,h2,gram);
    // Keep both small products when the existing allowance permits it.
    // The larger ordered and packed panels are still shared by all directions.
    const bool together=batch==2 && temp+states*g<=x.cap-x.pinned;
    if (!x.reserve(temp+(together ? states*g : 0))) return false;
    d.pack(h1,h2);
    double* ord=x.scratch.p;
    double* packed=ord+m*p;
    double* product=packed+m*q;
    double* h=product+(together ? 2 : 1)*states*g;
    x.upload(h,d.h.data(),d.h.size());
    for (int b=0;b<batch;++b) x.upload(d.trial_z.p+b*m,z[b],m);
    gram.assign(batch*g,0.);
    const double one=1.,zero=0.;
    for (int b=0;b<batch;++b) {
      double* trial=d.trial_z.p+b*m;
      const auto excite=[&](auto width) {
        constexpr int roots=decltype(width)::value;
        z_excite<roots><<<dim3((rows+127)/128,p,states/roots),128,0,cudaStreamPerThread>>>(
            n,rows,d.offsets.p,d.columns.p,d.values.p,trial,ord,packed);
      };
      dispatch_z_roots(states,excite);
      check(cudaGetLastError());
      double* w=d.work.p+b*m*(q+1);
      d.gram(x,states,ord,d.refs.p,product+(together ? b*states*g : 0),w,m*(q+1));
      const auto hamiltonian=[&] {
        check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,q+1,q,&one,
              packed,rows,rows*q,h,q,0,&zero,w,rows,rows*(q+1),states));
      };
      // Only the Gram is needed to start the host orbital response. Queue
      // the last H*Z after that copy; the next scratch user and finish()
      // are ordered on this same per-thread stream. No host input remains
      // in flight. Keep first-use and explicit audits fully synchronous.
      const bool overlap=b+1==batch && !checking();
      if (!overlap) hamiltonian();
      if (together && b==0) continue;
      const int count=together ? batch : 1;
      if (!x.download("z_ci_trial",2.*m*(q+1)*(p+q)*count,product,count*states*g)) return false;
      if (together) ++x.counts["z_ci_trial"].calls;
      if (overlap) hamiltonian();
      for (int i=0;i<count;++i)
        for (int s=0;s<states;++s)
          for (size_t k=0;k<g;++k)
            gram[(together ? i : b)*g+k]+=weights[s]*x.result[(i*states+s)*g+k];
    }
    return true;
  } catch (const std::exception&) {
    data_.reset();
    x.failed();
    return false;
  }
}

bool ZCI::finish(const vector<const double*>& h1,const vector<const double*>& h2,
                 const vector<double>& shifts,double lambda,vector<double>& image) {
  if (!enabled() || !data_ || disabled_) return false;
  Context& x=*session;
  auto& d=*data_;
  const int rows=d.rows,states=d.states,q=d.q;
  const size_t m=size_t(rows)*states;
  try {
    if (h1.size()!=size_t(d.batch) || h2.size()!=h1.size() || shifts.size()!=size_t(states)) return false;
    if (d.graph) return d.stream_finish(x,h1,h2,shifts,lambda,image);
    if (!x.reserve(m*d.batch+q*(q+1)+states)) return false;
    double* out=x.scratch.p;
    double* h=out+m*d.batch;
    double* shift=h+q*(q+1);
    const double one=1.;
    x.upload(shift,shifts.data(),states);
    for (int b=0;b<d.batch;++b) {
      d.pack(h1[b],h2[b]);
      x.upload(h,d.h.data(),q*(q+1));
      double* w=d.work.p+b*m*(q+1);
      check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,q+1,q,&lambda,
            d.refs.p,rows,rows*(q+1),h,q,0,&one,w,rows,rows*(q+1),states));
    }
    const auto reduce=[&](auto width,auto directions) {
      constexpr int roots=decltype(width)::value, batch=decltype(directions)::value;
      z_reduce<roots,batch><<<dim3((rows+127)/128,states/roots),128,0,cudaStreamPerThread>>>(
          d.n,rows,states,d.offsets.p,d.columns.p,d.values.p,d.work.p,d.trial_z.p,shift,
          1./(lambda*lambda),out);
    };
    const auto dispatch=[&](auto roots) {
      if (d.batch==2) reduce(roots,std::integral_constant<int,2>{});
      else reduce(roots,std::integral_constant<int,1>{});
    };
    dispatch_z_roots(states,dispatch);
    check(cudaGetLastError());
    if (!x.download("z_ci_image",2.*m*q*(q+1)*d.batch,out,m*d.batch)) return false;
    image.assign(x.result.begin(),x.result.begin()+m*d.batch);
    d.checked|=1u<<d.batch;
    return true;
  } catch (const std::exception&) {
    data_.reset();
    x.failed();
    return false;
  }
}

// Unscaled ordered transition densities for the final Z contraction.
// The Gram is (E C)^T (E Z), unlike the trial's (E Z)^T (S C).
bool ZCI::ordered_rdms(const double* z,const vector<double>& weights,vector<double>& one,
                       vector<double>& gram) {
  if (!enabled() || !streamed() || disabled_ || !z || weights.size()!=size_t(data_->states)) return false;
  if (!data_->checked && !verify_enabled()) return false;
  Context& x=*session;
  auto& d=*data_;
  const int r=d.rows,p=d.p;
  const size_t n=size_t(r)*p,stride=p*(p+1);
  try {
    if (!x.reserve(2*n+d.states*stride)) return false;
    double* left=x.scratch.p;
    double* right=left+n;
    double* result=right+n;
    const double alpha=1.,zero=0.;
    x.upload(d.trial_z.p,z,size_t(r)*d.states);
    for (int s=0;s<d.states;++s) {
      const double* c=d.refs.p+s*r;
      d.graph->ordered(c,left);
      d.graph->ordered(d.trial_z.p+s*r,right);
      double* out=result+s*stride;
      check(cublasDgemv(x.blas.h,CUBLAS_OP_T,r,p,&alpha,right,r,c,1,&zero,out,1));
      check(cublasDgemm(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,p,r,&alpha,left,r,right,r,&zero,out+p,p));
    }
    if (!x.download("z_ci_ordered",2.*r*stride*d.states,result,stride*d.states)) return false;
    one.assign(p,0.);
    gram.assign(p*p,0.);
    for (int s=0;s<d.states;++s) {
      const double* out=x.result.data()+s*stride;
      for (int i=0;i<p;++i) one[i]+=weights[s]*out[i];
      for (int i=0;i<p*p;++i) gram[i]+=weights[s]*out[i+p];
    }
    return true;
  } catch (const std::exception&) {
    data_.reset();
    x.failed();
    return false;
  }
}

} } // bagel::cas_response

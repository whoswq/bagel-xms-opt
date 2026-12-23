// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/grad/z_ci.h>

// Included after the response session and its memory accounting.
namespace bagel { namespace cas_response {
namespace {

// The two ordered excitations contribute to different density elements,
// but only their sum is required by the Hamiltonian.
__global__ void z_excite(int n,int rows,const uint64_t* offsets,const uint32_t* columns,
                         const double* values,const double* z,double* ord,double* packed) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  const int j=blockIdx.y/n, i=blockIdx.y%n, s=blockIdx.z;
  if (r>=rows || i>j) return;
  const int a=r+rows*(i+n*j), b=r+rows*(j+n*i);
  z+=s*rows;
  ord+=s*n*n*rows;
  double x=0.,y=0.;
  for (uint64_t k=offsets[a];k<offsets[a+1];++k) x+=values[k]*z[columns[k]];
  ord[a]=x;
  if (i!=j) {
    for (uint64_t k=offsets[b];k<offsets[b+1];++k) y+=values[k]*z[columns[k]];
    ord[b]=y;
  }
  packed[r+rows*(i+j*(j+1)/2+s*(n*(n+1)/2))]=x+y;
}

// Each thread owns a row. Lanes traverse adjacent CSFs, so the CSR boundaries
// and the final output are coalesced. Every row has a fixed reduction order.
__global__ void z_reduce(int n,int rows,const uint64_t* offsets,const uint32_t* columns,
                         const double* values,const double* w,const double* z,const double* shifts,
                         double scale,double* image) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  const int s=blockIdx.y;
  if (r>=rows) return;
  const int q=n*(n+1)/2;
  w+=s*rows*(q+1);
  double sum=w[q*rows+r]+shifts[s]*z[r+rows*s];
  for (int j=0;j<n;++j)
    for (int i=0;i<n;++i) {
      const int a=r+rows*(i+n*j);
      const int u=max(i,j);
      const double* col=w+rows*(min(i,j)+u*(u+1)/2);
      for (uint64_t k=offsets[a];k<offsets[a+1];++k) sum+=values[k]*col[columns[k]];
    }
  image[r+rows*s]=sum*scale;
}
} // namespace

struct ZCI::Impl {
  int n,rows,p,q,states,batch;
  size_t words=0;
  unsigned checked=0;
  gpu::Buffer<uint64_t> offsets;
  gpu::Buffer<uint32_t> columns;
  gpu::Buffer<> values,refs,trial_z,work;
  vector<double> h;
  // The last column produces the one-electron action in the same GEMM.
  void pack(const double* h1,const double* h2) {
    h.resize(q*(q+1));
    for (int i=0;i<q*q;++i) h[i]=0.5*h2[i];
    std::copy_n(h1,q,h.data()+q*q);
  }
  ~Impl() {
    if (words) {
      cudaSetDevice(session->opt.device);
      session->pinned-=words;
    }
  }
};

ZCI::ZCI()=default;
ZCI::~ZCI()=default;

bool ZCI::checking() const {
  return verify_enabled() || !(data_->checked & (1u<<data_->batch));
}

bool ZCI::compare(const char* name,const double* a,const double* b,size_t count) {
  auto& record=session->counts[name];
  long double aa=0.,bb=0.,dd=0.;
  for (size_t i=0;i<count;++i) {
    const long double x=a[i],y=b[i];
    aa+=x*x; bb+=y*y; dd+=(x-y)*(x-y);
  }
  const double err=std::sqrt(dd);
  ++record.checked;
  record.max_error=std::max(record.max_error,err);
  if (!std::isfinite(err) || err>1.e-11*std::sqrt(std::max({1.L,aa,bb}))) {
    ++record.failed;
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
  if (m>INT_MAX/size_t(p+q+2) || m*q<65536 || !eligible(rows*states,p,q)) return false;
  Context& x=*session;
  try {
    const size_t temp=m*(p+q)+states*g+q*(q+1);
    if (!data_) {
      const size_t resident=off.size()+(col.size()+1)/2+val.size()+m*(q+1+2*(q+2));
      if (resident+temp>x.cap-x.pinned || resident>x.cap/3 ||
          off.size()!=size_t(rows)*p+1 || col.size()!=val.size() || off.back()!=val.size() ||
          pairs.size()!=weights.size() || refs.size()!=weights.size()) return false;
      for (int s=0;s<states;++s)
        if (pairs[s].size()!=size_t(rows)*q || refs[s].size()!=size_t(rows)) return false;
      if (x.scratch.count>x.cap-x.pinned-resident) x.scratch.clear();
      if (!x.reserve(temp)) return false;
      auto d=std::make_unique<Impl>();
      d->n=n; d->rows=rows; d->p=p; d->q=q; d->states=states;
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
    if (!x.reserve(temp)) return false;
    d.batch=batch;
    d.pack(h1,h2);
    double* ord=x.scratch.p;
    double* packed=ord+m*p;
    double* product=packed+m*q;
    double* h=product+states*g;
    x.upload(h,d.h.data(),d.h.size());
    gram.assign(batch*g,0.);
    const double one=1.,zero=0.;
    for (int b=0;b<batch;++b) {
      double* trial=d.trial_z.p+b*m;
      x.upload(trial,z[b],m);
      z_excite<<<dim3((rows+127)/128,p,states),128,0,cudaStreamPerThread>>>(
          n,rows,d.offsets.p,d.columns.p,d.values.p,trial,ord,packed);
      check(cudaGetLastError());
      check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,q+1,rows,&one,
            ord,rows,rows*p,d.refs.p,rows,rows*(q+1),&zero,product,p,g,states));
      check(cublasDgemmStridedBatched(x.blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,q+1,q,&one,
            packed,rows,rows*q,h,q,0,&zero,d.work.p+b*m*(q+1),rows,rows*(q+1),states));
      if (!x.download("z_ci_trial",2.*m*(q+1)*(p+q),product,states*g)) return false;
      for (int s=0;s<states;++s)
        for (size_t k=0;k<g;++k) gram[b*g+k]+=weights[s]*x.result[s*g+k];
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
      z_reduce<<<dim3((rows+127)/128,states),128,0,cudaStreamPerThread>>>(
          d.n,rows,d.offsets.p,d.columns.p,d.values.p,w,d.trial_z.p+b*m,shift,1./(lambda*lambda),out+b*m);
      check(cudaGetLastError());
    }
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

} } // bagel::cas_response

// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/fock.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>

namespace bagel { namespace gpu {
namespace {
constexpr double one=1.,zero=0.;
constexpr auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;

__host__ __device__ size_t triangle(int n) { return size_t(n)*(n+1)/2; }

// Expand only the AO columns consumed by the next batched product.
__global__ void expand(const double* tri, double* panel, int q, int n, int start) {
  const int i=blockIdx.x,j=start+blockIdx.y;
  const size_t src=triangle(max(i,j))+min(i,j), dst=i+size_t(n)*blockIdx.y;
  for (int k=threadIdx.x;k<q;k+=blockDim.x) panel[dst*q+k]=tri[src*q+k];
}

// The packed CASSCF representation can also have pair as its fast index.
__global__ void expand_transposed(const double* tri, double* panel, int q, int n, int start) {
  __shared__ double tile[32][33];
  const int x=threadIdx.x, i0=32*blockIdx.x, k0=32*blockIdx.y, j=start+blockIdx.z;
  const int i=i0+x;
  if (i<n) {
    const size_t pair=triangle(max(i,j))+min(i,j);
    for (int y=threadIdx.y;y<32 && k0+y<q;y+=8)
      tile[y][x]=tri[triangle(n)*(k0+y)+pair];
  }
  __syncthreads();
  if (k0+x<q)
    for (int y=threadIdx.y;y<32 && i0+y<n;y+=8)
      panel[(size_t(n)*blockIdx.z+i0+y)*q+k0+x]=tile[x][y];
}

// As in Fock_base, the lower triangle determines both halves. Capture
// the closed Fock before the unweighted active correction to the SMITH h1.
__global__ void finish_focks(int n, int c, int a, const double* h, const double* j, double* out) {
  const int i=32*blockIdx.x+threadIdx.x,l=8*blockIdx.y+threadIdx.y;
  if (i>=n || l>i) return;
  const int ij=i+n*l,ji=l+n*i;
  const size_t p=triangle(i)+l, nn=size_t(n)*n;
  const double closed=c ? (out[ij]+j[p])+h[ij] : h[ij];
  const double full=a ? (out[nn+ij]+j[p+triangle(n)])+closed : closed;
  const double core=a ? closed+out[2*nn+ij] : closed;
  out[ji]=out[ij]=closed;
  out[nn+ji]=out[nn+ij]=full;
  out[2*nn+ji]=out[2*nn+ij]=core;
}

__global__ void check_factors(size_t size, const double* b, int* bad) {
  for (size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<size;i+=gridDim.x*blockDim.x)
    if (!isfinite(b[i])) atomicExch(bad,1);
}

void finite(const double* x,size_t n) {
  if (!std::all_of(x,x+n,[](double y){return std::isfinite(y);})) throw runtime_error("nonfinite");
}
} // namespace

void caspt2_download_white(CasDF& df,int q,int n,double* dst) {
  if (q<=0 || n<=0 || !dst) throw runtime_error("unsupported_dimensions");
  check(cudaSetDevice(Caspt2Device::current()));
  bool transposed=false;
  const double* src=caspt2_whitened(df,transposed);
  if (!src) throw runtime_error("missing_df");
  const size_t m=triangle(n);
  if (!transposed) {
    check(cudaMemcpy(dst,src,m*q*sizeof(double),cudaMemcpyDeviceToHost));
  } else {
    const size_t panel=std::min<size_t>(m,std::max<size_t>(1,(1u<<20)/q));
    vector<double> tmp(panel*q);
    for (size_t start=0;start<m;start+=panel) {
      const size_t cols=std::min(m-start,panel);
      check(cudaMemcpy2D(tmp.data(),cols*sizeof(double),src+start,m*sizeof(double),cols*sizeof(double),
                         q,cudaMemcpyDeviceToHost));
      for (size_t p=0;p<cols;++p)
        for (int k=0;k<q;++k) dst[(start+p)*q+k]=tmp[cols*k+p];
    }
  }
  device_traffic().d2h+=m*q*sizeof(double);
  finite(dst,m*q);
}

struct Caspt2Fock::Storage {
  int q,n,c,a;
  const double *raw,*metric;
  CasDF* resident;
  size_t budget,peak=0;
  bool ready=false;
  Blas blas;
  Buffer<> kept;

  Storage(int q_,int n_,int closed,int active,const double* b,const double* j,CasDF* df,size_t limit)
      : q(q_),n(n_),c(closed),a(active),raw(b),metric(j),resident(df),budget(limit) {
    if (n<=0 || q<=0 || c<0 || a<0 || c>n || a>n-c || !(c+a) ||
        size_t(n)*n>INT_MAX || size_t(q)*q>INT_MAX || size_t(c+2*a)*std::max(n,q)>INT_MAX)
      throw runtime_error("unsupported_dimensions");
    if (!resident && (!raw || !metric)) throw runtime_error("missing_df");
    check(cudaSetDevice(Caspt2Device::current()));
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,cudaStreamPerThread));
  }

  void require(size_t bytes) {
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    if ((budget && bytes>budget) || bytes>MemoryBudget{free,total}.available(0.8)+kept.count*sizeof(double))
      throw runtime_error("budget");
    peak=std::max(peak,bytes);
  }
};

Caspt2Fock::Caspt2Fock(int q,int n,int c,int a,const double* raw,const double* metric,CasDF* df,size_t budget)
    : data_(new Storage(q,n,c,a,raw,metric,df,budget)) {}
Caspt2Fock::~Caspt2Fock() = default;
size_t Caspt2Fock::bytes() const { return data_->kept.count*sizeof(double); }
size_t Caspt2Fock::peak_bytes() const { return data_->peak; }

void Caspt2Fock::build(const double* coeff,const double* weighted,const double* hcore,
                       double* closed_fock,double* fock1,double* cfock,double* audit_white) {
  auto& d=*data_;
  const int n=d.n,q=d.q,c=d.c,a=d.a,o=c+a,k=o+a;
  if (d.kept.p || !coeff || (a && !weighted) || !hcore || !closed_fock || !fock1 || !cfock)
    throw runtime_error("fock_input");
  const size_t nn=size_t(n)*n,m=triangle(n),nk=size_t(n)*k,half=nk*q;
  const size_t storage=d.resident ? 0 : q*(m+q);
  const int batch=std::min(n,k);
  const size_t scratch=size_t(q)*n*batch;
  d.require((storage+nk+half+std::max(scratch,2*nk+2*q+2*m+4*nn))*sizeof(double));
  auto h=d.blas.h;
  Buffer<> raw,metric,x(nk);
  bool transposed=false;
  const double* tri=nullptr;
  if (d.resident) {
    tri=caspt2_whitened(*d.resident,transposed);
    if (!tri) throw runtime_error("missing_df");
  } else {
    // Create the same whitened input as a resident CASSCF calculation.
    // Apply the metric once, before either orbital rotation. The workspace
    // for the half transform also fits one panel of raw AO pairs.
    raw.resize(q*m);
    metric.upload(d.metric,size_t(q)*q);
    tri=raw.p;
  }
  // All three exchanges share the same expansion and one [C A W] half.
  x.upload(coeff,size_t(n)*o);
  if (a) {
    const size_t len=size_t(n)*a*sizeof(double);
    check(cudaMemcpy(x.p+size_t(n)*o,weighted,len,cudaMemcpyHostToDevice));
    device_traffic().h2d+=len;
  }
  d.kept.resize(half);
  double* const white=d.kept.p;
  {
    Buffer<> work(scratch);
    double* panel=work.p;
    if (!d.resident) {
      for (int start=0;start<n;start+=batch) {
        const int end=std::min(n,start+batch);
        const size_t base=triangle(start);
        for (int j=start;j<end;++j)
          check(cudaMemcpyAsync(panel+q*(triangle(j)-base),d.raw+size_t(j)*n*q,size_t(j+1)*q*sizeof(double),
                                cudaMemcpyHostToDevice,cudaStreamPerThread));
        check(cublasDgemm(h,N,N,q,int(triangle(end)-base),q,&one,metric.p,q,panel,q,&zero,raw.p+q*base,q));
      }
      device_traffic().h2d+=q*m*sizeof(double);
      if (audit_white) raw.download(audit_white,q*m);
    }
    for (int start=0;start<n;start+=batch) {
      const int b=std::min(n-start,batch);
      if (transposed)
        expand_transposed<<<dim3((n+31)/32,(q+31)/32,b),dim3(32,8)>>>(tri,panel,q,n,start);
      else
        expand<<<dim3(n,b),256>>>(tri,panel,q,n,start);
      check(cudaGetLastError());
      check(cublasDgemmStridedBatched(h,N,N,q,k,n,&one,panel,q,size_t(q)*n,x.p,n,0,&zero,
                                      white+size_t(start)*q*k,q,q*k,b));
    }
  }

  // Closed and weighted density sources share the same two-column product.
  Buffer<> density(2*nk),rho(2*q),j(2*m),f(3*nn),core;
  core.upload(hcore,nn);
  check(cudaMemsetAsync(density.p,0,2*nk*sizeof(double),cudaStreamPerThread));
  const double two=2.;
  auto source=[&](int cols,int start,size_t offset) {
    if (!cols) return;
    const double* u=x.p+size_t(start)*n;
    check(cublasDgeam(h,T,T,cols,n,&two,u,n,&zero,u,n,density.p+offset+start,k));
  };
  source(c,0,0);
  source(a,o,nk);
  check(cublasDgemm(h,N,N,q,2,k*n,&one,white,q,density.p,k*n,&zero,rho.p,q));
  check(cublasDgemm(h,transposed ? N : T,N,int(m),2,q,&one,tri,transposed ? int(m) : q,
                    rho.p,q,&zero,j.p,int(m)));
  auto exchange=[&](int cols,int start,double scale,double* dst) {
    if (cols) check(cublasDsyrk(h,CUBLAS_FILL_MODE_LOWER,T,n,q*cols,&scale,
                               white+size_t(q)*start,q*k,&zero,dst,n));
  };
  exchange(c,0,-1.,f.p);
  exchange(a,o,-1.,f.p+nn);
  exchange(a,c,-.5,f.p+2*nn);
  finish_focks<<<dim3((n+31)/32,(n+7)/8),dim3(32,8)>>>(n,c,a,core.p,j.p,f.p);
  check(cudaGetLastError());
  size_t offset=0;
  for (double* out:{closed_fock,fock1,cfock}) {
    check(cudaMemcpy(out,f.p+offset,nn*sizeof(double),cudaMemcpyDeviceToHost));
    device_traffic().d2h+=nn*sizeof(double);
    finite(out,nn);
    offset+=nn;
  }
}

const double* Caspt2Fock::factors(const double* rotated,int core,int virt,const vector<int>& tiles,
                                  const double* rotation) {
  auto& d=*data_;
  const int n=d.n,q=d.q,c=d.c,a=d.a,o=c+a;
  if (d.ready || !d.kept.p || !rotated || core<0 || core>c || virt<0 || virt>n-o ||
      !(a+virt) || core==o) throw runtime_error("factor_dimensions");
  int first=core;
  for (int t:tiles) {
    if (t<=0 || t>o-first) throw runtime_error("factor_tiles");
    first+=t;
  }
  if (first!=o) throw runtime_error("factor_tiles");
  const int ext=a+virt;
  const size_t cols=size_t(n)*ext,cc=rotation ? size_t(c)*c : 0;
  const size_t full=size_t(q)*o*ext, count=size_t(q)*(o-core)*ext;
  d.require((full+std::max(cols,cc)+d.kept.count)*sizeof(double)+sizeof(int));
  auto h=d.blas.h;
  Buffer<> x(std::max(cols,cc)),pairs(full);
  x.upload(rotated+size_t(n)*c,cols);
  // The active columns are unchanged. Apply the small closed rotation
  // after the second transform, thereby avoiding another AO half transform.
  check(cublasDgemm(h,N,N,q*o,ext,n,&one,d.kept.p,q*(o+a),x.p,n,&zero,pairs.p,q*o));
  d.kept.clear();
  d.kept.resize(count);
  if (cc) x.upload(rotation,cc);
  first=core;
  for (int t:tiles) {
    double* dst=d.kept.p+size_t(first-core)*q*ext;
    const int r=rotation ? std::min(t,std::max(0,c-first)) : 0;
    if (r)
      check(cublasDgemmStridedBatched(h,N,N,q,r,c,&one,pairs.p,q,q*o,x.p+size_t(first)*c,c,0,
                                      &zero,dst,q,q*t,ext));
    if (r<t)
      check(cudaMemcpy2DAsync(dst+q*r,size_t(q)*t*sizeof(double),pairs.p+q*(first+r),size_t(q)*o*sizeof(double),
                             size_t(q)*(t-r)*sizeof(double),ext,cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    first+=t;
  }
  Buffer<int> bad(1);
  check(cudaMemsetAsync(bad.p,0,sizeof(int),cudaStreamPerThread));
  check_factors<<<std::min<size_t>(4096,(count+255)/256),256>>>(count,d.kept.p,bad.p);
  check(cudaGetLastError());
  int invalid;
  bad.download(&invalid,1);
  if (invalid) throw runtime_error("nonfinite");
  d.ready=true;
  return d.kept.p;
}

void Caspt2Fock::download(double* host) const {
  if (!host || !data_->ready) throw runtime_error("missing_factors");
  data_->kept.download(host,data_->kept.count);
}

} }

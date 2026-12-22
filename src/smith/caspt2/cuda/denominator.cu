// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/denominator.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <cmath>
#include <climits>
#if defined(BAGEL_CUSOLVER) && __has_include(<cusolverDn.h>)
#include <cusolverDn.h>
#define BAGEL_PT2_SOLVER
#endif

namespace bagel { namespace gpu {
#ifdef BAGEL_PT2_SOLVER
namespace {
void require_solver(cusolverStatus_t rc) {
  if (rc!=CUSOLVER_STATUS_SUCCESS) throw runtime_error("eigensolver");
}
struct Handle {
  cusolverDnHandle_t h{};
  ~Handle() { if (h) cusolverDnDestroy(h); }
};
__global__ void scale_columns(int n, double* a, const double* eig, bool whiten) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
  if (i<n) a[i+j*n]*=whiten ? 1./sqrt(eig[j]) : eig[j];
}
__global__ void symmetrize(int n, double* matrix) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
  if (i<j) matrix[i+n*j]=matrix[j+n*i]=.5*(matrix[i+n*j]+matrix[j+n*i]);
}
__global__ void place(int n,int r,int neg,const double* y,double* out,int* bad) {
  __shared__ double tile[32][33];
  const int i=blockIdx.x*32+threadIdx.x, j=blockIdx.y*32+threadIdx.y;
  for (int k=0;k<32;k+=8) {
    if (i<n && j+k<r) {
      const double v=y[i+n*(j+k)];
      if (!isfinite(v)) atomicExch(bad,1);
      tile[threadIdx.y+k][threadIdx.x]=v;
    }
  }
  __syncthreads();
  const int col=blockIdx.x*32+threadIdx.y, row=blockIdx.y*32+threadIdx.x;
  for (int k=0;k<32;k+=8)
    if (col+k<n && row<r) out[row+(row>=neg ? n-r : 0)+n*(col+k)]=tile[threadIdx.x][threadIdx.y+k];
}
} // namespace
#endif

struct Caspt2Denom::Storage {
  int checked=0, absolute=0;
  size_t bytes=0;
  double error=0.;
#ifdef BAGEL_PT2_SOLVER
  Handle solver;
  Blas blas;
  int n, lwork;
  bool verify;
  Buffer<> memory;
  Buffer<int> status;
  double *s, *w, *wx, *m, *eigen, *scratch, *original;
  vector<double> vals, ref, actual;

  Storage(int dim,size_t limit,bool audit) : n(dim),verify(audit),vals(n) {
    if (n<1 || n>INT_MAX/n) throw runtime_error("dimensions");
    check(cudaSetDevice(Caspt2Device::current()));
    require_solver(cusolverDnCreate(&solver.h));
    require_solver(cusolverDnSetStream(solver.h,cudaStreamPerThread));
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,cudaStreamPerThread));
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    const size_t budget=MemoryBudget{avail,total}.available(0.8,limit);
    const size_t nn=size_t(n)*n;
    const size_t fixed=(verify ? 5 : 4)*nn+n;
    if (fixed>=budget/sizeof(double)) throw runtime_error("budget");
    require_solver(cusolverDnDsyevd_bufferSize(solver.h,CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER,n,nullptr,n,nullptr,&lwork));
    if (lwork<=0) throw runtime_error("workspace");
    bytes=(fixed+lwork)*sizeof(double)+sizeof(int);
    if (bytes>budget) throw runtime_error("budget");
    status.resize(1);
    memory.resize(fixed+lwork);
    s=memory.p;
    w=s+nn;
    wx=w+nn;
    m=wx+nn;
    eigen=m+nn;
    scratch=eigen+n;
    original=scratch+lwork;
  }

  void multiply(int a,int b,int c,const double* left,const double* right,double* out,
                bool transpose_left=false,bool transpose_right=false) {
    const double one=1., zero=0.;
    check(cublasDgemm(blas.h,transpose_left ? CUBLAS_OP_T : CUBLAS_OP_N,
        transpose_right ? CUBLAS_OP_T : CUBLAS_OP_N,a,b,c,&one,left,transpose_left ? c : a,
        right,transpose_right ? b : c,&zero,out,a));
  }

  void diagonalize(int k,double* matrix,double* tmp,double* result) {
    int required;
    require_solver(cusolverDnDsyevd_bufferSize(solver.h,CUSOLVER_EIG_MODE_VECTOR,
        CUBLAS_FILL_MODE_LOWER,k,matrix,k,eigen,&required));
    if (required<=0 || required>lwork) throw runtime_error("workspace");
    const size_t count=size_t(k)*k;
    if (verify) check(cudaMemcpyAsync(original,matrix,count*sizeof(double),cudaMemcpyDeviceToDevice));
    require_solver(cusolverDnDsyevd(solver.h,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                   k,matrix,k,eigen,scratch,lwork,status.p));
    int bad;
    status.download(&bad,1);
    if (bad) throw runtime_error("eigen_convergence");
    check(cudaMemcpy(vals.data(),eigen,k*sizeof(double),cudaMemcpyDeviceToHost));
    for (int j=0;j<k;++j)
      if (!std::isfinite(vals[j]) || (j && vals[j]<vals[j-1])) throw runtime_error("spectrum");
    if (verify) {
      // Signs and rotations within degenerate eigenspaces are arbitrary.
      // Compare the full reconstructed symmetric operator to its input.
      check(cudaMemcpyAsync(tmp,matrix,count*sizeof(double),cudaMemcpyDeviceToDevice));
      scale_columns<<<dim3((k+255)/256,k),256>>>(k,tmp,eigen,false);
      multiply(k,k,k,tmp,matrix,result,false,true);
      ref.resize(count); actual.resize(count);
      check(cudaMemcpy(ref.data(),original,count*sizeof(double),cudaMemcpyDeviceToHost));
      check(cudaMemcpy(actual.data(),result,count*sizeof(double),cudaMemcpyDeviceToHost));
      double rr=0., aa=0., dd=0.;
      for (int j=0;j<k;++j)
        for (int i=0;i<k;++i) {
          const double x=ref[std::max(i,j)+k*std::min(i,j)], y=actual[i+k*j];
          rr+=x*x; aa+=y*y; dd+=(x-y)*(x-y);
        }
      const double err=std::sqrt(dd), rel=1.e-12*std::sqrt(std::max(aa,rr));
      ++checked;
      error=std::max(err,error);
      if (!std::isfinite(rr+aa+dd) || err>std::max(1.e-12,rel)) throw runtime_error("verification");
      if (err>rel) ++absolute;
    }
  }

  Info solve(const double* overlap,const double* work,double threshold,double* values,double* shalf) {
    const size_t bytes_nn=size_t(n)*n*sizeof(double);
    check(cudaMemcpy(s,overlap,bytes_nn,cudaMemcpyHostToDevice));
    diagonalize(n,s,wx,m);
    const int skip=std::upper_bound(vals.begin(),vals.end(),threshold)-vals.begin();
    // Compare the gap with the scale of the whole overlap. Only the
    // ambiguous job goes back to the CPU, with its inputs intact.
    double norm2=0.;
    for (double v:vals) norm2+=v*v;
    const double margin=64.*std::numeric_limits<double>::epsilon()*std::max(1.,std::sqrt(norm2));
    if (skip==n || std::abs(vals[skip]-threshold)<=margin ||
        (skip && std::abs(vals[skip-1]-threshold)<=margin)) return {0,0,0.,0.};
    const int r=n-skip;
    Info info{r,0,vals[skip],vals.back()};
    double* x=s+n*skip;
    scale_columns<<<dim3((n+255)/256,r),256>>>(n,x,eigen+skip,true);
    check(cudaMemcpy(w,work,bytes_nn,cudaMemcpyHostToDevice));
    multiply(n,r,n,w,x,wx);
    multiply(r,r,n,x,wx,m,true);
    symmetrize<<<dim3((r+255)/256,r),256>>>(r,m);
    diagonalize(r,m,w,wx);
    info.negative=std::lower_bound(vals.begin(),vals.begin()+r,0.)-vals.begin();
    multiply(n,r,r,x,m,wx);
    if (skip) check(cudaMemsetAsync(w,0,bytes_nn));
    place<<<dim3((n+31)/32,(r+31)/32),dim3(32,8)>>>(n,r,info.negative,wx,w,status.p);
    check(cudaGetLastError());
    int bad;
    status.download(&bad,1);
    if (bad) throw runtime_error("nonfinite");
    check(cudaMemcpy(shalf,w,bytes_nn,cudaMemcpyDeviceToHost));
    std::copy_n(vals.data(),info.negative,values);
    std::fill_n(values+info.negative,skip,0.);
    std::copy(vals.begin()+info.negative,vals.begin()+r,values+skip+info.negative);
    return info;
  }
#else
  Storage(int,size_t,bool) { throw runtime_error("no_cusolver"); }
  Info solve(const double*,const double*,double,double*,double*) { throw runtime_error("no_cusolver"); }
#endif
};

Caspt2Denom::Caspt2Denom(int n,size_t limit,bool verify):data_(new Storage(n,limit,verify)) {}
Caspt2Denom::~Caspt2Denom() = default;
size_t Caspt2Denom::bytes() const { return data_->bytes; }
int Caspt2Denom::checked() const { return data_->checked; }
int Caspt2Denom::absolute() const { return data_->absolute; }
double Caspt2Denom::error() const { return data_->error; }
Caspt2Denom::Info Caspt2Denom::solve(const double* s,const double* w,double t,double* e,double* y) {
  return data_->solve(s,w,t,e,y);
}
} }

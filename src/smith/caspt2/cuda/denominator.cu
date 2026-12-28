// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/denominator.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <cmath>
#include <climits>
#include <cfloat>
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
__global__ void inverse_quarter(int n, double* a, const double* eig) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
  if (i<n) a[i+j*n]*=1./sqrt(sqrt(eig[j]));
}
__global__ void eigen_residual(int n,int count,const double* u,const double* d,double* su) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count) su[i]=fma(-u[i],d[i/n],su[i]);
}
__global__ void shifted_overlap(int n,const double* s,double cut,double* shifted) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
  if (i>=j && i<n) shifted[i+n*j]=s[i+n*j]-(i==j ? cut : 0.);
}
// Sylvester's law of inertia. Read only the diagonal blocks of the
// pivoted lower Bunch-Kaufman factorization. A single pass avoids copying
// the matrix or the pivot array to the host. -1 means inconclusive.
__global__ void positive_inertia(int n,const double* a,const int* pivot,double floor,int* info) {
  const int bad=*info;
  *info=-1;
  if (bad) return;
  int positives=0;
  for (int i=0;i<n;) {
    const int p=pivot[i];
    const double d=a[i+n*i];
    if (!isfinite(d) || p==0 || p>n || p< -n) return;
    if (p>0) {
      if (!(fabs(d)>floor)) return;
      positives+=d>0.;
      ++i;
    } else {
      if (i+1==n || pivot[i+1]!=p) return;
      const double e=a[i+1+n*(i+1)], f=a[i+1+n*i];
      if (!isfinite(e) || !isfinite(f)) return;
      const double scale=fmax(fabs(d),fmax(fabs(e),fabs(f)));
      if (!(scale>floor)) return;
      // For a scaled 2x2 pivot the larger absolute eigenvalue is <=2.
      // Reject cancellation or a small eigenvalue before taking signs.
      const double det=fma(d/scale,e/scale,-(f/scale)*(f/scale));
      if (!(fabs(det)>64.*DBL_EPSILON+2.*floor/scale)) return;
      positives+=det<0. ? 1 : (d>0. ? 2 : 0);
      i+=2;
    }
  }
  *info=positives;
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
  int boundary_checks=0, boundary_accepted=0;
  Boundary boundary;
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

  // w holds the original overlap. wx, m and the eigensolver scratch
  // are available until whitening. Leave the eigenpairs in s,eigen intact.
  int retained_at(double cut,double floor) {
    int required;
    require_solver(cusolverDnDsytrf_bufferSize(solver.h,n,wx,n,&required));
    if (required<0 || required>lwork) return -1;
    shifted_overlap<<<dim3((n+255)/256,n),256,0,cudaStreamPerThread>>>(n,w,cut,wx);
    check(cudaGetLastError());
    int* pivot=reinterpret_cast<int*>(m);
    require_solver(cusolverDnDsytrf(solver.h,CUBLAS_FILL_MODE_LOWER,n,wx,n,pivot,
                                   scratch,lwork,status.p));
    positive_inertia<<<1,1,0,cudaStreamPerThread>>>(n,wx,pivot,floor,status.p);
    check(cudaGetLastError());
    int positive;
    status.download(&positive,1);
    return positive;
  }

  // For a coupled metric, the norm of the whole matrix can give a very
  // pessimistic roundoff estimate for the few roots at the rank cutoff.
  // Check the entire ambiguous interval against the original lower
  // triangle. Do not change the cutoff or accept a numerically tied root.
  // w and wx are dead until the second diagonalization.
  bool resolved_boundary(const double* overlap,double cut,double margin,int expected) {
    const int lo=std::lower_bound(vals.begin(),vals.end(),cut-margin)-vals.begin();
    const int hi=std::upper_bound(vals.begin(),vals.end(),cut+margin)-vals.begin();
    if (hi==lo) return false;
    ++boundary_checks;
    double distance=margin;
    for (int i=lo;i<hi;++i) distance=std::min(distance,std::abs(vals[i]-cut));
    boundary.candidates=hi-lo;
    boundary.expected=expected;
    boundary.distance=distance;
    const double floor=64.*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(cut));
    if (!(distance>floor)) return false;
    const double one=1.,zero=0.;
    const int cols=hi-lo, count=cols*n;
    const double* u=s+n*lo;
    check(cudaMemcpy(w,overlap,size_t(n)*n*sizeof(double),cudaMemcpyHostToDevice));
    check(cublasDsymm(blas.h,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,n,cols,&one,
                      w,n,u,n,&zero,wx,n));
    eigen_residual<<<(count-1)/256+1,256,0,cudaStreamPerThread>>>(n,count,u,eigen+lo,wx);
    check(cudaGetLastError());
    double norm=0.;
    check(cublasDnrm2(blas.h,count,wx,1,&norm));
    boundary.residual=norm;
    if (!std::isfinite(norm)) return false;
    // A combined residual can be pessimistic for a cluster of roots.
    // Check both sides of the cutoff independently of the eigensolver.
    // In verification mode also cross-check successful residual decisions.
    if (verify || !(distance>floor+8.*norm)) {
      const double delta=.5*distance;
      boundary.radius=delta;
      if (!(delta>floor && cut-delta<cut && cut<cut+delta)) return false;
      boundary.below=retained_at(cut-delta,floor);
      boundary.above=retained_at(cut+delta,floor);
      if (boundary.below!=expected || boundary.above!=expected) return false;
    }
    ++boundary_accepted;
    return true;
  }

  Info solve(const double* overlap,const double* work,double threshold,double* values,double* shalf,
             Form form,double* projected) {
    boundary=Boundary{};
    if (projected && form!=Form::Coupled) throw runtime_error("denominator_form");
    const size_t bytes_nn=size_t(n)*n*sizeof(double);
    check(cudaMemcpy(s,overlap,bytes_nn,cudaMemcpyHostToDevice));
    diagonalize(n,s,wx,m);
    const int skip=std::upper_bound(vals.begin(),vals.end(),threshold)-vals.begin();
    // Compare the gap with the scale of the whole overlap. Only the
    // ambiguous job goes back to the CPU, with its inputs intact.
    double norm2=0.;
    for (double v:vals) norm2+=v*v;
    const double margin=64.*std::numeric_limits<double>::epsilon()*std::max(1.,std::sqrt(norm2));
    if (skip==n) return {0,0,0.,0.};
    const bool close=std::abs(vals[skip]-threshold)<=margin ||
                     (skip && std::abs(vals[skip-1]-threshold)<=margin);
    if (close && (form!=Form::Coupled || !resolved_boundary(overlap,threshold,margin,n-skip)))
      return {0,0,0.,0.};
    const int r=n-skip;
    Info info{r,0,vals[skip],vals.back()};
    double* x=s+n*skip;
    check(cudaMemcpy(w,work,bytes_nn,cudaMemcpyHostToDevice));
    const int rows=form==Form::Coupled ? n : r;
    if (form==Form::Coupled) {
      // MS-MR uses the lower triangle of (H^T W) H in the full basis,
      // H = S^(-1/2). Averaging the triangles or projecting away the
      // null space here would change the operator used by the host.
      inverse_quarter<<<dim3((n+255)/256,r),256>>>(n,x,eigen+skip);
      multiply(n,n,r,x,x,wx,false,true);  // H
      multiply(n,n,n,wx,w,m,true);
      multiply(n,n,n,m,wx,s);
      diagonalize(n,s,m,w);
      multiply(n,n,n,wx,s,m,true);       // transpose of Q^T H
    } else {
      scale_columns<<<dim3((n+255)/256,r),256>>>(n,x,eigen+skip,true);
      multiply(n,r,n,w,x,wx);
      multiply(r,r,n,x,wx,m,true);
      symmetrize<<<dim3((r+255)/256,r),256>>>(r,m);
      diagonalize(r,m,w,wx);
      multiply(n,r,r,x,m,wx);
      if (skip) check(cudaMemsetAsync(w,0,bytes_nn));
    }
    info.negative=std::lower_bound(vals.begin(),vals.begin()+rows,0.)-vals.begin();
    place<<<dim3((n+31)/32,(rows+31)/32),dim3(32,8)>>>(
        n,rows,info.negative,form==Form::Coupled ? m : wx,w,status.p);
    check(cudaGetLastError());
    int bad;
    status.download(&bad,1);
    if (bad) throw runtime_error("nonfinite");
    check(cudaMemcpy(shalf,w,bytes_nn,cudaMemcpyDeviceToHost));
    if (projected) {
      // With Q and both eigensolver workspaces dead, form (Y S)^T =
      // S^T Y^T in the same allocation. No extra device square is needed.
      check(cudaMemcpy(s,overlap,bytes_nn,cudaMemcpyHostToDevice));
      multiply(n,n,n,s,m,wx,true);
      place<<<dim3((n+31)/32,(n+31)/32),dim3(32,8)>>>(n,n,0,wx,w,status.p);
      check(cudaGetLastError());
      status.download(&bad,1);
      if (bad) throw runtime_error("nonfinite");
      check(cudaMemcpy(projected,w,bytes_nn,cudaMemcpyDeviceToHost));
    }
    std::copy_n(vals.data(),info.negative,values);
    std::fill_n(values+info.negative,n-rows,0.);
    std::copy(vals.begin()+info.negative,vals.begin()+rows,values+n-rows+info.negative);
    return info;
  }
#else
  Storage(int,size_t,bool) { throw runtime_error("no_cusolver"); }
  Info solve(const double*,const double*,double,double*,double*,Form,double*) { throw runtime_error("no_cusolver"); }
#endif
};

Caspt2Denom::Caspt2Denom(int n,size_t limit,bool verify):data_(new Storage(n,limit,verify)) {}
Caspt2Denom::~Caspt2Denom() = default;
size_t Caspt2Denom::bytes() const { return data_->bytes; }
int Caspt2Denom::checked() const { return data_->checked; }
int Caspt2Denom::boundary_checks() const { return data_->boundary_checks; }
int Caspt2Denom::boundary_accepted() const { return data_->boundary_accepted; }
Caspt2Denom::Boundary Caspt2Denom::boundary() const { return data_->boundary; }
int Caspt2Denom::absolute() const { return data_->absolute; }
double Caspt2Denom::error() const { return data_->error; }
Caspt2Denom::Info Caspt2Denom::solve(const double* s,const double* w,double t,double* e,double* y,
                                    Form form,double* projected) {
  return data_->solve(s,w,t,e,y,form,projected);
}
} }

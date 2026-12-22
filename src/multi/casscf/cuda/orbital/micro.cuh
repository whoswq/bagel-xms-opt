// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu. Native AugHess for the uncoupled orbital solve.
// All vectors, the projected Hessian and the eigensolve stay on the GPU.
#ifdef BAGEL_CAS_SOLVER
namespace micro {
__global__ void precondition(double* out,const double* r,const double* denom,int n,double shift,double scale,bool fast) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const double x=denom[i]*scale+shift;
  if (fast && fabs(x)>1.e-12 && fabs(x)<=1./FLT_MIN && fabs(r[i])<=DBL_MAX*1.e-13)
    out[i]=r[i]*double(__frcp_rn(float(x)));
  else
    out[i]=fabs(x)>1.e-12 ? r[i]/x : r[i];
}

__global__ void assemble(double* projected,int ld,const double* dots,double* matrix,int m,double lambda) {
  const int i=threadIdx.x;
  if (i<m) {
    // The new row is 1/2 (C^T sigma_m + Sigma^T c_m).
    projected[(m-1)*ld+i]=projected[i*ld+m-1]=.5*(dots[i]+dots[m+i]);
    if (!i) projected[(m-1)*ld+ld-1]=dots[2*m];
  }
  __syncthreads();
  for (int pos=i;pos<(m+1)*(m+1);pos+=blockDim.x) {
    const int row=pos%(m+1),col=pos/(m+1);
    matrix[pos]=row<m && col<m ? projected[row+col*ld]/lambda :
                row==col ? 0. : projected[min(row,col)*ld+ld-1];
  }
}

struct Root { double energy; int index,info; };
__global__ void select(const double* vectors,const double* values,int m,double lambda,double* weights,Root* root) {
  int j=0;
  for (;j<=m;++j) {
    const double last=fabs(vectors[m+j*(m+1)]);
    if (last>.1 && last<=1.1) break;
  }
  const int i=threadIdx.x;
  if (!i) {
    root->index=j;
    root->energy=j<=m ? values[j] : 0.;
  }
  if (i<m && j<=m) weights[i]=vectors[i+j*(m+1)]/(lambda*vectors[m+j*(m+1)]);
}

__global__ void residual(double* out,const double* grad,const double* basis,const double* sigma,
                         const double* weights,double scale,int n,int m) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  double v=grad[i];
  for (int j=0;j<m;++j) {
    v+=weights[j]*sigma[size_t(j)*n+i];
    v+=weights[j]*scale*basis[size_t(j)*n+i];
  }
  out[i]=v;
}

__global__ void subtract(double* x,const double* y,const double* dot,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<n) x[i]-=*dot*y[i];
}

struct State {
  cusolverDnHandle_t handle{};
  Blas device_blas;
  Buffer<unsigned char> pool;
  int size=0,capacity=0,n=0,lwork=0;
  double *basis,*sigma,*grad,*denom,*r,*step,*projected,*matrix,*dots,*eig,*weights,*work;
  Root* root;
  ~State() { if (handle) cusolverDnDestroy(handle); }
  static void require(cusolverStatus_t s) {
    if (s!=CUSOLVER_STATUS_SUCCESS) throw runtime_error("CUDA CASSCF AugHess solver error "+std::to_string(int(s)));
  }

  bool prepare(int length,int count,size_t available,const double* g,const double* d) {
    if (count<2 || count>256 || length<1) return false;
    size=0;
    if (!pool.p) {
      const int ld=count+1;
      size_t vectors=size_t(2*count+4)*length;
      size_t arrays=vectors+2*ld*ld+4*ld;
      if (arrays*sizeof(double)>available) return false;
      if (!handle) require(cusolverDnCreate(&handle));
      require(cusolverDnDsyevd_bufferSize(handle,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                         ld,nullptr,ld,nullptr,&lwork));
      const size_t bytes=(arrays+lwork)*sizeof(double)+sizeof(Root);
      if (bytes>available) return false;
      auto status=cudaMalloc(&pool.p,bytes);
      if (status==cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
      check(status);
      pool.count=bytes;
      traffic.live+=bytes;
      traffic.peak=std::max(traffic.peak,traffic.live);
      check(cublasCreate(&device_blas.h));
      check(cublasSetPointerMode(device_blas.h,CUBLAS_POINTER_MODE_DEVICE));
      n=length;
      capacity=count;
      basis=reinterpret_cast<double*>(pool.p);
      sigma=basis+size_t(count)*n;
      grad=sigma+size_t(count)*n;
      denom=grad+n;
      r=denom+n;
      step=r+n;
      projected=step+n;
      matrix=projected+ld*ld;
      dots=matrix+ld*ld;
      eig=dots+2*ld;
      weights=eig+ld;
      work=weights+ld;
      root=reinterpret_cast<Root*>(work+lwork);
    }
    if (n!=length || count>capacity) return false;
    check(cudaMemcpy(grad,g,n*sizeof(double),cudaMemcpyHostToDevice));
    check(cudaMemcpy(denom,d,n*sizeof(double),cudaMemcpyHostToDevice));
    traffic.h2d+=2*n*sizeof(double);
    return true;
  }

  double norm(cublasHandle_t h,const double* x) const {
    double val;
    check(cublasDdot(h,n,x,1,x,1,&val));
    return std::sqrt(val);
  }

  bool next(cublasHandle_t h,double shift,double scale,bool fast) {
    if (size>=capacity) return false;
    double* x=basis+size_t(size)*n;
    precondition<<<(n+255)/256,256>>>(x,size ? r : grad,denom,n,shift,scale,fast);
    check(cudaGetLastError());
    double length=0.;
    for (int pass=0;pass<10;++pass) {
      for (int j=0;j<size;++j) {
        auto y=basis+size_t(j)*n;
        check(cublasDdot(device_blas.h,n,x,1,y,1,dots));
        subtract<<<(n+255)/256,256>>>(x,y,dots,n);
      }
      length=norm(h,x);
      if (!std::isfinite(length)) throw runtime_error("Nonfinite CUDA CASSCF trial");
      if (!length) return false;
      const double scale=1./length;
      check(cublasDscal(h,n,&scale,x,1));
      if (!size || length>.25) break;
    }
    return length>=1.e-12 || !size;
  }

  double solve(cublasHandle_t h,double& lambda,double& epsilon,double& stepsize) {
    if (size+1>=capacity) throw runtime_error("max size reached in AugHess");
    const int m=++size,ld=capacity+1;
    const double one=1.,zero=0.;
    auto x=basis+size_t(m-1)*n,y=sigma+size_t(m-1)*n;
    check(cublasDgemv(h,CUBLAS_OP_T,n,m,&one,basis,n,y,1,&zero,dots,1));
    check(cublasDgemv(h,CUBLAS_OP_T,n,m,&one,sigma,n,x,1,&zero,dots+m,1));
    check(cublasDdot(device_blas.h,n,grad,1,x,1,dots+2*m));
    auto diagonalize=[&]() {
      assemble<<<1,256>>>(projected,ld,dots,matrix,m,lambda);
      require(cusolverDnDsyevd(handle,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                               m+1,matrix,m+1,eig,work,lwork,&root->info));
      select<<<1,256>>>(matrix,eig,m,lambda,weights,root);
      check(cudaGetLastError());
      Root result;
      check(cudaMemcpy(&result,root,sizeof(result),cudaMemcpyDeviceToHost));
      traffic.d2h+=sizeof(result);
      if (result.info || result.index>m || !std::isfinite(result.energy))
        throw runtime_error("CUDA CASSCF AugHess eigenpair selection failed");
      epsilon=result.energy;
      check(cublasDgemv(h,CUBLAS_OP_N,n,m,&one,basis,n,weights,1,&zero,step,1));
    };
    // Same unit trust bound and ten lambda adjustments as AugHess.
    lambda=1.;
    double last=0.,previous=0.;
    int below=0;
    for (int it=0;it<10;++it) {
      diagonalize();
      stepsize=norm(h,step);
      if (it==0 ? stepsize<=1. : std::abs(stepsize-1.)<.01) break;
      if (stepsize>1.) {
        last=lambda;
        lambda*=stepsize;
      } else {
        if (below++>2) break;
        const double d1=1.-stepsize,d2=previous-1.;
        if (d1==0. || d1==-d2) break;
        const double next=(d1/(d1+d2))*last+(d2/(d1+d2))*lambda;
        last=lambda;
        lambda=next;
      }
      lambda=std::max(1.,lambda);
      previous=stepsize;
      if (it==9) diagonalize();
    }
    residual<<<(n+255)/256,256>>>(r,grad,basis,sigma,weights,-lambda*epsilon,n,m);
    check(cudaGetLastError());
    return norm(h,r)/lambda;
  }
};
} // namespace micro
#endif

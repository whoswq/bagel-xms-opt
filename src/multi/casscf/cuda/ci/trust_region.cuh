// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu. Trust-region augmented Hessian for the coupled
// orbital/CI solve. The caller handles trial acceptance and Schur fallback.
#ifdef BAGEL_CAS_SOLVER
namespace ci_tr {
struct Result {
  double lambda,epsilon,step,mu_min,model,norm;
  int info;
};

__device__ inline double sum(double x) {
  __shared__ double data[256];
  const int t=threadIdx.x;
  data[t]=x;
  __syncthreads();
  for (int k=128;k;k/=2) {
    if (t<k) data[t]+=data[t+k];
    __syncthreads();
  }
  const double result=data[0];
  __syncthreads();
  return result;
}

// One block keeps the ordered Gram-Schmidt recurrence entirely on device.
__global__ void orthogonalize(int n,int m,double* basis,const double* r,const double* d,
                              double shift,double scale,Result* out,bool fast) {
  const int t=threadIdx.x;
  double* x=basis+size_t(m)*n;
  for (int i=t;i<n;i+=blockDim.x) {
    const double den=d[i]*scale+shift;
    if (fast && fabs(den)>1.e-12 && fabs(den)<=1./FLT_MIN && fabs(r[i])<=DBL_MAX*1.e-13) {
      const double inv=__frcp_rn(float(den));
      x[i]=r[i]*fma(inv,fma(-den,inv,1.),inv);
    } else x[i]=fabs(den)>1.e-12 ? r[i]/den : r[i];
  }
  double norm=0.;
  for (int pass=0;pass<10;++pass) {
    for (int j=0;j<m;++j) {
      const double* c=basis+size_t(j)*n;
      double dot=0.;
      for (int i=t;i<n;i+=blockDim.x) dot+=x[i]*c[i];
      const double p=sum(dot);
      for (int i=t;i<n;i+=blockDim.x) x[i]-=p*c[i];
    }
    double sq=0.;
    for (int i=t;i<n;i+=blockDim.x) sq+=x[i]*x[i];
    norm=sqrt(sum(sq));
    if (norm>1.e-15) {
      const double factor=1./norm;
      for (int i=t;i<n;i+=blockDim.x) x[i]*=factor;
    }
    if (!m || norm>.25) break;
  }
  if (!t) out->norm=norm;
}

// Append the symmetric part of B^T H B and the new element of B^T g.
__global__ void project(int n,int m,int ld,const double* basis,const double* images,
                        const double* gradient,double* projected,double* product,double* column) {
  const int j=blockIdx.x;
  const double* x=basis+size_t(m-1)*n;
  const double* y=images+size_t(m-1)*n;
  double a=0.,b=0.;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) {
    a+=basis[size_t(j)*n+i]*y[i];
    b+=images[size_t(j)*n+i]*x[i];
  }
  const double ax=sum(a);
  const double bx=sum(b);
  if (!threadIdx.x) column[j]=projected[(m-1)*ld+j]=projected[j*ld+m-1]=.5*(ax+bx);
  if (!j) {
    double p=0.;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) p+=x[i]*gradient[i];
    const double gx=sum(p);
    if (!threadIdx.x) column[m]=product[m-1]=gx;
  }
}

__global__ void pack(int m,int ld,const double* projected,double* matrix) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<m*m) matrix[i]=projected[(i/m)*ld+i%m];
}

// Same scalar trust-region problem and hard-case handling as the CPU.
__global__ void rfo(int m,int ld,double radius,const double* projected,const double* prod,
                    const double* u,const double* mu,double* vec,Result* out) {
  __shared__ double eig[256],gt[256],xeig[256];
  if (out->info) return;
  for (int k=0;k<m;++k) eig[k]=mu[k];
  out->mu_min=eig[0];
  casopt::solve_projected_rfo(m,u,eig,prod,radius,gt,xeig,vec,out->lambda,out->epsilon,out->step);
  double gx=0.,xhx=0.;
  for (int i=0;i<m;++i) {
    gx+=vec[i]*prod[i];
    for (int j=0;j<m;++j) xhx+=vec[i]*projected[i+ld*j]*vec[j];
  }
  out->model=gx+.5*xhx;
}

__global__ void reconstruct(int n,int m,const double* basis,const double* images,
                            const double* gradient,const double* vec,double* x,double* r,Result* out) {
  if (out->info) return;
  const double alpha=-out->lambda*out->epsilon;
  double sq=0.;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) {
    double v=gradient[i],s=0.;
    for (int j=0;j<m;++j) {
      const size_t at=size_t(j)*n+i;
      v+=vec[j]*images[at];
      v+=(vec[j]*alpha)*basis[at];
      s+=vec[j]*basis[at];
    }
    x[i]=s;
    r[i]=v;
    sq+=v*v;
  }
  const double norm=sqrt(sum(sq));
  if (!threadIdx.x) out->norm=norm;
}

struct Solver final : CasCITrust {
  Diagonalize diagonalize=nullptr;
  // Only the new column and scalar product cross the bus, once per
  // direction. Preserve the full device projection for any fallback.
  double projected_host[small_order*small_order],product_host[small_order];
  int n,cap,m=0;
  double radius;
  cusolverDnHandle_t handle{};
  Buffer<> pool;
  Buffer<Result> result;
  Result last{};
  double *basis,*images,*r,*x,*gradient,*denominator,*projected,*matrix,*prod,*mu,*vec,*work;
  int lwork=0;
  ~Solver() override { if (handle) cusolverDnDestroy(handle); }
  static void require(cusolverStatus_t err) {
    if (err!=CUSOLVER_STATUS_SUCCESS)
      throw runtime_error("CUDA trust-region eigensolve error "+std::to_string(int(err)));
  }
  bool init(int length,int capacity,double delta,const double* g,const double* d) {
    n=length;
    cap=capacity;
    radius=std::max(1.e-4,delta);
    if (n<1 || cap<1 || cap>256) return false;
    require(cusolverDnCreate(&handle));
    require(cusolverDnDsyevd_bufferSize(handle,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                       cap,nullptr,cap,nullptr,&lwork));
    // The eigensolver matrix doubles as the newest column plus g^T x.
    const int staging=std::max(cap*cap,cap+1);
    const size_t elements=size_t(2*cap+4)*n+cap*cap+staging+3*cap+lwork;
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    if (elements*sizeof(double)+sizeof(Result)>avail/2) return false;
    pool.resize(elements);
    result.resize(1);
    check(cudaMemset(result.p,0,sizeof(Result)));
    basis=pool.p;
    images=basis+size_t(cap)*n;
    r=images+size_t(cap)*n;
    x=r+n;
    gradient=x+n;
    denominator=gradient+n;
    projected=denominator+n;
    matrix=projected+cap*cap;
    prod=matrix+staging;
    mu=prod+cap;
    vec=mu+cap;
    work=vec+cap;
    check(cudaMemcpy(gradient,g,n*sizeof(double),cudaMemcpyHostToDevice));
    check(cudaMemcpy(denominator,d,n*sizeof(double),cudaMemcpyHostToDevice));
    device_traffic().h2d+=2*size_t(n)*sizeof(double);
    return true;
  }
  bool next(double shift,double scale,double* trial) override {
    if (m>=cap) return false;
    orthogonalize<<<1,256>>>(n,m,basis,m?r:gradient,denominator,shift,scale,result.p,fast_preconditioner);
    check(cudaGetLastError());
    result.download(&last,1);
    if (!std::isfinite(last.norm)) throw runtime_error("Invalid CUDA trust-region trial norm");
    if (last.norm<1.e-12 && m) return false;
    if (last.norm<=1.e-15) throw runtime_error("Zero CUDA trust-region initial trial");
    if (trial) {
      check(cudaMemcpy(trial,trial_device(),n*sizeof(double),cudaMemcpyDeviceToHost));
      device_traffic().d2h+=n*sizeof(double);
    }
    return true;
  }
  bool small_projection() {
    if (!diagonalize || m>small_order) return false;
    double column[small_order+1],vectors[small_order*small_order],values[small_order];
    double gt[small_order],xeig[small_order],weights[small_order];
    check(cudaMemcpy(column,matrix,(m+1)*sizeof(double),cudaMemcpyDeviceToHost));
    device_traffic().d2h+=(m+1)*sizeof(double);
    product_host[m-1]=column[m];
    for (int i=0;i<m;++i)
      projected_host[i*small_order+m-1]=projected_host[(m-1)*small_order+i]=column[i];
    for (int i=0;i<m;++i)
      std::copy_n(projected_host+i*small_order,m,vectors+i*m);
    if (!diagonalize(m,vectors,values)) return false;
    Result r{};
    r.mu_min=values[0];
    casopt::solve_projected_rfo(m,vectors,values,product_host,radius,gt,xeig,weights,r.lambda,r.epsilon,r.step);
    double gx=0.,xhx=0.;
    for (int i=0;i<m;++i) {
      gx+=weights[i]*product_host[i];
      for (int j=0;j<m;++j) xhx+=weights[i]*projected_host[i+small_order*j]*weights[j];
    }
    r.model=gx+.5*xhx;
    if (!std::isfinite(r.mu_min+r.model+r.lambda+r.epsilon+r.step)) return false;
    check(cudaMemcpy(vec,weights,m*sizeof(double),cudaMemcpyHostToDevice));
    device_traffic().h2d+=m*sizeof(double);
    result.upload(&r,1);
    ++host_projections;
    return true;
  }
  double residual(const double* s,double& lambda,double& epsilon,double& stepsize) override {
    if (m>=cap) throw runtime_error("CUDA trust-region subspace exhausted");
    if (s) {
      check(cudaMemcpy(image_device(),s,n*sizeof(double),cudaMemcpyHostToDevice));
      device_traffic().h2d+=n*sizeof(double);
    }
    ++m;
    project<<<m,256>>>(n,m,cap,basis,images,gradient,projected,prod,matrix);
    if (!small_projection()) {
      pack<<<(m*m+255)/256,256>>>(m,cap,projected,matrix);
      require(cusolverDnDsyevd(handle,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                               m,matrix,m,mu,work,lwork,&result.p->info));
      rfo<<<1,1>>>(m,cap,radius,projected,prod,matrix,mu,vec,result.p);
    }
    reconstruct<<<1,256>>>(n,m,basis,images,gradient,vec,x,r,result.p);
    check(cudaGetLastError());
    result.download(&last,1);
    if (last.info || !std::isfinite(last.norm+last.model+last.lambda+last.epsilon+last.step+last.mu_min))
      throw runtime_error("Invalid CUDA trust-region subspace solution");
    lambda=last.lambda;
    epsilon=last.epsilon;
    stepsize=last.step;
    return last.norm/lambda;
  }
  double last_min_eig() const override { return last.mu_min; }
  double finish(double* step) override {
    check(cudaMemcpy(step,x,n*sizeof(double),cudaMemcpyDeviceToHost));
    device_traffic().d2h+=n*sizeof(double);
    return last.model;
  }
  const double* trial_device() const override { return basis+size_t(m)*n; }
  double* image_device() override { return images+size_t(m)*n; }
};
} // namespace ci_tr
#endif

std::unique_ptr<CasCITrust> make_ci_tr(int n,int capacity,double radius,
                                      const double* gradient,const double* denominator,
                                      CasCITrust::Diagonalize diagonalize) {
#ifdef BAGEL_CAS_SOLVER
  std::unique_ptr<ci_tr::Solver> solver(new ci_tr::Solver);
  solver->diagonalize=diagonalize;
  if (solver->init(n,capacity,radius,gradient,denominator)) return solver;
#endif
  return nullptr;
}

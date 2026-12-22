// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside ResidentCasDF.
Buffer<unsigned char> trial_cache;
bool try_trial=false, new_pairs=true, with_trial_diagonal=true;
size_t trial_count=0;
bool adaptive=false, mixed_preconditioner=false, guarded=false;
size_t single_vc=0, single_va=0, protected_steps=0;
double fp32_rate=-1.;

// The occupied halves are in lo. Sample SGEMM in the empty trial slab
// before writing a denominator, without extra storage or host data.
void measure_single() {
  if (fp32_rate>=0.) return;
  fp32_rate=0.;
  const int r=std::min(1024,int(std::sqrt(double(lx.count))));
  if (r<32) return;
  auto x=reinterpret_cast<float*>(lx.p);
  const size_t len=size_t(r)*r;
  check(cudaMemsetAsync(x,0,len*sizeof(float)));
  auto run=[&] { single_gemm(r,r,r,x,x,x+len); };
  Timer start,end;
  run();
  start.record();
  run();
  end.record();
  check(cudaEventSynchronize(end.t));
  const double ms=end.since(start);
  if (ms>0.) fp32_rate=2.*r*r*r/(ms*1.e6);
}

void single_gemm(int rows,int cols,int depth,const float* x,const float* y,float* out) {
  const float one=1.f,zero=0.f;
  check(cublasGemmEx(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,depth,
                     &one,x,CUDA_R_32F,rows,y,CUDA_R_32F,depth,
                     &zero,out,CUDA_R_32F,rows,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
}

void trial_precision(int macro,plan::TrialGuard guard) override {
  adaptive=true;
  guarded=guard!=plan::TrialGuard::none && guard!=plan::TrialGuard::predicted;
  mixed_preconditioner=false;
  if (!guarded) measure_single();
  try_trial=!guarded && plan::prefer_single(hw,fp32_rate,n,q*o,n);
  planning_log << "  CUDA_CAS_PRECISION macro=" << macro << " reason=" << plan::guard_name(guard)
               << " allow_fp32=" << try_trial << " fp32_GFLOPs=" << fp32_rate << '\n';
}
bool mixed_diagonal() const override { return mixed_preconditioner; }

// Reuse the trial slab only after CC/CA or AC is safely copied out.
// The full-precision lo and the MO coefficients remain read-only.
bool single_virtual(int rows,int nv) const {
  const size_t left=size_t(rows)*n,right=size_t(n)*nv,out=size_t(rows)*nv;
  return adaptive && try_trial && left<=INT_MAX && right<=INT_MAX && out<=INT_MAX &&
         left+right+out<=2*lx.count && plan::prefer_single(hw,fp32_rate,rows,nv,n);
}
float* virtual_projection(int rows,int nv,const double* left,const double* virt) {
  auto x=reinterpret_cast<float*>(lx.p);
  auto y=x+size_t(rows)*n, z=y+size_t(n)*nv;
  trial32::cast(left,x,rows*n);
  trial32::cast(virt,y,n*nv);
  single_gemm(rows,nv,n,x,y,z);
  mixed_preconditioner=true;
  return z;
}

bool trial_product() {
  if (!try_trial || streamed()) return false;
  const size_t nq=size_t(n)*q, qo=size_t(q)*o, no=size_t(n)*o;
  const size_t lsize=nq*n, hsize=nq*o, psize=qo*o;
  if (!trial_cache.p) {
    try_trial=false;
    if (nq>INT_MAX || hsize>INT_MAX || psize>INT_MAX || q>65535*32 || o>65535) return false;
    const size_t bytes=(lsize+3*hsize+2*psize+2*no)*sizeof(float);
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    if (traffic.live>=allocation_limit || bytes>std::min(free,allocation_limit-traffic.live)/2 ||
        !try_cache(trial_cache,bytes)) return false;
    try_trial=true;
    trial32::expand<<<dim3((q+31)/32,(n+31)/32,n),dim3(32,8)>>>(
        tri.p,reinterpret_cast<float*>(trial_cache.p),n,q,m,width!=0);
    check(cudaGetLastError());
  }
  auto full=reinterpret_cast<float*>(trial_cache.p), base=full+lsize;
  auto tmp1=base+hsize, tmp2=tmp1+hsize, weights=tmp2+hsize, pair=weights+psize;
  auto t=pair+psize, z=t+no;
  if (new_pairs) {
    trial32::cast(lo.p,base,hsize);
    trial32::cast(rhs.p,weights,psize);
    new_pairs=false;
  }
  trial32::cast(trial.p,t,no);
  auto product=[&](bool trans,int rows,int depth,float scale,const float* x,const float* y,float beta,float* out) {
    check(cublasGemmEx(blas.h,trans ? CUBLAS_OP_T : CUBLAS_OP_N,CUBLAS_OP_N,rows,o,depth,
                       &scale,x,CUDA_R_32F,trans ? depth : rows,y,CUDA_R_32F,depth,
                       &beta,out,CUDA_R_32F,rows,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
  };
  product(false,nq,n,1.f,full,t,0.f,tmp1);
  trial32::permute<<<dim3(n,o),256>>>(tmp1,tmp2,n,q);
  check(cudaGetLastError());
  product(true,n,qo,-.25f,tmp2,weights,0.f,z);
  product(false,qo,n,1.f,base,t,0.f,pair);
  trial32::cast(pair,projection(),psize);
  direct_cc=false;
  swap_trial();
  trial32::cast(permutation(),pair,psize);
  product(true,n,qo,-.25f,base,pair,1.f,z);
  trial32::cast(z,result.p,no);
  ++trial_count;
  ++halves;
  return true;
}

// Approximate diagonal preconditioner for the opt-in trial solve. The
// CC/CA blocks reused by the Hessian are still constructed in FP64.
Buffer<unsigned char> trial_sources;
size_t trial_diagonals=0;
bool trial_diagonal(const double* w,const double* virt,int nv,const double* closed,double* vd,double* cd) {
  if (!try_trial || !width || !with_trial_diagonal) return false;
  const int count=c+2*a, len=std::max(c,nv);
  const size_t size=m*q, projected=m*count, weights=size_t(q)*count;
  const size_t needed=projected+weights+size_t(2*a)*c+size_t(o)*nv;
  // panel and lx are dead between the virtual diagonal and pairs().
  if (size>INT_MAX || weights>INT_MAX || size_t(2*a)*c+size_t(o)*nv>INT_MAX || needed>2*panel.count || size_t(n)*len>swapped.count ||
      size_t(2*a)*c+size_t(o)*nv>swapped.count || weights>tmp.count) return false;
  const int chunk=int(std::min(size_t(len),2*lx.count/m));
  if (!chunk) return false;
  if (!trial_sources.p) {
    with_trial_diagonal=false;
    size_t free,total;
    check(cudaMemGetInfo(&free,&total));
    const size_t bytes=size*sizeof(float);
    if (traffic.live>=allocation_limit || bytes>std::min(free,allocation_limit-traffic.live)/4 ||
        !try_cache(trial_sources,bytes)) return false;
    trial32::cast(tri.p,reinterpret_cast<float*>(trial_sources.p),size);
    with_trial_diagonal=true;
  }
  auto sources=reinterpret_cast<float*>(panel.p), ws=sources+projected;
  auto out=ws+weights, density=reinterpret_cast<float*>(lx.p);
  tmp.upload(w,weights);
  trial32::cast(tmp.p,ws,weights);
  const float unit=1.f,nil=0.f;
  check(cublasGemmEx(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,int(m),count,q,
                     &unit,trial_sources.p,CUDA_R_32F,int(m),ws,CUDA_R_32F,q,
                     &nil,sources,CUDA_R_32F,int(m),CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
  auto project=[&](const double* coeff,int cols,int first,int last,float* dst) {
    swapped.upload(coeff,size_t(n)*cols);
    for (int start=0;start<cols;start+=chunk) {
      int b=std::min(chunk,cols-start);
      cas_trial_density<<<dim3(n,b),128>>>(swapped.p+size_t(n)*start,n,m,density);
      check(cudaGetLastError());
      check(cublasGemmEx(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,b,last-first,int(m),
                         &unit,density,CUDA_R_32F,int(m),sources+first*m,CUDA_R_32F,int(m),
                         &nil,dst+start,CUDA_R_32F,cols,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT));
    }
  };
  project(virt,nv,0,o,out);
  project(closed,c,c,count,out+size_t(nv)*o);
  trial32::cast(out,swapped.p,size_t(nv)*o+size_t(c)*2*a);
  swapped.download(vd,size_t(nv)*o);
  check(cudaMemcpy(cd,swapped.p+size_t(nv)*o,size_t(c)*2*a*sizeof(double),cudaMemcpyDeviceToHost));
  traffic.d2h+=size_t(c)*2*a*sizeof(double);
  ++trial_diagonals;
  mixed_preconditioner=true;
  return true;
}

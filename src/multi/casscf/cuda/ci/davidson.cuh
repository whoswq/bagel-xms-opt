// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu.  Block Davidson in real, spin-adapted CI space.
// The basis and its Hamiltonian images are column-major (ncsf, subspace).
namespace ci_dav {

struct Status {
  int info, rank, active;
  double max_rms;
};

// Matrix::tildex discards overlap eigenvalues <= 1e-8. Scale the surviving
// columns to obtain the canonical orthogonalizer X (S eigenvalues ascend).
__global__ void orthogonalize(double* u,const double* lambda,int m,Status* status) {
  const int at=blockIdx.x*blockDim.x+threadIdx.x;
  if (!at) {
    int rank=0;
    for (int i=0;i<m;++i) {
      if (!isfinite(lambda[i])) { rank=-1; break; }
      if (lambda[i]>1.e-8) ++rank;
    }
    status->rank=rank;
  }
  if (at<m*m && lambda[at/m]>1.e-8) u[at]/=sqrt(lambda[at/m]);
}

// The CPU Davidson matrix uses c_i^T sigma_j for i <= j, then reflects.
__global__ void reflect(double* h,int m) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<m*m && i%m>i/m) h[i]=h[(i%m)*m+i/m];
}

// Compress the subspace using DavidsonDiag's per-active-root replacement
// rule. Only an occasional collapse needs this small ordered index scan.
__global__ void replace_indices(int* dest,const int* active,const double* t,int m,int roots,int old,int count) {
  for (int b=0;b<count;++b) {
    int best=-1;
    double smallest=0.;
    for (int j=roots;j<old;++j) {
      const double a=fabs(t[active[b]*m+j]);
      if (best>=0 && a>=smallest) continue;
      bool used=false;
      for (int k=0;k<b;++k) if (dest[k]==j) used=true;
      if (!used) { best=j; smallest=a; }
    }
    dest[b]=best;
  }
}

__global__ void replace_columns(double* c,double* hc,const int* dest,int n,int offset) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const size_t dst=size_t(dest[blockIdx.y])*n+i,src=size_t(offset+blockIdx.y)*n+i;
  c[dst]=c[src];
  hc[dst]=hc[src];
}

// Compute the determinant-metric norm and diagonal Davidson correction.
// The independent audit reuses just the residual calculation after a fresh Hc.
template<bool trial=false,bool audit=false,bool strict_fp64=false>
__global__ void residuals(const double* c,const double* hc,const double* energies,
                          const double* diagonal,int n,double ndet,double* rms,
                          double* correction,double* inv_norm,double* partial=nullptr) {
  __shared__ double rr[256],dd[256];
  const int s=blockIdx.x,t=threadIdx.x;
  const double energy=energies[s];
  double rsq=0.,dsq=0.;
  for (int i=t+blockIdx.y*blockDim.x;i<n;i+=blockDim.x*gridDim.y) {
    const size_t at=size_t(s)*n+i;
    const double r=hc[at]-energy*c[at];
    rsq+=r*r;
    if (audit) dsq+=r*c[at];
    if (correction) {
      const double den=fmin(energy-diagonal[i],-.1);
      constexpr double min_den=-1./FLT_MIN;
      const double d=strict_fp64 ? r/den :
          (trial && den>=min_den ? r*double(__frcp_rn(float(den))) : corrected_step(r,den));
      correction[at]=d;
      dsq+=d*d;
    }
  }
  rr[t]=rsq;
  dd[t]=dsq;
  __syncthreads();
  for (int jump=128;jump;jump>>=1) {
    if (t<jump) { rr[t]+=rr[t+jump]; dd[t]+=dd[t+jump]; }
    __syncthreads();
  }
  if (!t && partial) {
    const int i=2*(s*gridDim.y+blockIdx.y);
    partial[i]=rr[0];
    partial[i+1]=dd[0];
  } else if (!t) {
    rms[s]=sqrt(rr[0]/ndet);
    // For a normalized root, c^T(Hc-Ec) is the Rayleigh energy defect.
    if (audit && !(fabs(dd[0])<=1.e-12)) rms[s]=INFINITY;
    if (correction) inv_norm[s]=dd[0]>0. ? 1./sqrt(dd[0]) : 0.;
  }
}

// Fold the per-block sums into the existing selection launch. Each warp
// handles one state and the small list of selected roots stays ordered.
__global__ void select_trials(int roots,double tol,double* rms,double* inv_norm,
                              int* active,Status* status,const double* partial=nullptr,
                              int splits=1,double ndet=1.) {
  if (partial) {
    const int s=threadIdx.x/32,lane=threadIdx.x%32;
    double rr=0.,dd=0.;
    for (int j=lane;j<splits;j+=32) {
      rr+=partial[2*(s*splits+j)];
      dd+=partial[2*(s*splits+j)+1];
    }
    for (int d=16;d;d/=2) {
      rr+=__shfl_down_sync(0xffffffffu,rr,d);
      dd+=__shfl_down_sync(0xffffffffu,dd,d);
    }
    if (!lane) {
      rms[s]=sqrt(rr/ndet);
      inv_norm[s]=dd>0. ? 1./sqrt(dd) : 0.;
    }
    __syncthreads();
    if (threadIdx.x) return;
  }
  int count=0;
  double worst=0.;
  for (int s=0;s<roots;++s) {
    if (!isfinite(rms[s])) { count=-1; break; }
    worst=fmax(worst,rms[s]);
    if (rms[s]<tol) continue;
    if (inv_norm && (!(inv_norm[s]>0.) || !isfinite(inv_norm[s]))) { count=-1; break; }
    active[count++]=s;
  }
  status->active=count;
  status->max_rms=worst;
}

__global__ void append(double* trials,const double* corrections,const double* inv_norm,
                       const int* active,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  const int s=active[blockIdx.y];
  trials[size_t(blockIdx.y)*n+i]=inv_norm[s]*corrections[size_t(s)*n+i];
}

// Block CGS2 with Cholesky QR at each pass. The incoming columns have
// already been normalized. Tiny pivots are handled by the original
// rank-revealing generalized solver, never by regularizing the directions.
constexpr int qr_limit=plan::davidson_qr_limit;
__global__ void factor_block(double* gram,int b,Status* status,bool first) {
  __shared__ double g[qr_limit][qr_limit+1];
  const int j=threadIdx.x;
  if (first && !j) status->rank=1;
  if (j<b)
    for (int k=0;k<=j;++k) g[k][j]=gram[k+b*j];
  __syncwarp();
  for (int k=0;k<b;++k) {
    const double pivot=g[k][k];
    if (!(pivot>1.e-8) || !isfinite(pivot)) {
      if (!j) status->rank=0;
      if (j<b)
        for (int i=0;i<=j;++i) gram[i+b*j]=double(i==j);
      return;
    }
    const double inv=1./sqrt(pivot);
    __syncwarp();
    if (j>=k && j<b) {
      g[k][j]=(j==k ? inv : g[k][j]*inv);
      gram[k+b*j]=g[k][j];
    }
    __syncwarp();
    if (j>k && j<b)
      for (int i=k+1;i<=j;++i) g[i][j]-=g[k][i]*g[k][j];
    __syncwarp();
  }
}

// Solve Q R = trials in place, with the inverse diagonal of R stored
// above. Each thread owns a row, so no intermediate ncsf-sized copy.
__global__ void solve_block(double* trials,const double* r,int n,int b) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row>=n) return;
  for (int j=0;j<b;++j) {
    double v=trials[row+size_t(j)*n];
    for (int k=0;k<j;++k) v-=trials[row+size_t(k)*n]*r[k+b*j];
    trials[row+size_t(j)*n]=v*r[j+b*j];
  }
}

// Old basis columns and their images are immutable. Cache just the upper
// triangle of Q^T H Q and pack a working copy for the Ritz diagonalization.
__global__ void extend_projection(const double* block,double* cache,double* h,
                                  int ld,int m,int old) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x>=m*m) return;
  const int i=x%m,j=x/m;
  if (i>j) return;
  double v;
  if (j>=old) {
    v=block[x-old*m];
    cache[i+j*ld]=v;
  } else v=cache[i+j*ld];
  h[x]=v;
  if (i!=j) h[j+i*m]=v;
}

constexpr int ritz_limit=128;
constexpr int ritz_bytes(int m) { return int(sizeof(double))*(m*(m+1)/2+2*m); }
__device__ inline int lower(int i,int j) { return i*(i+1)/2+j; }
__device__ inline double sum32(double x) {
  for (int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffffu,x,d);
  return x;
}

// Narrow panels can waste most of a conventional GEMM's output tile.
// One warp accumulates a 4 x 2 Gram tile over a contiguous split of the
// CSF dimension. A second, deterministic reduction merges those splits.
__global__ void panel_partial(const double* left,const double* right,double* part,
                              int n,int rows,int cols,int splits) {
  const int lane=threadIdx.x%32;
  const int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  const int split=warp%splits,tile=warp/splits,nr=(rows+3)/4;
  const int i0=4*(tile%nr),j0=2*(tile/nr);
  if (j0>=cols) return;
  const int chunk=((n+32*splits-1)/(32*splits))*32;
  const int end=min(n,(split+1)*chunk);
  double dots[2][4]={};
  for (int r=split*chunk+lane;r<end;r+=32) {
    const double u=right[r+j0*n],v=j0+1<cols ? right[r+(j0+1)*n] : 0.;
    #pragma unroll
    for (int i=0;i<4;++i) {
      const double a=i0+i<rows ? left[r+(i0+i)*n] : 0.;
      dots[0][i]+=a*u;
      dots[1][i]+=a*v;
    }
  }
  #pragma unroll
  for (int j=0;j<2;++j) {
    double result=0.;
    #pragma unroll
    for (int i=0;i<4;++i) {
      const double val=sum32(dots[j][i]);
      if (lane==i) result=val;
    }
    if (lane<4 && i0+lane<rows && j0+j<cols)
      part[split*rows*cols+i0+lane+(j0+j)*rows]=result;
  }
}

__global__ void panel_finish(const double* part,double* out,int n,int splits) {
  const int t=blockIdx.x*blockDim.x+threadIdx.x;
  if (t>=n) return;
  double x=0.,y=0.;
  for (int i=0;i<splits;i+=2) {
    x+=part[t+i*n];
    y+=part[t+(i+1)*n];
  }
  out[t]=x+y;
}

// All rows reuse the same short coefficient panel. In the Ritz case
// rotate both Q and HQ in the same launch. The CGS case subtracts QW.
template<bool subtract>
__global__ void panel_rotate(const double* q,const double* hq,const double* weights,
                             double* dest,double* hdest,int n,int k,int cols) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,j0=4*blockIdx.y;
  if (row>=n) return;
  const double* a=blockIdx.z ? hq : q;
  double* c=blockIdx.z ? hdest : dest;
  double sum[4]={};
  #pragma unroll 4
  for (int p=0;p<k;++p) {
    const double x=a[row+p*n];
    #pragma unroll
    for (int j=0;j<4;++j)
      if (j0+j<cols) sum[j]+=x*weights[p+(j0+j)*k];
  }
  #pragma unroll
  for (int j=0;j<4;++j) {
    const int at=row+(j0+j)*n;
    if (j0+j<cols) c[at]=subtract ? c[at]-sum[j] : sum[j];
  }
}

// Inertia of T-xI, evaluated by one lane for each candidate subdivision.
// Clamp exact zeros to a tiny negative pivot so the count includes x.
__device__ inline double safe_pivot(double v) {
  return fabs(v)>1.e-128 ? v : -1.e-128;
}
__device__ inline double sturm_root(const double* d,const double* e,const double* sq,
                                    int m,int root,int lane) {
  double lo=d[0],hi=d[0];
  for (int i=lane;i<m;i+=32) {
    const double radius=(i ? fabs(e[i-1]) : 0.)+(i+1<m ? fabs(e[i]) : 0.);
    lo=fmin(lo,d[i]-radius);
    hi=fmax(hi,d[i]+radius);
  }
  for (int step=16;step;step>>=1) {
    lo=fmin(lo,__shfl_xor_sync(0xffffffffu,lo,step));
    hi=fmax(hi,__shfl_xor_sync(0xffffffffu,hi,step));
  }
  // 33-way subdivision gains five bits per sweep. Twelve rounds cover
  // all 53 mantissa bits, including a margin for an interval spanning zero.
  for (int sweep=0;sweep<12 && hi>lo;++sweep) {
    const double x=lo+(hi-lo)*((lane+1)*(1./33.));
    double p=d[0]-x;
    int count=p<=0.;
    for (int i=1;i<m;++i) {
      p=(d[i]-x)-sq[i-1]/safe_pivot(p);
      count+=p<=0.;
    }
    const unsigned mask=__ballot_sync(0xffffffffu,count<=root);
    const int cut=__popc(mask);
    const double a=__shfl_sync(0xffffffffu,x,(cut+31)&31);
    const double b=__shfl_sync(0xffffffffu,x,cut&31);
    if (cut) lo=a;
    if (cut<32) hi=b;
  }
  return .5*(lo+hi);
}

// Twisted LDL^T eigenvector recovery. The two independent factorizations
// start at opposite ends. Join them at the row with smallest local residual.
__device__ inline bool twisted(const double* d,const double* e,const double* sq,int m,
                               double lambda,int lane,double* col) {
  double* rev=col+m;
  if (lane<2) {
    const int dir=lane ? -1 : 1;
    const int start=lane ? m-1 : 0;
    double* dst=lane ? rev : col;
    double p=safe_pivot(d[start]-lambda);
    dst[start]=p;
    for (int i=start+dir;i>=0 && i<m;i+=dir) {
      p=safe_pivot((d[i]-lambda)-sq[i-(1-lane)]/p);
      dst[i]=p;
    }
  }
  __syncwarp();
  double best=1.e300;
  int row=0;
  for (int i=lane;i<m;i+=32) {
    const double residual=fabs(col[i]+rev[i]-(d[i]-lambda));
    if (residual<best) { best=residual; row=i; }
  }
  for (int step=16;step;step>>=1) {
    const double x=__shfl_xor_sync(0xffffffffu,best,step);
    const int i=__shfl_xor_sync(0xffffffffu,row,step);
    if (x<best || (x==best && i<row)) { best=x; row=i; }
  }
  __syncwarp();
  if (!lane) col[row]=1.;
  if (lane<2) {
    const int dir=lane ? 1 : -1;
    double val=1.;
    for (int i=row+dir;i>=0 && i<m;i+=dir) {
      val*=-e[i-lane]/(lane ? rev[i] : col[i]);
      col[i]=val;
    }
  }
  __syncwarp();
  double norm=0.;
  for (int i=lane;i<m;i+=32) norm+=col[i]*col[i];
  norm=sum32(norm);
  if (!isfinite(norm) || !(norm>0.)) return false;
  const double inv=1./sqrt(norm);
  for (int i=lane;i<m;i+=32) col[i]*=inv;
  return true;
}

// One CTA handles all Householder columns. tri holds the diagonal,
// off-diagonal (with a trailing zero) and the subtracted energy shift.
__global__ void reduce_ritz(double* h,double* tri,int m) {
  extern __shared__ double a[];
  const int t=threadIdx.x,lane=t%32,warp=t/32;
  const double shift=h[0];
  double* v=a+m*(m+1)/2;
  double* w=v+m;
  // Store the evolving symmetric matrix in a packed triangle. Columns
  // below the diagonal hold reflectors once their updates have finished.
  for (int x=t;x<m*m;x+=blockDim.x) {
    const int i=x%m,j=x/m;
    if (i>=j) a[lower(i,j)]=h[x]-(i==j ? shift : 0.);
  }
  if (!t) { tri[2*m-1]=0.; tri[2*m]=shift; }
  __syncthreads();
  for (int k=0;k<m-1;++k) {
    if (!warp) {
      double norm=0.;
      for (int i=k+1+lane;i<m;i+=32) {
        const double x=a[lower(i,k)];
        norm+=x*x;
      }
      norm=sqrt(sum32(norm));
      const double x0=a[lower(k+1,k)],beta=-copysign(norm,x0);
      const double inv=norm>0. ? 1./sqrt(norm*(norm+fabs(x0))) : 0.;
      if (!lane) { tri[k]=a[lower(k,k)]; tri[m+k]=beta; }
      __syncwarp();
      for (int i=k+1+lane;i<m;i+=32)
        v[i]=h[i+k*m]=(a[lower(i,k)]-(i==k+1 ? beta : 0.))*inv;
    }
    __syncthreads();
    // For P=I-vv^T form P A P = A-vw^T-wv^T, w=Av-(v^T Av/2)v.
    for (int i=k+1+warp;i<m;i+=blockDim.x/32) {
      double sum=0.;
      for (int j=k+1+lane;j<m;j+=32)
        sum+=a[i>=j ? lower(i,j) : lower(j,i)]*v[j];
      sum=sum32(sum);
      if (!lane) w[i]=sum;
    }
    __syncthreads();
    if (!warp) {
      double sum=0.;
      for (int i=k+1+lane;i<m;i+=32) sum+=v[i]*w[i];
      sum=.5*sum32(sum);
      for (int i=k+1+lane;i<m;i+=32) w[i]-=sum*v[i];
    }
    __syncthreads();
    for (int i=m-1-warp;i>k;i-=blockDim.x/32)
      for (int j=k+1+lane;j<=i;j+=32)
        a[lower(i,j)]-=v[i]*w[j]+v[j]*w[i];
    __syncthreads();
  }
  if (!t) tri[m-1]=a[lower(m-1,m-1)];
}

// Each block is one warp. All 32 lanes jointly refine one low eigenvalue.
__global__ void low_ritz(const double* tri,double* z,double* values,int m) {
  extern __shared__ double d[];
  const int lane=threadIdx.x,root=blockIdx.x;
  double* e=d+m;
  double* sq=e+m;
  double* col=sq+m;
  for (int i=lane;i<m;i+=32) {
    d[i]=tri[i];
    e[i]=tri[m+i];
    sq[i]=e[i]*e[i];
  }
  __syncwarp();
  const double lambda=sturm_root(d,e,sq,m,root,lane);
  const bool ok=twisted(d,e,sq,m,lambda,lane,col);
  if (!lane) values[root]=ok ? lambda : nan("");
  for (int i=lane;i<m;i+=32) z[i+root*m]=ok ? col[i] : 0.;
}

__global__ void transform_ritz(const double* tri,const double* h,double* z,double* values,
                               int m,int roots,Status* status) {
  extern __shared__ double d[];
  const int t=threadIdx.x,lane=t%32,warp=t/32;
  double* e=d+m;
  double* columns=e+m;
  double* trivec=columns+m*warp;
  for (int i=t;i<2*m;i+=blockDim.x) d[i]=tri[i];
  for (int i=lane;i<m;i+=32) trivec[i]=z[i+warp*m];
  const double lambda=values[warp];
  const double scale=fmax(1.,fmax(fabs(tri[2*m]),fabs(lambda)));
  // Resolve a clustered eigenspace as a whole with the dense solver.
  const bool clustered=warp && lambda-values[warp-1]<=64.*2.2204460492503131e-16*scale;
  bool bad=!isfinite(lambda) || clustered;
  __syncthreads();
  if (!lane) values[warp]=tri[2*m]+lambda;
  // Reorthogonalize low roots to guard against close eigenvalues. A
  // numerically repeated vector goes to the dense symmetric eigensolver.
  for (int k=0;k<roots-1;++k) {
    if (warp>k) {
      const double* ref=columns+m*k;
      double dot=0.;
      for (int i=lane;i<m;i+=32) dot+=ref[i]*trivec[i];
      dot=sum32(dot);
      double norm=0.;
      for (int i=lane;i<m;i+=32) {
        trivec[i]-=dot*ref[i];
        norm+=trivec[i]*trivec[i];
      }
      norm=sum32(norm);
      if (!(norm>.5) || !isfinite(norm)) bad=true;
      const double inv=norm>.5 ? 1./sqrt(norm) : 0.;
      for (int i=lane;i<m;i+=32) trivec[i]*=inv;
    }
    __syncthreads();
  }
  {
    double err=0.;
    for (int i=lane;i<m;i+=32) {
      double r=(d[i]-lambda)*trivec[i];
      if (i) r+=e[i-1]*trivec[i-1];
      if (i+1<m) r+=e[i]*trivec[i+1];
      err+=r*r;
    }
    err=sum32(err);
    if (!(err<1.e-26*fmax(1.,lambda*lambda))) bad=true;
  }
  bad=__syncthreads_or(bad);
  if (!t) status->info=bad;
  if (bad) return;
  // Backtransform only the requested low roots, one warp per vector.
  {
    double col[ritz_limit/32];
    #pragma unroll
    for (int i=0;i<ritz_limit/32;++i) {
      const int row=lane+i*32;
      col[i]=row<m ? trivec[row] : 0.;
    }
    for (int k=m-2;k>=0;--k) {
      double dot=0.,r[ritz_limit/32];
      #pragma unroll
      for (int i=0;i<ritz_limit/32;++i) {
        const int row=lane+i*32;
        r[i]=row>k && row<m ? h[row+k*m] : 0.;
        dot+=r[i]*col[i];
      }
      dot=sum32(dot);
      #pragma unroll
      for (int i=0;i<ritz_limit/32;++i) col[i]-=dot*r[i];
    }
    #pragma unroll
    for (int i=0;i<ritz_limit/32;++i)
      if (lane+i*32<m) z[lane+i*32+warp*m]=col[i];
  }
}

struct State {
  cusolverDnHandle_t solver{};
  Buffer<double> basis,images,vectors,products,diagonal;
  Buffer<double> projected,metric,temp,rotation,values,work,rms,inv_norm;
  Buffer<int> active,dest;
  Buffer<Status> status;
  Buffer<double> panel;
  int ritz_size=-1;
  bool recycle=false;
  #include "history.cuh"

  // Optional ablation levels. 0: generalized, 1: incremental with cuSOLVER,
  // 2: add small Ritz kernels, 3: force narrow panels, default: auto.
  static int mode() {
#if defined(BAGEL_CI_DAVIDSON_LEGACY)
    return 0;
#elif defined(BAGEL_CI_DAVIDSON_CUSOLVER)
    return 1;
#else
    return ci_tuning().davidson;
#endif
  }

  int fast_limit() {
    if (ritz_size<0) {
      int device=0,shared=0,optin=0;
      check(cudaGetDevice(&device));
      check(cudaDeviceGetAttribute(&shared,cudaDevAttrMaxSharedMemoryPerBlock,device));
      check(cudaDeviceGetAttribute(&optin,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
      ritz_size=ritz_limit;
      while (ritz_size && ritz_bytes(ritz_size)+256>std::max(shared,optin)) --ritz_size;
      if (ritz_bytes(ritz_size)+256>shared)
        check(cudaFuncSetAttribute(reduce_ritz,cudaFuncAttributeMaxDynamicSharedMemorySize,ritz_bytes(ritz_size)));
    }
    return ritz_size;
  }

  ~State() { if (solver) cusolverDnDestroy(solver); }
  static void require(cusolverStatus_t result) {
    if (result!=CUSOLVER_STATUS_SUCCESS)
      throw runtime_error("CUDA CI Davidson eigensolver error "+std::to_string(int(result)));
  }
  void diagonalize(double* a,int m) {
    int required=0;
    require(cusolverDnDsyevd_bufferSize(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                       m,a,m,values.p,&required));
    work.resize(required);
    require(cusolverDnDsyevd(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                            m,a,m,values.p,work.p,required,&status.p->info));
  }
  Status read_status() const {
    check(cudaGetLastError());
    Status result;
    status.download(&result,1);
    if (result.info) throw runtime_error("CUDA CI Davidson subspace eigensolve did not converge");
    return result;
  }

  static bool incremental_available(int n,int states,int cap) {
    if (states>qr_limit || cap>=n) return false;
    int device=0,warp=0,threads=0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device));
    check(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerBlock,device));
    return warp==32 && threads>=std::max(256,32*states);
  }

  // Bound split-K by the CSF rows, scratch capacity and actual resident
  // warps. The final reduction consumes pairs of partial sums.
  static constexpr int max_splits=64;
  int resident_warps=0;
  int cached_n=0,cached_roots=0,cached_cap=0;
  plan::Hardware hardware;
  plan::DavidsonPlan schedule;
  size_t trials=0,restarts=0;
  ci_matrix::Matrix* trial_op=nullptr;
  bool strict_fp64=false;
  size_t trial_images=0,checks=0;

  void split_gram(int n,int rows,int count,const double* left,const double* right,double* output) {
    const int tiles=((rows+3)/4)*((count+1)/2);
    const int target=(resident_warps+tiles-1)/tiles;
    const int chunks=std::min((n+31)/32,target);
    const int splits=std::min(max_splits,2*((chunks+1)/2));
    panel_partial<<<(tiles*splits+3)/4,128>>>(left,right,panel.p,n,rows,count,splits);
    panel_finish<<<(rows*count+127)/128,128>>>(panel.p,output,rows*count,splits);
  }

  template<class Gemm>
  plan::DavidsonPlan select_plan(Gemm gemm,int level,int n,int states,int cap) {
    if (!level || !incremental_available(n,states,cap)) return {};
    if (level==1 || level==2 || n>INT_MAX/cap) return {true,false,false};
    if (level<0 && cached_n==n && cached_roots==states && cached_cap==cap) return schedule;

    int blocks=0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,panel_partial,128,0));
    resident_warps=blocks*(128/32)*hardware.sm;
    if (resident_warps<=0) return {true,false,false};
    panel.resize(size_t(cap)*states*max_splits);
    if (level==3) return {true,true,true};

    const int block=n*states;
    const auto library_gram=[&] { gemm(true,states,states,n,basis.p,basis.p,metric.p); };
    const auto narrow_gram=[&] { split_gram(n,states,states,basis.p,basis.p,rotation.p); };
    const auto library_rotate=[&] {
      gemm(false,n,states,states,basis.p,metric.p,images.p);
      gemm(false,n,states,states,basis.p,metric.p,images.p+block);
    };
    const auto narrow_rotate=[&] {
      panel_rotate<false><<<dim3((n+63)/64,(states+3)/4,2),64>>>(
          basis.p,basis.p,metric.p,vectors.p,products.p,n,states,states);
    };

    // Discard lazy CUDA module initialization. Time both orders on the
    // same stream, once per solve shape, never once per macro iteration.
    library_gram(); narrow_gram(); library_rotate(); narrow_rotate();
    ci_probe::SampleEvent t[9];
    t[0].record(); library_gram(); t[1].record(); narrow_gram(); t[2].record();
    library_rotate(); t[3].record(); narrow_rotate(); t[4].record();
    narrow_rotate(); t[5].record(); library_rotate(); t[6].record();
    narrow_gram(); t[7].record(); library_gram(); t[8].record();
    ci_probe::errors<<<1,256>>>(states*states,metric.p,rotation.p,temp.p);
    ci_probe::errors<<<1,256>>>(block,images.p,vectors.p,temp.p+1);
    ci_probe::errors<<<1,256>>>(block,images.p+block,products.p,temp.p+2);
    check(cudaGetLastError());
    double error[3];
    temp.download(error,3);
    const auto sample=[&](int i) { return std::min(t[i+1].us(t[i]),t[8-i].us(t[7-i])); };
    const plan::DavidsonTrial trial{sample(0),sample(1),sample(2),sample(3),
        error[0]<=1.e-12,error[1]<=1.e-12 && error[2]<=1.e-12};
    schedule=plan::choose_davidson(hardware,n,states,cap,trial);
    cached_n=n; cached_roots=states; cached_cap=cap;
    std::printf("  CUDA_CI_PLAN rows=%d roots=%d capacity=%d solver=%s gram=%s rotation=%s "
                "gram_us=%.3f split_us=%.3f rotate_us=%.3f fused_us=%.3f gram_error=%.3g "
                "rotation_error=%.3g\n",n,states,cap,schedule.incremental?"incremental":"generalized",
                schedule.split?"split":"cublas",schedule.fused?"fused":"cublas",
                trial.blas_gram,trial.split_gram,trial.blas_rotate,trial.fused_rotate,
                error[0],std::max(error[1],error[2]));
    return schedule;
  }

  // The projected eigensolve has finished with temp. Use that same space
  // to distribute long correction vectors across the SMs. Independent
  // residual audits retain their original single-block reduction order.
  template<bool trial=false>
  void correct(const double* c,const double* hc,double* dst,int n,int states,size_t ndet,double tol) {
    const int blocks=std::max(1,hardware.sm);
    const int splits=std::min({(n+255)/256,(blocks+states-1)/states,
                               int(temp.count/(2*states)),65535});
    double* partial=splits>1 && states<=32 ? temp.p : nullptr;
    const dim3 grid(states,partial ? splits : 1);
    if (strict_fp64)
      residuals<false,false,true><<<grid,256>>>(c,hc,values.p,diagonal.p,n,double(ndet),rms.p,dst,inv_norm.p,partial);
    else
      residuals<trial><<<grid,256>>>(c,hc,values.p,diagonal.p,n,double(ndet),rms.p,dst,inv_norm.p,partial);
    select_trials<<<1,partial ? 32*states : 1>>>(states,tol,rms.p,inv_norm.p,active.p,status.p,
                                                partial,splits,double(ndet));
  }

  template<class Apply,class Gemm>
  bool incremental(cublasHandle_t blas,int n,Apply apply,Gemm gemm,plan::DavidsonPlan route,int level,int states,int maxiter,
                   int cap,size_t ndet,double tolerance,double* host_roots,double* host_energies,
                   double& max_rms,double& audit_sec,int& iterations,size_t& sigma_calls) {
    const double minus=-1.,one=1.;
    int offset=0,count=states+restore(blas,n,states,cap,route.split);
    const size_t prior_restarts=restarts;
    const int limit=level!=1 ? fast_limit() : 0;
    double previous=0.,current=0.;
    bool mixed=false;
    const auto gram=[&](int rows,const double* left,const double* right) {
      if (route.split) split_gram(n,rows,count,left,right,temp.p);
      else gemm(true,rows,count,n,left,right,temp.p);
    };
    for (int iter=0;iter<maxiter;++iter) {
      const int m=offset+count;
      double* q=basis.p+size_t(offset)*n;
      double* hq=images.p+size_t(offset)*n;
      for (int pass=0;pass<2;++pass) {
        if (offset) {
          gram(offset,basis.p,q);
          if (route.fused)
            panel_rotate<true><<<dim3((n+63)/64,(count+3)/4),64>>>(
                basis.p,nullptr,temp.p,q,nullptr,n,offset,count);
          else
            check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,n,count,offset,
                              &minus,basis.p,n,temp.p,offset,&one,q,n));
        }
        gram(count,q,q);
        factor_block<<<1,32>>>(temp.p,count,status.p,!offset && !pass);
        solve_block<<<(n+255)/256,256>>>(q,temp.p,n,count);
      }
      if (trial_op && plan::CiPlan::dav_image(n,trial_op->nnz,ndet,current,tolerance)
                   && trial_op->prepare_trial()) {
        trial_op->trial_apply(count,q,hq);
        mixed=true;
        trial_images+=count;
        // Form old/new cross terms from the resident old images. This
        // keeps every coupling to the exact prefix in double precision.
        gram(m,images.p,q);
      } else {
        apply(q,hq,count,true);
        gram(m,basis.p,hq);
      }
      sigma_calls+=count;
      extend_projection<<<(m*m+255)/256,256>>>(temp.p,projected.p,rotation.p,cap,m,offset);
      double* coeff=rotation.p;
      if (m<=limit) {
        coeff=metric.p;
        reduce_ritz<<<1,256,ritz_bytes(m)>>>(rotation.p,temp.p,m);
        low_ritz<<<states,32,5*m*sizeof(double)>>>(temp.p,coeff,values.p,m);
        transform_ritz<<<1,32*states,(2+states)*m*sizeof(double)>>>(
            temp.p,rotation.p,coeff,values.p,m,states,status.p);
      } else {
        diagonalize(rotation.p,m);
      }
      const auto evaluate=[&](const double* weights) {
        if (route.fused)
          panel_rotate<false><<<dim3((n+63)/64,(states+3)/4,2),64>>>(
              basis.p,images.p,weights,vectors.p,products.p,n,m,states);
        else {
          gemm(false,n,states,m,basis.p,weights,vectors.p);
          gemm(false,n,states,m,images.p,weights,products.p);
        }
        // products is dead after the residual is formed. Each thread can
        // immediately overwrite its own entries with correction components.
        if (trial_op && trial_op->allow_trial && plan::dav_trial(previous,current,tolerance)) {
          correct<true>(vectors.p,products.p,products.p,n,states,ndet,tolerance);
          ++trials;
        } else
          correct(vectors.p,products.p,products.p,n,states,ndet,tolerance);
        Status result;
        check(cudaGetLastError());
        status.download(&result,1);
        return result;
      };
      Status result=evaluate(coeff);
      if (result.info && result.rank && m<=limit) {
        // Reconstruct the same Ritz matrix from its immutable cache. This
        // retains the block basis and Hq, including for strictly degenerate
        // roots. The next microiteration can use the fast path again.
        extend_projection<<<(m*m+255)/256,256>>>(temp.p,projected.p,rotation.p,cap,m,m);
        diagonalize(rotation.p,m);
        result=evaluate(rotation.p);
      }
      ++iterations;
      if (result.info || !result.rank || result.active<0) return false;
      previous=current;
      current=result.max_rms;
      count=result.active;
      if (count) {
        const bool restart=m+count>cap;
        if (restart) {
          if (!plan::restart_davidson(states,count,cap,route.split,mixed || (trial_op && trial_op->allow_trial)))
            return false;
          // Collapse in device memory. Resetting offset makes the next QR
          // rebuild every Hq and the complete projected matrix from scratch.
          check(cudaMemcpyAsync(basis.p,vectors.p,size_t(states)*n*sizeof(double),cudaMemcpyDeviceToDevice));
          ++restarts;
        }
        const int first=restart ? states : m;
        append<<<dim3((n+255)/256,count),256>>>(basis.p+size_t(first)*n,products.p,inv_norm.p,active.p,n);
        offset=restart ? 0 : m;
        if (restart) count+=states;
        continue;
      }
      const auto start=Clock::now();
      apply(vectors.p,products.p,states);
      if (mixed) {
        ++checks;
        residuals<false,true><<<states,256>>>(vectors.p,products.p,values.p,nullptr,n,double(ndet),rms.p,nullptr,nullptr);
      } else
        residuals<<<states,256>>>(vectors.p,products.p,values.p,nullptr,n,double(ndet),rms.p,nullptr,nullptr);
      select_trials<<<1,1>>>(states,tolerance,rms.p,nullptr,active.p,status.p);
      const Status audit=read_status();
      audit_sec=std::chrono::duration<double>(Clock::now()-start).count();
      if (audit.active) {
        sigma_calls+=states;
        if (mixed) trial_op=nullptr; // keep later solves on the original operator
        return false;
      }
      max_rms=audit.max_rms;
      if (recycle && restarts==prior_restarts && !mixed)
        remember(blas,n,states,iterations,ndet,tolerance);
      vectors.download(host_roots,size_t(states)*n);
      values.download(host_energies,states);
      return true;
    }
    return false;
  }

  template<class Apply>
  bool solve(cublasHandle_t blas,int n,Apply apply,int states,int maxiter,int subspace,size_t ndet,
             double tolerance,const double* host_guess,
             double* host_roots,double* host_energies,double& max_rms,double& audit_sec,
             int& iterations,size_t& sigma_calls) {
    if (states<1 || n<states || !ndet || subspace<2 || size_t(states)*(size_t(subspace)+1)>4096)
      return false;
    if (!solver) require(cusolverDnCreate(&solver));
    const int cap=states*(subspace+1);
    const size_t block=size_t(states)*n;
    basis.resize(size_t(cap)*n);
    images.resize(size_t(cap)*n);
    vectors.resize(block);
    products.resize(block);
    projected.resize(cap*cap);
    metric.resize(cap*cap);
    temp.resize(cap*cap);
    rotation.resize(cap*cap);
    values.resize(cap);
    rms.resize(states);
    inv_norm.resize(states);
    active.resize(states);
    dest.resize(states);
    status.resize(1);
    if (diagonal.count<size_t(n)) throw runtime_error("Missing resident CUDA CI diagonal");
    basis.upload(host_guess,block);
    const double one=1.,zero=0.;
    auto gemm=[&](bool transpose,int rows,int cols,int k,const double* a,const double* b,double* out) {
      check(cublasDgemm(blas,transpose ? CUBLAS_OP_T : CUBLAS_OP_N,CUBLAS_OP_N,rows,cols,k,
                       &one,a,transpose ? k : rows,b,k,&zero,out,rows));
    };
    int offset=0,count=states;
    sigma_calls=0;
    iterations=0;
    const int level=mode();
    if (saved && saved<=states && products.count>=size_t(n)*saved && cap>=states+saved)
      check(cudaMemcpyAsync(basis.p+block,products.p,size_t(n)*saved*sizeof(double),cudaMemcpyDeviceToDevice));
    else
      saved=0;
    const auto route=select_plan(gemm,level,n,states,cap);
    if (!route.incremental) { saved=0; gauged=false; }
    if (route.incremental) {
      if (incremental(blas,n,apply,gemm,route,level,states,maxiter,cap,ndet,tolerance,host_roots,host_energies,
                      max_rms,audit_sec,iterations,sigma_calls)) return true;
      std::printf("  CUDA_CI_DAVIDSON_FALLBACK iterations=%d images=%zu\n",iterations,sigma_calls);
      basis.upload(host_guess,block);
    }
    // An incremental attempt and its fallback share the input CI budget.
    for (int iter=iterations;iter<maxiter;++iter) {
      const int m=offset+count;
      apply(basis.p+size_t(offset)*n,images.p+size_t(offset)*n,count);
      sigma_calls+=count;

      // Reproject from the resident vectors. This avoids accumulating the
      // roundoff of repeated similarity transforms of an ill-conditioned S.
      gemm(true,m,m,n,basis.p,basis.p,metric.p);
      gemm(true,m,m,n,basis.p,images.p,projected.p);
      reflect<<<(m*m+255)/256,256>>>(projected.p,m);
      diagonalize(metric.p,m);
      orthogonalize<<<(m*m+255)/256,256>>>(metric.p,values.p,m,status.p);
      const int rank=read_status().rank;
      if (rank<states) throw runtime_error("Too much linear dependency in CUDA CI Davidson basis");
      const double* x=metric.p+(m-rank)*m;
      gemm(true,rank,m,m,x,projected.p,temp.p);
      gemm(false,rank,rank,m,temp.p,x,rotation.p);
      diagonalize(rotation.p,rank);
      gemm(false,m,states,rank,x,rotation.p,temp.p);
      gemm(false,n,states,m,basis.p,temp.p,vectors.p);
      gemm(false,n,states,m,images.p,temp.p,products.p);
      check(cudaMemcpyAsync(basis.p,vectors.p,block*sizeof(double),cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(images.p,products.p,block*sizeof(double),cudaMemcpyDeviceToDevice));
      if (m>cap-states) {
        // For subspace=2 with a partial previous block we may not have
        // count old non-root columns. Retain the prefix of the new block
        // in place and move only the tail into old slots in that case.
        const int moved=std::min(count,offset-states);
        replace_indices<<<1,1>>>(dest.p,active.p+count-moved,temp.p,m,states,offset,moved);
        offset=m-moved;
        replace_columns<<<dim3((n+255)/256,moved),256>>>(basis.p,images.p,dest.p,n,offset);
      } else {
        offset=m;
      }

      correct(basis.p,images.p,vectors.p,n,states,ndet,tolerance);
      count=read_status().active;
      if (count<0) throw runtime_error("Invalid CUDA CI Davidson residual");
      if (count) {
        append<<<dim3((n+255)/256,count),256>>>(basis.p+size_t(offset)*n,vectors.p,inv_norm.p,active.p,n);
        continue;
      }
      const auto start=Clock::now();
      apply(basis.p,products.p,states);
      residuals<<<states,256>>>(basis.p,products.p,values.p,nullptr,n,double(ndet),rms.p,nullptr,nullptr);
      select_trials<<<1,1>>>(states,tolerance,rms.p,nullptr,active.p,status.p);
      const Status audit=read_status();
      audit_sec=std::chrono::duration<double>(Clock::now()-start).count();
      if (audit.active) throw runtime_error("CUDA CI Davidson failed independent residual audit");
      max_rms=audit.max_rms;
      iterations=iter+1;
      basis.download(host_roots,block);
      values.download(host_energies,states);
      return true;
    }
    throw runtime_error("CUDA CI Davidson did not converge within maxiter_fci");
  }
};
} // namespace ci_dav

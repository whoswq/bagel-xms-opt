// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu after sigma.cuh.
namespace ci_schur {

// S_p is symmetric. Each (i,j) in the lower triangle contracts the two
// horizontal excitation lists through their common intermediate CSFs.
// Fixed list order avoids atomics and an identity panel of sigma trials.
__global__ void assemble_dense(int rows,int pairs,ci_sigma::Csr s,const double* h,
                               const double* v,double* matrix) {
  const int j=blockIdx.x;
  for (int i=j+threadIdx.x;i<rows;i+=blockDim.x) {
    double value=0.;
    for (unsigned k=s.off[j];k<s.off[j+1];++k) {
      const unsigned p=s.col[k]/rows,mid=s.col[k]%rows;
      const double left=s.val[k];
      if (mid==i) value+=left*h[p];
      for (unsigned l=s.off[i];l<s.off[i+1];++l)
        if (s.col[l]%rows==mid) value+=.5*left*s.val[l]*v[p*pairs+s.col[l]/rows];
    }
    matrix[i+rows*j]=value;
  }
}

__global__ void divide_gaps(int rank,const double* spectrum,const double* e,double* y) {
  const int col=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<rank) y[i+rank*col]/=spectrum[i]-e[col];
}

// LO is in (q, c+a, n) order immediately after CasDF::pairs(). Fold
// the two exchange terms into B without a trip through the host.
__global__ void coupling(const double* direct,const double* exchange,double* B,double* Q,
                         int c,int a,int n,int exchange_pitch) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, ij=blockIdx.y, o=c+a;
  const int i=ij/a,j=ij%a;
  if (x<c*n) {
    const int k=x%c, mu=x/c;
    B[x+c*n*ij]=4*direct[k+o*(mu+n*ij)]-
        (exchange[i+exchange_pitch*(mu+n*(k+c*j))]+exchange[j+exchange_pitch*(mu+n*(k+c*i))]);
  }
  if (x<a*n) Q[x+a*n*ij]=direct[c+x%a+o*(x/a+n*ij)];
}

// tmp(j,i,l,k) = sum_mu Q(j,mu,l,k)*Ta(mu,i).
__global__ void symmetrize(int a, const double* h,const double* df,const double* tmp,
                           double* dh,double* dg) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, aa=a*a;
  if (x>=aa*aa) return;
  const int i=x%a,j=x/a%a,k=x/aa%a,l=x/aa/a;
  if (x<aa) dh[x]=h[x]+h[j+a*i]+df[j+a*i];
  dg[x]=tmp[j+a*(i+a*(l+a*k))]+tmp[i+a*(j+a*(l+a*k))]
       +tmp[l+a*(k+a*(j+a*i))]+tmp[k+a*(l+a*(j+a*i))];
}

// Independent tensor-mode products U (derivatives) and U^T (adjoint).
__global__ void rotate(int a,int count,int stride,bool transpose,const double* u,
                       const double* in,double* out) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x>=count) return;
  const int i=(x/stride)%a;
  double sum=0.;
  for (int k=0;k<a;++k) sum+=u[transpose ? k+i*a : i+k*a]*in[x+(k-i)*stride];
  out[x]=sum;
}

__device__ inline int pair(int i,int j) {
  return min(i,j)+max(i,j)*(max(i,j)+1)/2;
}

__global__ void pack(int a,int np,const double* h,const double* g,double* hp,double* gp) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, aa=a*a;
  if (x>=aa*aa) return;
  const int i=x%a,j=x/a%a,k=x/aa%a,l=x/aa/a;
  if (i>j || k>l) return;
  gp[pair(i,j)+np*pair(k,l)]=g[x];
  if (x<aa) {
    double t=h[x];
    for (int b=0;b<a;++b) t-=.5*g[i+a*(b+a*(b+a*j))];
    hp[pair(i,j)]=t;
  }
}

__device__ inline double g1(const double* g,int i,int j) {
  return (i==j ? 1. : .5)*g[pair(i,j)];
}

// Transition pair Grams -> full RDMs, including the Knowles-Handy shift.
__global__ void unpack(int a,int np,int states,const double* weights,const double* gp,
                       const double* gpq,double* one,double* two) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, aa=a*a;
  if (x>=aa*aa) return;
  const int i=x%a,j=x/a%a,k=x/aa%a,l=x/aa/a,p=pair(i,j),q=pair(k,l);
  double v=0.,w=0.;
  for (int s=0;s<states;++s,gp+=np,gpq+=np*np) {
    if (x<aa) v+=weights[s]*g1(gp,i,j);
    const double sym=.5*(gpq[p+q*np]+gpq[q+p*np])*(i==j ? 1. : .5)*(k==l ? 1. : .5);
    double correction=0.;
    if (j==k) correction+=g1(gp,i,l);
    if (i==k) correction+=g1(gp,j,l);
    if (j==l) correction+=g1(gp,i,k);
    if (i==l) correction+=g1(gp,j,k);
    w+=weights[s]*(sym-.25*correction);
  }
  if (x<aa) one[x]=v;
  two[x]=w;
}

// Reshape Q once per macro. Then G_a(mu,i)=sum_jkl Q(j,mu,l,k) G2(i,j,k,l)
// is a single (n x a^3) times (a^3 x a) product.
__global__ void reshape(int n,int a,const double* Q,double* adj) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x;
  if (x>=n*a*a*a) return;
  const int mu=x%n,j=x/n%a,k=x/n/a%a,l=x/n/a/a;
  adj[x]=Q[j+a*(mu+n*(l+a*k))];
}

struct State {
  double tol,rz,beta,alpha;
  int done;
};

__global__ void true_residual(int n,const double* e,const double* b,const double* z,
                              const double* hz,double* r) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,s=blockIdx.y;
  const int j=i+s*n;
  if (i<n) r[j]=b[j]-(hz[j]-e[s]*z[j]);
}

__device__ inline double sum(double x) {
  __shared__ double warp[32];
  const int tid=threadIdx.x;
  for (int delta=16;delta;delta/=2) x+=__shfl_down_sync(0xffffffff,x,delta);
  if (!(tid%32)) warp[tid/32]=x;
  __syncthreads();
  if (tid<32) {
    x=tid<blockDim.x/32 ? warp[tid] : 0.;
    for (int delta=16;delta;delta/=2) x+=__shfl_down_sync(0xffffffff,x,delta);
    if (!tid) warp[0]=x;
  }
  __syncthreads();
  const double result=warp[0];
  __syncthreads();
  return result;
}

// Both CPU and FP64 GPU Schur use a truncated CG response at the iteration
// cap. Require each completed root to meet the original tolerance, and
// bound the recurrence defect even for roots still active at that cap.
__global__ void verify(int n,const double* r,const double* recurrence,const State* status,int* bad) {
  const int s=blockIdx.x;
  double r2=0.,d2=0.;
  for (int i=s*n+threadIdx.x;i<(s+1)*n;i+=blockDim.x) {
    const double d=r[i]-recurrence[i];
    r2+=r[i]*r[i]; d2+=d*d;
  }
  r2=sum(r2); d2=sum(d2);
  const double tol=status[s].tol;
  if (!threadIdx.x && (!isfinite(tol) || !isfinite(status[s].rz) || !isfinite(r2) || !isfinite(d2) ||
      sqrt(d2)>.01*tol || (status[s].done && sqrt(r2)>tol))) atomicExch(bad,1);
}

// Rank by (diagonal, CSF index). Each warp can stop as soon as its
// row is excluded, without a global sort or a host list of indices.
__global__ void lowest(int n,int k,const double* d,int* list) {
  const int lane=threadIdx.x%32,i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (i>=n) return;
  const double x=isfinite(d[i]) ? d[i] : INFINITY;
  int rank=0;
  for (int l=0;l<n && rank<k;l+=32) {
    const int j=l+lane;
    const double t=j<n && isfinite(d[j]) ? d[j] : INFINITY;
    rank+=__popc(__ballot_sync(~0u,t<x || (t==x && j<i)));
  }
  if (!lane && rank<k) list[rank]=i;
}

// Extract a principal submatrix of the sorted FP64 CSR operator.
__global__ void block_h(int k,const int* list,const uint2* row,const uint16_t* col,
                        const double* values,double* h) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=k*k) return;
  const int r=list[i%k],c=list[i/k];
  unsigned l=row[r].x,u=row[r+1].x;
  while (l<u) {
    const unsigned m=(l+u)/2;
    if (col[m]<c) l=m+1;
    else u=m;
  }
  h[i]=l<row[r+1].x && col[l]==c ? values[l] : 0.;
}

// Also apply the diagonal preconditioner in the first pass. The second
// overwrites just the selected rows before projecting against all roots.
template<bool back>
__global__ void block_prec(int n,int k,const int* list,const double* u,const double* lambda,
                           const double* e,const double* src,double* dst,const double* diag,double* w) {
  const int lane=threadIdx.x%32,i=(blockIdx.x*blockDim.x+threadIdx.x)/32,s=blockIdx.y;
  if (!back)
    for (int l=blockIdx.x*blockDim.x+threadIdx.x;l<n;l+=gridDim.x*blockDim.x)
      w[l+n*s]=src[l+n*s]/fmax(diag[l]-e[s],.05);
  if (i>=k) return;
  double t=0.;
  for (int j=lane;j<k;j+=32)
    t+=u[j+k*i]*(back ? src[j+k*s] : src[list[j]+n*s]);
  for (int d=16;d;d/=2) t+=__shfl_down_sync(~0u,t,d);
  if (!lane) {
    if (back) dst[list[i]+n*s]=t;
    else dst[i+k*s]=t/fmax(lambda[i]-e[s],.05);
  }
}

__global__ void precondition(int n,const double* diag,const double* e,const double* r,double* w) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, s=blockIdx.y;
  if (i<n) w[i+s*n]=r[i+s*n]/fmax(diag[i]-e[s],.05);
}

// Small state counts yield very narrow C^T X products. Split along CSFs
// and use one warp per state to combine up to 32 partials deterministically.
// Stage 1 subtracts C(C^T X) and forms the next overlaps in the same pass.
__device__ inline double warp_sum(double x) {
  for (int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffff,x,d);
  return x;
}

template<int stage>
__global__ void project_tile(int n,int states,const double* roots,double* x,
                             const double* prior,double* next,const double* src,
                             const int* ids,const double* e,const double* diag) {
  constexpr int width=8;
  const int lane=threadIdx.x%32,warp=threadIdx.x/32,s=blockIdx.y;
  __shared__ double ov[width],partial[width][width];
  if (stage) {
    double t=lane<gridDim.x ? prior[(s*width+warp)*32+lane] : 0.;
    t=warp_sum(t);
    if (!lane) ov[warp]=t;
    __syncthreads();
  }
  double dot[width]={};
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
    const int j=i+s*n;
    double val;
    if (!stage && diag) val=src[j]/fmax(diag[i]-e[s],.05);
    else if (!stage && ids) val=x[j]-e[ids[s+1]]*src[j];
    else val=x[j];
    double c[width];
#pragma unroll
    for (int r=0;r<width;++r) {
      c[r]=r<states ? roots[i+r*n] : 0.;
      if (stage) val-=ov[r]*c[r];
    }
    if (stage || src) x[j]=val;
    if (stage<2) {
#pragma unroll
      for (int r=0;r<width;++r) dot[r]+=c[r]*val;
    }
  }
  if (stage<2) {
#pragma unroll
    for (int r=0;r<width;++r) {
      const double t=warp_sum(dot[r]);
      if (!lane) partial[r][warp]=t;
    }
    __syncthreads();
    const double t=warp_sum(lane<width ? partial[warp][lane] : 0.);
    if (!lane) next[(s*width+warp)*32+blockIdx.x]=t;
  }
}

// Compact only the unfinished states, with a single scalar readback per CG step.
__global__ void directions(int n,const double* b,const double* r,const double* w,
                           double* p,State* status,bool initial,double rtol) {
  const int s=blockIdx.x;
  if (!initial && status[s].done) return;
  double rz=0.,r2=0.,b2=0.;
  for (int i=s*n+threadIdx.x;i<(s+1)*n;i+=blockDim.x) {
    rz+=r[i]*w[i]; r2+=r[i]*r[i];
    if (initial) b2+=b[i]*b[i];
  }
  rz=sum(rz); r2=sum(r2);
  if (initial) b2=sum(b2);
  if (!threadIdx.x) {
    State& st=status[s];
    if (initial) st.tol=rtol*sqrt(b2);
    st.done=(!isfinite(r2) || !isfinite(rz) || !(rz>0.) || sqrt(r2)<=st.tol ||
             (initial && !(sqrt(b2)>1.e-30)));
    st.beta=(initial || st.done) ? 0. : rz/st.rz;
    st.rz=rz;
  }
  __syncthreads();
  if (!status[s].done)
    for (int i=s*n+threadIdx.x;i<(s+1)*n;i+=blockDim.x)
      p[i]=initial ? w[i] : w[i]+status[s].beta*p[i];
}

__global__ void active(const State* states,int count,int* ids) {
  int m=0;
  for (int i=0;i<count;++i) {
    if (states[i].done<0) { ids[0]=-1; return; }
    if (!states[i].done) ids[++m]=i;
  }
  ids[0]=m;
}

__global__ void gather(int n,const int* ids,const double* p,double* x) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
  if (i<n) x[i+k*n]=p[i+n*ids[k+1]];
}
__global__ void shift(int n,const int* ids,const double* e,const double* p,double* hp) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y,s=ids[k+1];
  if (i<n) hp[i+k*n]-=e[s]*p[i+k*n];
}
__global__ void advance(int n,const int* ids,double floor,const double* p,const double* hp,
                        State* status,double* z,double* residual) {
  const int k=blockIdx.x,s=ids[k+1];
  double pap=0.,p2=0.;
  for (int i=n*k+threadIdx.x;i<n*(k+1);i+=blockDim.x) {
    pap+=p[i]*hp[i]; p2+=p[i]*p[i];
  }
  pap=sum(pap); p2=sum(p2);
  if (!isfinite(pap) || !(pap>floor*p2)) {
    if (!threadIdx.x) status[s].done=-1;
    return;
  }
  const double alpha=status[s].rz/pap;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) {
    z[i+s*n]+=alpha*p[i+k*n];
    residual[i+s*n]-=alpha*hp[i+k*n];
  }
}

// Reuse the last CG direction buffers for all candidates and their images.
// H*z is reconstructed from the final residual without another Sigma.
__global__ void candidates(int n,const double* e,const double* z,const double* b,
                           const double* r,double* q,double* hq) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,s=blockIdx.y;
  if (i<n) {
    const int j=s*n+i;
    q[j]=z[j]; hq[j]=e[s]*z[j]+b[j]-r[j];
  }
}

__global__ void scale_overlap(int states,const double* e,double* ov) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<states*states) ov[i]*=e[i%states];
}

// With a preprojected panel only its newly accepted columns remain in MGS2.
// Always check the acceptance threshold against the original norm of z.
__global__ void recycle(int n,int states,int limit,const double* roots,const double* e,
                        const double* z,const double* b,const double* r,
                        double* Q,double* HQ,int* rank,int s,int prior) {
  const int nc=*rank;
  if (nc>=limit) return;
  double* q=Q+nc*n;
  double* hq=HQ+nc*n;
  double z2=0.;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) {
    const int j=s*n+i;
    q[i]=prior<0 ? z[j] : b[j];
    hq[i]=prior<0 ? e[s]*z[j]+b[j]-r[j] : r[j];
    z2+=z[j]*z[j];
  }
  const double zn=sqrt(sum(z2));
  if (!(zn>1.e-14) || !isfinite(zn)) return;
  for (int pass=0;pass<2;++pass)
    for (int j=prior<0 ? 0 : states+prior;j<states+nc;++j) {
      const double* v=j<states ? roots+j*n : Q+(j-states)*n;
      const double* hv=j<states ? v : HQ+(j-states)*n;
      double ov=0.;
      for (int i=threadIdx.x;i<n;i+=blockDim.x) ov+=q[i]*v[i];
      ov=sum(ov);
      const double hov=j<states ? ov*e[j] : ov;
      for (int i=threadIdx.x;i<n;i+=blockDim.x) {
        q[i]-=ov*v[i]; hq[i]-=hov*hv[i];
      }
    }
  double norm=0.;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) norm+=q[i]*q[i];
  norm=sqrt(sum(norm));
  if (!(norm>1.e-3*zn && norm>1.e-12 && isfinite(norm))) return;
  for (int i=threadIdx.x;i<n;i+=blockDim.x) { q[i]/=norm; hq[i]/=norm; }
  if (!threadIdx.x) *rank=nc+1;
}

__global__ void symmetrize_ritz(double* a,int r) {
  const int i=blockIdx.x,j=threadIdx.x;
  if (i<j && j<r) a[i+r*j]=a[j+r*i]=.5*(a[i+r*j]+a[j+r*i]);
}

__global__ void ritz_weights(double* y,int r,const double* eval,const double* e,double gap) {
  const int s=blockIdx.x,k=threadIdx.x;
  // Eigenvalues are sorted ascending. Reject the entire guess when any gap fails.
  if (k<r) y[k+s*r]=eval[0]-e[s]>gap ? y[k+s*r]/(eval[k]-e[s]) : 0.;
}

__global__ void residual(int n,const double* e,const double* z,double* r) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,s=blockIdx.y;
  if (i<n) r[i+s*n]+=e[s]*z[i+s*n];
}
}  // namespace ci_schur

struct CasCISchurImpl final : CasCISchur {
  bool coupled=true;
  CasCiSigma& op;
  cublasHandle_t blas;
  const plan::CiPlan config;
  CasCISchurImpl(CasCiSigma& sigma,cublasHandle_t handle,const plan::CiPlan& cfg)
    : op(sigma),blas(handle),config(cfg) { gram.hardware=cfg.device; }

#ifdef BAGEL_CAS_SOLVER
  int rows=0,states=0,a=0,aa=0,np=0,n=0,c=0,v=0,o=0,m=0,nrot=0;
  int maxiter=0,limit=0,rank=0;
  double rtol=0.,gap=0.;
  bool first=true,allow_panel=false;
  int resident=-1,tiles=0;
  Buffer<> part1,adjusted;
  CasCiGram gram;
  Buffer<> roots,e,weight,diag,Bref,Z;
  Buffer<> b,z,res,w,p,directions,hp,overlap;
  Buffer<ci_schur::State> status;
  Buffer<int> ids;
  // Shared Ritz subspace and its independent image under H.
  Buffer<> Q,HQ,ritz,eig,work,y,ye;
  Buffer<> eigenvectors,spectrum;
  bool spectrum_valid=false,spectral=false;
  double first_external=0.;
  Buffer<int> count,info;
  cusolverDnHandle_t solver{};
  // Macro-invariant DF and orbital data.
  Buffer<> laa,lca,direct,exchange,B,qc,adj,C,F,U;
  Buffer<> trial,out,Ta,Tct,h,df,tmp,h1,h2,buf,dh,dv,G1,G2;
  size_t calls=0,products=0,spectral_calls=0;
  bool mixed=false;
  size_t trials=0,trial_images=0,checks=0,retries=0;
  size_t truncated=0,block_calls=0,cg_steps=0;
  Buffer<int> selected;
  int order=0;

  ~CasCISchurImpl() override {
    if (solver) cusolverDnDestroy(solver);
  }

  static void require(cusolverStatus_t s) {
    if (s!=CUSOLVER_STATUS_SUCCESS) throw runtime_error("CUDA Schur eigensolve error "+std::to_string(int(s)));
  }

  void mm(bool ta,bool tb,int l,int k,int j,double alpha,const double* A,int lda,
          const double* D,int ldd,double beta,double* Y,int ldy) {
    check(cublasDgemm(blas,ta ? CUBLAS_OP_T : CUBLAS_OP_N,tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                       l,k,j,&alpha,A,lda,D,ldd,&beta,Y,ldy));
  }

  bool begin(int ncsf,int ns,int active,int recycle,const double* columns,const double* energies,
             const double* weights,int maxit,double tolerance,double floor) override {
    if (!coupled || recycle>256 || ns<=0 || ns>64 || ns!=op.capacity || active>32 || ncsf!=op.rows ||
        active*(active+1)/2!=op.pairs || size_t(op.rp)*ns>std::numeric_limits<int>::max())
      return false;
    rows=ncsf; states=ns; a=active; aa=a*a; np=op.pairs;
    spectral=spectrum_valid && rows>states;
    if (spectral) {
      for (int s=0;s<states;++s) {
        const double delta=first_external-energies[s];
        if (!std::isfinite(delta) || !(delta>std::max(0.,floor))) return false;
      }
      weight.upload(weights,states);
      e.upload(energies,states);
      const size_t nr=size_t(rows)*states;
      Bref.resize(nr*np); Z.resize(nr*np);
      b.resize(nr); z.resize(nr); y.resize(nr);
      op.prepare(states,eigenvectors.p,Bref.p);
      return true;
    }
    if (resident<0) {
      int device,warp,blocks;
      check(cudaGetDevice(&device));
      check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device));
      check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ci_schur::project_tile<0>,256,0));
      resident=warp==32 ? gram.hardware.sm*blocks : 0;
    }
    const int fast=ci_tuning().schur_fast;
    allow_panel=fast&1;
    // project_tile has eight state warps and one lane per partial sum.
    tiles=(fast&2) && states<=8
        ? std::min({32,(rows+255)/256,(resident+states-1)/states}) : 0;
    if (tiles) part1.resize(states*8*32);
    maxiter=maxit; rtol=tolerance; gap=floor; rank=0; limit=recycle;
    const size_t nr=size_t(rows)*states;
    roots.upload(columns,nr); e.upload(energies,states); weight.upload(weights,states);
    diag.resize(rows);
    Bref.resize(nr*np); Z.resize(nr*np);
    b.resize(nr); z.resize(nr); res.resize(nr); w.resize(nr); p.resize(nr);
    directions.resize(nr); hp.resize(nr); overlap.resize(states*states);
    if (tiles) {
      // (I-CC^T)^2 x = x - C(2I-C^TC)(C^Tx). Fold the second
      // projection into a fixed panel once per macro iteration.
      adjusted.resize(nr);
      mm(true,false,states,states,rows,1.,roots.p,rows,roots.p,rows,0.,overlap.p,states);
      check(cudaMemcpyAsync(adjusted.p,roots.p,nr*sizeof(double),cudaMemcpyDeviceToDevice));
      mm(false,false,rows,states,states,-1.,roots.p,rows,overlap.p,states,2.,adjusted.p,rows);
    }
    status.resize(states); ids.resize(states+1);
    op.diagonal(diag.p);
    mixed=config.schur_trial(rows,op.matrix.nnz,rtol) && op.matrix.prepare_trial();
    order=mixed ? config.schur_order(rows,states,op.matrix.nnz,limit) : 0;
    if (limit) {
      if (!solver) require(cusolverDnCreate(&solver));
      info.resize(1);
      if (order && prepare_block()) limit=0;
      else {
        order=0;
        Q.resize(size_t(rows)*limit); HQ.resize(size_t(rows)*limit);
        eig.resize(limit); ritz.resize(limit*limit); count.resize(1);
        y.resize(limit*states); ye.resize(limit*states);
        check(cudaMemsetAsync(count.p,0,sizeof(int)));
      }
    }
    op.prepare(states,roots.p,Bref.p);
    return true;
  }

  // This block replaces the recycled subspace within its memory budget.
  // Q holds the eigenvectors. HQ doubles as solver scratch and stores
  // the transpose for contiguous warp reads during back transformation.
  bool prepare_block() {
    const int k=order;
    Q.resize(size_t(k)*k);
    eig.resize(k);
    int lw=0;
    require(cusolverDnDsyevd_bufferSize(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                        k,Q.p,k,eig.p,&lw));
    const int scratch=std::max(k*k,lw);
    if (size_t(k)*(k+states+2)+scratch>2*size_t(rows)*limit) return false;
    HQ.resize(scratch);
    selected.resize(k);
    y.resize(k*states);
    const auto& h=op.matrix;
    ci_schur::lowest<<<(rows+3)/4,128>>>(rows,k,diag.p,selected.p);
    ci_schur::block_h<<<(k*k+255)/256,256>>>(k,selected.p,h.row.p,h.col.p,h.values.p,Q.p);
    check(cudaGetLastError());
    require(cusolverDnDsyevd(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                             k,Q.p,k,eig.p,HQ.p,lw,info.p));
    int code;
    info.download(&code,1);
    if (code) return false;
    const double one=1.,zero=0.;
    check(cublasDgeam(blas,CUBLAS_OP_T,CUBLAS_OP_N,k,k,&one,Q.p,k,&zero,Q.p,k,HQ.p,k));
    return true;
  }

  void factors(int q,int nao,int closed,int virt,const double* resident,const double* active,
               const double* mixed) override {
    c=closed; v=virt; n=nao; o=c+a; m=o+v; nrot=(c+v)*a+c*v;
    if (c<=0 || v<=0 || m>n || !resident)
      throw runtime_error("Invalid CSF Schur coupling dimensions");
    const size_t cells=size_t(n)*o;
    if (cells*std::max(aa,c*a)>std::numeric_limits<int>::max())
      throw runtime_error("CSF Schur coupling tensor too large");
    laa.upload(active,size_t(q)*aa); lca.upload(mixed,size_t(q)*c*a);
    // Only the active columns of LO enter the exchange term. When the
    // discarded output rows can hold a packed active panel, gather them
    // on device and skip all closed-column products at no extra peak.
    const bool compact=size_t(q)<=size_t(c)*c;
    const size_t active_cells=size_t(n)*a;
    direct.resize(cells*aa);
    exchange.resize(compact ? active_cells*(q+size_t(c)*a) : cells*c*a);
    B.resize(size_t(n)*c*aa); qc.resize(size_t(n)*a*aa); adj.resize(qc.count);
    trial.resize(nrot); out.resize(nrot);
    Ta.resize(n*a); Tct.resize(n*c); h.resize(aa); df.resize(aa); tmp.resize(aa*aa);
    h1.resize(aa); h2.resize(aa*aa); buf.resize(aa*aa);
    dh.resize(np); dv.resize(np*np); G1.resize(np*states); G2.resize(np*np*states);
    mm(true,false,n*o,aa,q,1.,resident,q,laa.p,q,0.,direct.p,n*o);
    if (compact) {
      auto la=exchange.p+active_cells*c*a;
      const size_t width=size_t(q)*a*sizeof(double);
      check(cudaMemcpy2DAsync(la,width,resident+size_t(q)*c,size_t(q)*o*sizeof(double),
                              width,n,cudaMemcpyDeviceToDevice));
      mm(true,false,n*a,c*a,q,1.,la,q,lca.p,q,0.,exchange.p,n*a);
    } else {
      mm(true,false,n*o,c*a,q,1.,resident,q,lca.p,q,0.,exchange.p,n*o);
    }
    ci_schur::coupling<<<dim3((n*std::max(a,c)+255)/256,aa),256>>>(
        direct.p,exchange.p+(compact ? 0 : c),B.p,qc.p,c,a,n,compact ? a : o);
    ci_schur::reshape<<<(n*a*aa+255)/256,256>>>(n,a,qc.p,adj.p);
    check(cudaGetLastError());
    first=true;
  }

  void rotate(bool transpose) {
    // h1 and h2 end in their original buffers after 2 and 4 modes.
    for (int s=1;s<aa;s*=a) {
      ci_schur::rotate<<<(aa+255)/256,256>>>(a,aa,s,transpose,U.p,h1.p,buf.p);
      std::swap(h1.p,buf.p);
    }
    for (int s=1;s<aa*aa;s*=a) {
      ci_schur::rotate<<<(aa*aa+255)/256,256>>>(a,aa*aa,s,transpose,U.p,h2.p,buf.p);
      std::swap(h2.p,buf.p);
    }
  }

  void forward(const double* ca) {
    const double *va=ca+c*a,*vc=va+v*a;
    const double *A=C.p+c*n,*V=C.p+o*n,*fc=F.p+c*m,*fv=fc+o;
    mm(false,false,n,a,v,1.,V,n,va,v,0.,Ta.p,n);
    mm(false,false,n,a,c,-1.,C.p,n,ca,c,1.,Ta.p,n);
    mm(true,true,c,n,v,1.,vc,v,V,n,0.,Tct.p,c);
    mm(false,true,c,n,a,1.,ca,c,A,n,1.,Tct.p,c);
    mm(true,false,a,a,v,1.,va,v,fv,m,0.,h.p,a);
    mm(true,false,a,a,c,-1.,ca,c,fc,m,1.,h.p,a);
    mm(true,false,aa,1,c*n,1.,B.p,c*n,Tct.p,c*n,0.,df.p,aa);
    const double one=1.,zero=0.;
    check(cublasDgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,a,a,n,
                                    &one,qc.p,a,a*n,Ta.p,n,0,&zero,tmp.p,a,aa,aa));
    ci_schur::symmetrize<<<(aa*aa+255)/256,256>>>(a,h.p,df.p,tmp.p,h1.p,h2.p);
    rotate(false);
    ci_schur::pack<<<(aa*aa+255)/256,256>>>(a,np,h1.p,h2.p,dh.p,dv.p);
    check(cudaGetLastError());
    op.apply_prepared(blas,states,Bref.p,dh.p,dv.p,b.p);
    if (!spectral) project(b.p,states);
  }

  void adjoint(double* ca) {
    op.prepare(states,z.p,Z.p);
    const double one=1.,zero=0.;
    check(cublasDgemmStridedBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,np,1,rows,
        &one,Bref.p,rows,rows*np,z.p,rows,rows,&zero,G1.p,np,np,states));
    gram.apply(blas,np,np,rows,Z.p,rows*np,Bref.p,rows*np,G2.p,states);
    ci_schur::unpack<<<(aa*aa+255)/256,256>>>(a,np,states,weight.p,G1.p,G2.p,h1.p,h2.p);
    rotate(true);
    check(cudaGetLastError());
    const double *A=C.p+c*n,*V=C.p+o*n,*fc=F.p+c*m,*fv=fc+o;
    double *va=ca+c*a,*vc=va+v*a;
    mm(false,false,v,a,a,-4.,fv,m,h1.p,a,1.,va,v);
    mm(false,false,c,a,a,4.,fc,m,h1.p,a,1.,ca,c);
    mm(false,false,c*n,1,aa,1.,B.p,c*n,h1.p,aa,0.,Tct.p,c*n);
    mm(true,true,v,c,n,-2.,V,n,Tct.p,c,1.,vc,v);
    mm(false,false,c,a,n,-2.,Tct.p,c,A,n,1.,ca,c);
    mm(false,true,n,a,a*aa,1.,adj.p,n,h2.p,a,0.,Ta.p,n);
    mm(true,false,v,a,n,-4.,V,n,Ta.p,n,1.,va,v);
    mm(true,false,c,a,n,4.,C.p,n,Ta.p,n,1.,ca,c);
  }

  // Both paths project twice against the complete state-averaged manifold.
  // A source means either shifted Hp (compact IDs) or preconditioned r.
  void project(double* x,int cols,const double* src=nullptr,const int* compact=nullptr) {
    if (tiles) {
      const dim3 grid(tiles,cols);
      ci_schur::project_tile<0><<<grid,256>>>(rows,states,roots.p,x,nullptr,part1.p,
          src,compact,e.p,src && !compact ? diag.p : nullptr);
      ci_schur::project_tile<2><<<grid,256>>>(rows,states,adjusted.p,x,part1.p,nullptr,
          nullptr,nullptr,nullptr,nullptr);
      check(cudaGetLastError());
      return;
    }
    const dim3 grid((rows+255)/256,cols);
    if (compact) ci_schur::shift<<<grid,256>>>(rows,compact,e.p,src,x);
    else if (src) ci_schur::precondition<<<grid,256>>>(rows,diag.p,e.p,src,x);
    for (int pass=0;pass<2;++pass) {
      mm(true,false,states,cols,rows,1.,roots.p,rows,x,rows,0.,overlap.p,states);
      mm(false,false,rows,cols,states,-1.,roots.p,rows,overlap.p,states,1.,x,rows);
    }
  }

  void recycle() {
    if (rank>=limit) return;
    const bool panel=allow_panel && plan::recycle_panel(gram.hardware,rows,states,rank);
    // Project the panel against the fixed basis using two passes of block
    // Gram-Schmidt. Apply the identical coefficients to its H image.
    if (panel) {
      ci_schur::candidates<<<dim3((rows+255)/256,states),256>>>(
          rows,e.p,z.p,b.p,res.p,directions.p,hp.p);
      for (int pass=0;pass<2;++pass) {
        mm(true,false,states,states,rows,1.,roots.p,rows,directions.p,rows,0.,overlap.p,states);
        mm(false,false,rows,states,states,-1.,roots.p,rows,overlap.p,states,1.,directions.p,rows);
        ci_schur::scale_overlap<<<(states*states+255)/256,256>>>(states,e.p,overlap.p);
        mm(false,false,rows,states,states,-1.,roots.p,rows,overlap.p,states,1.,hp.p,rows);
        if (rank) {
          mm(true,false,rank,states,rows,1.,Q.p,rows,directions.p,rows,0.,y.p,rank);
          mm(false,false,rows,states,rank,-1.,Q.p,rows,y.p,rank,1.,directions.p,rows);
          mm(false,false,rows,states,rank,-1.,HQ.p,rows,y.p,rank,1.,hp.p,rows);
        }
      }
    }
    for (int s=0;s<states;++s)
      ci_schur::recycle<<<1,512>>>(rows,states,limit,roots.p,e.p,z.p,
          panel ? directions.p : b.p,panel ? hp.p : res.p,Q.p,HQ.p,count.p,s,panel ? rank : -1);
    check(cudaGetLastError());
    int new_rank=0;
    count.download(&new_rank,1);
    if (new_rank==rank) return;
    rank=new_rank;
    mm(true,false,rank,rank,rows,1.,Q.p,rows,HQ.p,rows,0.,ritz.p,rank);
    ci_schur::symmetrize_ritz<<<rank,256>>>(ritz.p,rank);
    int lw=0;
    require(cusolverDnDsyevd_bufferSize(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                                        rank,ritz.p,rank,eig.p,&lw));
    work.resize(lw);
    require(cusolverDnDsyevd(solver,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,
                             rank,ritz.p,rank,eig.p,work.p,lw,info.p));
    int err;
    info.download(&err,1);
    if (err) throw runtime_error("Schur Ritz decomposition failed");
  }

  void initialize() {
    const size_t bytes=size_t(rows)*states*sizeof(double);
    check(cudaMemcpyAsync(res.p,b.p,bytes,cudaMemcpyDeviceToDevice));
    if (!rank) {
      check(cudaMemsetAsync(z.p,0,bytes));
      return;
    }
    mm(true,false,rank,states,rows,1.,Q.p,rows,b.p,rows,0.,y.p,rank);
    mm(true,false,rank,states,rank,1.,ritz.p,rank,y.p,rank,0.,ye.p,rank);
    ci_schur::ritz_weights<<<states,256>>>(ye.p,rank,eig.p,e.p,gap);
    mm(false,false,rank,states,rank,1.,ritz.p,rank,ye.p,rank,0.,y.p,rank);
    mm(false,false,rows,states,rank,1.,Q.p,rows,y.p,rank,0.,z.p,rows);
    mm(false,false,rows,states,rank,-1.,HQ.p,rows,y.p,rank,1.,res.p,rows);
    ci_schur::residual<<<dim3((rows+255)/256,states),256>>>(rows,e.p,z.p,res.p);
    project(res.p,states);
  }

  int update(bool initial) {
    if (order) {
      const dim3 grid((order+3)/4,states);
      ci_schur::block_prec<false><<<grid,128>>>(rows,order,selected.p,Q.p,eig.p,e.p,
                                               res.p,y.p,diag.p,w.p);
      ci_schur::block_prec<true><<<grid,128>>>(rows,order,selected.p,HQ.p,eig.p,e.p,
                                              y.p,w.p,nullptr,nullptr);
      project(w.p,states);
    } else project(w.p,states,res.p);
    ci_schur::directions<<<states,512>>>(rows,b.p,res.p,w.p,p.p,status.p,initial,rtol);
    ci_schur::active<<<1,1>>>(status.p,states,ids.p);
    check(cudaGetLastError());
    int result;
    ids.download(&result,1);
    return result;
  }

  bool add(const double* rot,const double* coeff,const double* fock,const double* u,
           double* result,size_t& iters,size_t& sigmas,bool device_vectors) override {
    if (first) {
      C.upload(coeff,size_t(m)*n); F.upload(fock,size_t(m)*m); U.upload(u,aa);
      first=false;
    }
    ++calls;
    if (!device_vectors) trial.upload(rot,nrot);
    forward(device_vectors ? rot : trial.p);
    if (spectral) {
      // The equal-weight model space is precisely the first states
      // eigenvectors. Its orthogonal complement gives the exact resolvent.
      const int r=rows-states;
      const auto outside=eigenvectors.p+size_t(states)*rows;
      mm(true,false,r,states,rows,1.,outside,rows,b.p,rows,0.,y.p,r);
      ci_schur::divide_gaps<<<dim3((r+255)/256,states),256>>>(r,spectrum.p+states,e.p,y.p);
      check(cudaGetLastError());
      mm(false,false,rows,states,r,1.,outside,rows,y.p,r,0.,z.p,rows);
      ++spectral_calls;
    } else if (!solve_iterative(iters,sigmas)) {
      return false;
    }
    if (!device_vectors) out.upload(result,nrot);
    adjoint(device_vectors ? result : out.p);
    if (!device_vectors) out.download(result,nrot);
    return true;
  }

  bool audit(size_t& sigmas) {
    ++checks;
    op.apply(blas,states,z.p,hp.p);
    sigmas+=states; products+=states;
    ci_schur::true_residual<<<dim3((rows+255)/256,states),256>>>(rows,e.p,b.p,z.p,hp.p,w.p);
    project(w.p,states);
    check(cudaMemsetAsync(ids.p,0,sizeof(int)));
    ci_schur::verify<<<states,512>>>(rows,w.p,res.p,status.p,ids.p);
    check(cudaGetLastError());
    int bad;
    ids.download(&bad,1);
    if (!bad) std::swap(w.p,res.p); // recycle H*z from the true residual
    return !bad;
  }

  bool iterate(size_t& iters,size_t& sigmas,bool trial) {
    initialize();
    int active=update(true);
    for (int k=0;k<maxiter && active>0;++k) {
      const dim3 grid((rows+255)/256,active);
      ci_schur::gather<<<grid,256>>>(rows,ids.p,p.p,directions.p);
      if (trial) {
        op.matrix.trial_apply(active,directions.p,hp.p);
        trial_images+=active;
      } else op.apply(blas,active,directions.p,hp.p);
      ++iters; ++cg_steps; sigmas+=active; products+=active;
      project(hp.p,active,directions.p,ids.p);
      ci_schur::advance<<<active,512>>>(rows,ids.p,gap,directions.p,hp.p,status.p,z.p,res.p);
      project(res.p,states);
      active=update(false);
    }
    // Non-positive curvature leaves the input sigma unmodified, so the
    // outer trust-region solver can retry with an orbital-only Hessian.
    if (active<0 || (trial && !audit(sigmas))) return false;
    if (active>0) ++truncated;
    return true;
  }

  bool solve_iterative(size_t& iters,size_t& sigmas) {
    if (order) ++block_calls;
    if (mixed) ++trials;
    if (!iterate(iters,sigmas,mixed)) {
      if (!mixed) return false;
      ++retries;
      mixed=false;
      // The recycled basis was not modified by the trial.
      if (!iterate(iters,sigmas,false)) return false;
    }
    recycle();
    return true;
  }
#else
  bool begin(int,int,int,int,const double*,const double*,const double*,int,double,double) override {
    return false;
  }
  void factors(int,int,int,int,const double*,const double*,const double*) override {}
  bool add(const double*,const double*,const double*,const double*,double*,size_t&,size_t&,bool) override {
    return false;
  }
#endif
};

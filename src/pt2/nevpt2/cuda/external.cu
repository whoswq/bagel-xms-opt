// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/pt2/nevpt2/cuda/external.h>
#include <src/pt2/nevpt2/cuda/ozaki.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>

namespace bagel { namespace gpu {
namespace {

#ifdef BAGEL_NEVPT2_THREADS
constexpr int threads = BAGEL_NEVPT2_THREADS;
static_assert(threads==64 || threads==128 || threads==256,"unsupported NEVPT2 launch size");
#else
constexpr int threads = 256;
#endif
constexpr int max_blocks = 1024;
constexpr int partial_size = 5*max_blocks;
int blocks(size_t n) { return static_cast<int>(std::min<size_t>(max_blocks,1+(n-1)/threads)); }

// Each kernel owns its partials until the next tile on the same stream.
// The reduction order does not depend on the order in which blocks finish.
__device__ void accumulate(double x,double* partial) {
  __shared__ double local[threads];
  const int t = threadIdx.x;
  local[t] = x;
  __syncthreads();
  for (int d=threads/2; d; d/=2) {
    if (t<d) local[t] += local[t+d];
    __syncthreads();
  }
  if (!t) partial[blockIdx.x] += local[0];
}

// Columns of one virtual panel are ordered [VI(Q,r,i), VA(Q,a,r)].
// Its Gram with a second panel supplies (+0), (-1) and (-2).
struct Panel {
  int start, width, occ, act;
  __host__ __device__ int cols() const { return width*(occ+act); }
  __device__ int vi(int r, int i) const { return r+width*i; }
  __device__ int va(int r, int a) const { return width*occ+a+act*r; }
};
struct Gram {
  const double* g;
  int ld;
  __device__ double operator()(int row,int col) const { return g[row+size_t(ld)*col]; }
};

__global__ void doubles(Gram g,Panel x,Panel y,const double* oe,const double* ve,double* partial) {
  double sum = 0.;
  const int o = x.occ;
  const size_t count = size_t(x.width)*y.width*o*o;
  for (size_t n=blockIdx.x*blockDim.x+threadIdx.x;n<count;n+=blockDim.x*gridDim.x) {
    const int r=n%x.width, i=(n/x.width)%o, s=(n/(x.width*o))%y.width;
    const int j=n/(size_t(x.width)*o*y.width);
    const int u=x.start+r,v=y.start+s;
    if (j>i || v>u) continue;
    const double uv = g(x.vi(r,i),y.vi(s,j));
    const double vu = g(x.vi(r,j),y.vi(s,i));
    const double val = u==v ? uv*uv : 2.*(uv*uv+vu*vu)-2.*uv*vu;
    const double gap=-ve[v]+oe[i]-ve[u]+oe[j];
    sum += isfinite(gap) && gap!=0. ? (i==j ? 1. : 2.)*val/gap : NAN;
  }
  accumulate(sum,partial);
}

// The two exchange-related active vectors are gathered from one Gram.
// For (+1) its right operand holds all IA columns, for (-1) a second
// virtual panel. Keep the native row/column orientations of R and K.
template<bool plus>
__global__ void singles(Gram g,Panel x,Panel y,const double* oe,const double* ve,
                        const double* rho,const double* k,double threshold,double* partial) {
  double sum = 0.;
  const int o=x.occ, a=x.act;
  const size_t count = size_t(x.width)*o*(plus ? o : y.width);
  for (size_t n=blockIdx.x*blockDim.x+threadIdx.x;n<count;n+=blockDim.x*gridDim.x) {
    const int r=n%x.width, i=(n/x.width)%o, j=n/(x.width*o);
    const int v=x.start+r, w=y.start+j;
    if (plus ? j>i : w>v) continue;
    const int bx=x.vi(r,i), by=plus ? x.vi(r,j) : y.vi(j,i);
    const int ax=plus ? j*a : y.va(j,0), ay=plus ? i*a : x.va(r,0);
    double norm=0.,denom=0.;
    for (int t=0;t<a;++t) {
      double xr=0.,yr=0.,xk=0.,yk=0.;
      for (int b=0;b<a;++b) {
        const int p=plus ? t+b*a : b+t*a;
        const double f=g(bx,ax+b), h=plus ? g(by,ay+b) : g(ay+b,by);
        xr+=f*rho[p]; yr+=h*rho[p]; xk+=f*k[p]; yk+=h*k[p];
      }
      const double f=g(bx,ax+t), h=plus ? g(by,ay+t) : g(ay+t,by);
      if (plus) {
        norm+=2.*(f*xr+h*yr)-h*xr-f*yr;
        denom+=2.*(f*xk+h*yk)-h*xk-f*yk;
      } else {
        norm+=h*yr+f*xr-f*yr;
        denom+=h*yk+f*xk-f*yk;
      }
    }
    if (!plus && v!=w) { norm*=2.; denom*=2.; }
    if (!isfinite(norm) || !isfinite(denom)) sum=NAN;
    if (fabs(norm)>threshold) {
      const double gap=plus ? -denom/norm-ve[v]+oe[i]+oe[j] : denom/norm+oe[i]-ve[w]-ve[v];
      sum += isfinite(gap) && gap!=0. ? (plus && i==j ? .5 : 1.)*norm/gap : NAN;
    }
  }
  accumulate(sum,partial);
}

// Gather the active-active block. Each column is a vectorized a by a
// matrix, so all RDM2 and K2 quadratic forms become two dense GEMMs.
__global__ void pack_pairs(Gram g,int a,int rows,int cols,int xbase,int ybase,double* packed) {
  const size_t count=size_t(rows)*cols*a*a;
  for (size_t n=blockIdx.x*blockDim.x+threadIdx.x;n<count;n+=blockDim.x*gridDim.x) {
    const int pair=n/(a*a), u=n%(a*a);
    packed[n]=g(xbase+(pair%rows)*a+u%a,ybase+(pair/rows)*a+u/a);
  }
}

template<bool plus>
__global__ void pairs(const double* g,const double* rg,const double* kg,int p,int rows,int cols,
                      int first,int second,const double* eig,double threshold,double* partial) {
  double sum = 0.;
  for (size_t n=blockIdx.x*blockDim.x+threadIdx.x;n<size_t(rows)*cols;n+=blockDim.x*gridDim.x) {
    const int i=first+n%rows, j=second+n/rows;
    if (j>i) continue;
    double norm=0.,denom=0.;
    for (int t=0;t<p;++t) {
      const size_t k=n*p+t;
      norm+=g[k]*rg[k];
      denom+=g[k]*kg[k];
    }
    if (i==j) { norm*=.5; denom*=.5; }
    if (!isfinite(norm) || !isfinite(denom)) sum=NAN;
    if (fabs(norm)>threshold) {
      const double gap=plus ? -denom/norm+eig[i]+eig[j] : denom/norm-eig[i]-eig[j];
      sum += isfinite(gap) && gap!=0. ? norm/gap : NAN;
    }
  }
  accumulate(sum,partial);
}

// For short active vectors a warp can consume the original Gram submatrix
// directly. Gather once, apply both quadratic forms, then reduce their
// energy without materializing the three p-by-pairs arrays. Transposing a
// matrix does not change x^T M x, so both signs read contiguous rows.
constexpr int warp_width=32, warps=threads/warp_width;
constexpr int pair_capacity=256; // 16 KiB shared per CTA
template<bool plus>
__global__ void fused_pairs(Gram g,int a,int rows,int cols,int first,int second,
                            int xbase,int ybase,const double* rho,const double* k,
                            const double* eig,double threshold,double* partial) {
  __shared__ double tile[warps][pair_capacity];
  const int w=threadIdx.x/warp_width,lane=threadIdx.x%warp_width,p=a*a;
  auto x=tile[w];
  double sum=0.;
  for (size_t n=blockIdx.x*warps+w;n<size_t(rows)*cols;n+=gridDim.x*warps) {
    const int u=n%rows,v=n/rows,i=first+u,j=second+v;
    if (j>i) continue;
    for (int t=lane;t<p;t+=warp_width)
      x[t]=g(xbase+u*a+t%a,ybase+v*a+t/a);
    __syncwarp();
    double norm=0.,denom=0.;
    for (int t=lane;t<p;t+=warp_width) {
      double rx=0.,kx=0.;
      for (int b=0;b<p;++b) {
        rx+=rho[t+p*b]*x[b];
        kx+=k[t+p*b]*x[b];
      }
      norm+=x[t]*rx;
      denom+=x[t]*kx;
    }
    for (int d=warp_width/2;d;d/=2) {
      norm+=__shfl_down_sync(0xffffffffu,norm,d);
      denom+=__shfl_down_sync(0xffffffffu,denom,d);
    }
    if (!lane) {
      if (i==j) { norm*=.5; denom*=.5; }
      if (!isfinite(norm) || !isfinite(denom)) sum=NAN;
      if (fabs(norm)>threshold) {
        const double gap=plus ? -denom/norm+eig[i]+eig[j] : denom/norm-eig[i]-eig[j];
        sum+=isfinite(gap) && gap!=0. ? norm/gap : NAN;
      }
    }
    __syncwarp();
  }
  accumulate(sum,partial);
}

// Plan in elements, checking every product before it is used in an
// allocation or an int-sized BLAS argument.
size_t product(size_t x,size_t y) {
  if (y && x>std::numeric_limits<size_t>::max()/sizeof(double)/y)
    throw runtime_error("NEVPT2 buffer size overflow");
  return x*y;
}

struct Plan {
  int tile=0;
  size_t factors=0,gram=0,work=0,bytes=0,scratch=0;
  bool resident=false,fused=false;
};

Plan plan(const Nevpt2ExternalInput& in) {
  const size_t q=in.naux,o=in.nclosed,v=in.nvirt,a=in.nact,p=a*a;
  if (p>INT_MAX || o+a>INT_MAX || o*a>INT_MAX)
    throw runtime_error("NEVPT2 dimensions exceed cuBLAS integer range");
  product(q,product(v,o+a));
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  const size_t limit=MemoryBudget{avail,total}.available(0.8,in.max_bytes)/sizeof(double);
  size_t budget=limit;
  // Permanent inputs: IA, canonical energies, four matrices each of
  // dimensions a and a^2, and deterministic output reductions.
  for (auto n:{in.device_ia ? size_t(0) : product(q,o*a),o,v,4*p,product(4*p,p),size_t(partial_size)}) {
    if (n>budget) throw runtime_error("insufficient NEVPT2 device memory for active matrices");
    budget-=n;
  }
  // Keep the native path unchanged. For the fused path amortize each
  // launch over a full wave of 128x128 products, aiming for a Gram of
  // eight L2 volumes. Stop growing when the two FP64 input panels, the
  // output and a full Ozaki probe would exceed the scratch estimate.
  // The actual workspace query and the hard budget remain authoritative.
  size_t width=in.tile ? size_t(in.tile) : std::max<size_t>(1,3072/(o+a));
  if (in.ozaki && !in.tile) {
    int dev,l2,sm;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,dev));
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev));
    const double wave=128.*std::ceil(std::sqrt(double(sm)));
    size_t dim=128*size_t(std::ceil(std::max(wave,std::sqrt(double(l2)))/128.));
    const size_t pitch=(q+63)/64*64;
    // Two FP64 input panels and one INT8 residue per modulus.
    // Each Gram entry needs two FP64 values and one INT32 per modulus.
    const double panel_bytes=2.*(8+in.ozaki_moduli);
    const double gram_bytes=16.+4.*in.ozaki_moduli;
    while (dim>128 && (panel_bytes*pitch+gram_bytes*dim)*dim>budget*sizeof(double)) dim/=2;
    width=std::max<size_t>(1,dim/(o+a));
    // Balance the tail across panels instead of paying for another
    // large, single-use shape. Only two panel widths can result.
    width=(v-1)/((v-1)/width+1)+1;
  }
  for (size_t t=std::min({v,width,size_t(INT_MAX)/(o+a),size_t(46340)});t;t/=2) {
    const size_t d=t*(o+a);
    Plan candidate;
    candidate.tile=int(t);
    candidate.gram=std::max(product(d,d),product(t*o,o*a));
    candidate.fused=in.ozaki && p<=pair_capacity;
    candidate.work=candidate.fused ? 0 : product(3*t*t,p);
    if (candidate.gram>budget || candidate.work>budget-candidate.gram) continue;
    const size_t free=budget-candidate.gram-candidate.work;
    // If the original DF arrays are already on device, keep just two
    // packed panels and leave room for INT8 workspace.
    candidate.resident=(!(in.device_va && (!o || in.device_vi)) || v<=2*t)
                       && product(v,q*(o+a))<=free;
    candidate.factors=product(candidate.resident ? v : 2*t,q*(o+a));
    if (candidate.factors>free) continue;
    candidate.bytes=(limit-free+candidate.factors)*sizeof(double);
    candidate.scratch=(free-candidate.factors)*sizeof(double);
    return candidate;
  }
  throw runtime_error("insufficient NEVPT2 device memory for one orbital panel");
}

void upload(const Nevpt2ExternalInput& in,Panel x,double* dst) {
  const size_t pitch=size_t(in.naux)*x.width*sizeof(double);
  const auto vi=in.device_vi ? in.device_vi : in.vi;
  const auto va=in.device_va ? in.device_va : in.va;
  if (x.occ) check(cudaMemcpy2DAsync(dst,pitch,vi+size_t(x.start)*in.naux,size_t(in.nvirt)*in.naux*sizeof(double),
                     pitch,x.occ,in.device_vi ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
  const size_t active=pitch*x.act;
  check(cudaMemcpyAsync(dst+size_t(in.naux)*x.width*x.occ,va+size_t(x.start)*x.act*in.naux,
                        active,in.device_va ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice));
  device_traffic().h2d+=(in.device_vi ? 0 : pitch*x.occ)+(in.device_va ? 0 : active);
}

void run(const Nevpt2ExternalInput& in,Nevpt2ExternalResult& result) {
  const int q=in.naux,o=in.nclosed,a=in.nact,v=in.nvirt;
  if (q<=0 || o<0 || a<=0 || v<=0 || in.tile<0 || !std::isfinite(in.norm_thresh) || in.norm_thresh<0.)
    throw runtime_error("invalid NEVPT2 dimensions, threshold or tile");
  if ((o && ((!in.vi && !in.device_vi) || (!in.ia && !in.device_ia) || !in.oeig)) ||
      (!in.va && !in.device_va) || !in.veig || !in.rdm1 || !in.kmat || !in.rdm2 ||
      !in.kmat2 || !in.hrdm1 || !in.kmatp || !in.hrdm2 || !in.kmatp2)
    throw runtime_error("missing NEVPT2 input");
  check(cudaSetDevice(in.device));
  Blas blas;
  check(cublasCreate(&blas.h));
  const auto cfg=plan(in);
  result.bytes=cfg.bytes;
  result.resident=cfg.resident;
  const int t=result.tile=cfg.tile;
  const int p=a*a;
  const size_t p2=size_t(p)*p;
  Buffer<> ia,oe,ve,r1,k1,r2,k2,h1,kp,h2,kp2;
  if (o) {
    if (!in.device_ia) ia.upload(in.ia,size_t(q)*o*a);
    oe.upload(in.oeig,o);
  }
  const double* ia_data=in.device_ia ? in.device_ia : ia.p;
  ve.upload(in.veig,v);
  r1.upload(in.rdm1,p); k1.upload(in.kmat,p);
  h1.upload(in.hrdm1,p); kp.upload(in.kmatp,p);
  r2.upload(in.rdm2,p2); k2.upload(in.kmat2,p2);
  h2.upload(in.hrdm2,p2); kp2.upload(in.kmatp2,p2);
  Buffer<> factors(cfg.factors),raw(cfg.gram),work(cfg.work),partial(partial_size);
  check(cudaMemset(partial.p,0,partial_size*sizeof(double)));
  const double threshold=in.norm_thresh;
  nevpt2_ozaki::Route route(in.ozaki,cfg.scratch,in.ozaki_moduli);
  auto gram=[&](int nx,int ny,const double* left,const double* right,bool repeat) {
    route.gemm(blas.h,CUBLAS_OP_T,nx,ny,q,left,right,raw.p,false,repeat);
    return Gram{raw.p,nx};
  };
  auto pair_energy=[&](bool plus,Gram g,int rows,int cols,int first,int second) {
    const int n=rows*cols;
    if (cfg.fused) {
      const int grid=std::min(max_blocks,1+(n-1)/warps);
      if (plus)
        fused_pairs<true><<<grid,threads>>>(g,a,rows,cols,first,second,0,0,h2.p,kp2.p,
                                            oe.p,threshold,partial.p+3*max_blocks);
      else
        fused_pairs<false><<<grid,threads>>>(g,a,rows,cols,first,second,rows*o,cols*o,r2.p,k2.p,
                                             ve.p,threshold,partial.p+4*max_blocks);
      check(cudaGetLastError());
      ++result.fused_pairs;
      return;
    }
    const size_t size=size_t(n)*p;
    double* m=work.p;
    double* r=m+size;
    double* k=r+size;
    pack_pairs<<<blocks(size),threads>>>(g,a,rows,cols,plus ? 0 : rows*o,plus ? 0 : cols*o,m);
    check(cudaGetLastError());
    const auto op=plus ? CUBLAS_OP_N : CUBLAS_OP_T;
    route.gemm(blas.h,op,p,n,p,plus ? h2.p : r2.p,m,r);
    route.gemm(blas.h,op,p,n,p,plus ? kp2.p : k2.p,m,k);
    if (plus)
      pairs<true><<<blocks(n),threads>>>(m,r,k,p,rows,cols,first,second,oe.p,threshold,partial.p+3*max_blocks);
    else
      pairs<false><<<blocks(n),threads>>>(m,r,k,p,rows,cols,first,second,ve.p,threshold,partial.p+4*max_blocks);
    check(cudaGetLastError());
  };
  const size_t pitch=size_t(q)*(o+a);
  for (int first=0; first<v;) {
    const Panel x{first,std::min(t,v-first),o,a};
    double* left=factors.p+(cfg.resident ? first*pitch : 0);
    upload(in,x,left);
    for (int second=0;second<=first;) {
      const Panel y{second,std::min(t,v-second),o,a};
      double* right=first==second ? left : factors.p+(cfg.resident ? second*pitch : t*pitch);
      if (!cfg.resident && first!=second) upload(in,y,right);
      const Gram g=gram(x.cols(),y.cols(),left,right,second!=0);
      if (o) {
        const size_t count=size_t(x.width)*y.width*o;
        doubles<<<blocks(count*o),threads>>>(g,x,y,oe.p,ve.p,partial.p);
        singles<false><<<blocks(count),threads>>>(g,x,y,oe.p,ve.p,r1.p,k1.p,threshold,partial.p+2*max_blocks);
        check(cudaGetLastError());
      }
      pair_energy(false,g,x.width,y.width,first,second);
      second+=y.width;
    }
    if (o) {
      // The (+1) term consumes VI^T IA only, so exclude the VA rows.
      const Gram g=gram(x.width*o,o*a,left,ia_data,false);
      singles<true><<<blocks(size_t(x.width)*o*o),threads>>>(g,x,Panel{},oe.p,ve.p,h1.p,kp.p,
                                                             threshold,partial.p+max_blocks);
      check(cudaGetLastError());
    }
    first+=x.width;
  }
  for (int i=0;i<o;) {
    const int rows=std::min(t,o-i);
    for (int j=0;j<=i;) {
      const int cols=std::min(t,o-j);
      const Gram g=gram(rows*a,cols*a,ia_data+size_t(q)*i*a,ia_data+size_t(q)*j*a,j!=0);
      pair_energy(true,g,rows,cols,i,j);
      j+=cols;
    }
    i+=rows;
  }
  vector<double> host(partial_size);
  partial.download(host.data(),host.size());
  static_cast<Nevpt2GemmStats&>(result)=route.stats;
  result.bytes+=route.bytes();
  for (int s=0;s<5;++s) {
    long double sum=0.;
    for (int i=0;i<max_blocks;++i) sum+=host[s*max_blocks+i];
    result.energy[s]=static_cast<double>(sum);
    if (!std::isfinite(result.energy[s])) throw runtime_error("nonfinite NEVPT2 external energy");
  }
}

} // namespace

bool nevpt2_external(const Nevpt2ExternalInput& in,Nevpt2ExternalResult& out) {
  const auto start=Clock::now();
  out=Nevpt2ExternalResult{};
  try {
    run(in,out);
  } catch (const std::exception& error) {
    out.reason=error.what();
    out.energy.fill(0.);
    cudaGetLastError();
  }
  out.seconds=std::chrono::duration<double>(Clock::now()-start).count();
  return out.reason.empty();
}

} }

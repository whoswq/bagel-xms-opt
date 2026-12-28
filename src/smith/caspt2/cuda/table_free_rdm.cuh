// SPDX-License-Identifier: GPL-3.0-or-later
// Included by rdm.cu after the common ordered-pair RHS packer.
#pragma once
#include <src/smith/caspt2/cuda/table_free_rdm.h>
#include <src/multi/casscf/cuda/ci/tiled/walk.cuh>
#include <src/util/cuda/ozaki.cuh>
#include <src/util/cuda/resources.h>

namespace bagel { namespace gpu {
namespace {

__host__ __device__ inline int triangular_pairs(int end) { return end*(end+1)/2; }

// Apply a single ordered generator to a column of the current stripe.
// For the initial projection the input is an ordinary CI vector (stride=1).
__device__ inline double ordered_dot(const tiled::Tables& t,int row,int i,int j,
                                     const double* x,int stride) {
  if (i==j) {
    const auto code=t.csf[row];
    const int occ=((code>>i)&1)+2*((code>>(16+i))&1);
    return occ*x[size_t(row)*stride];
  }
  const auto links=tiled::links(t,row,i,j);
  double value=0.;
  for (unsigned k=links.first;k<links.last;++k) {
    const unsigned edge=t.edge[k], col=links.base+(edge&((1u<<tiled::Paths::bits)-1));
    value+=t.lut[edge>>tiled::Paths::bits]*x[size_t(col)*stride];
  }
  return value;
}

// Each stripe contains complete sets of k for one or more values of l.
// Adjacent columns at fixed row are contiguous for subsequent gathers.
__global__ void bra_stripe(tiled::Tables t,int n,int rows,int start,int width,
                           const double* root,double* d) {
  const int r=blockIdx.x*blockDim.x+threadIdx.x;
  if (r>=rows) return;
  const int b=start+blockIdx.y;
  d[size_t(r)*width+blockIdx.y]=ordered_dot(t,r,b%n,b/n,root,1);
}

// For a=ij <= b=kl use E_ij D_kl - delta_jk D_il. Both D columns
// are in this stripe, even for the normal-order correction. The alternative
// E_kl D_ij - delta_il D_kj used by csf_pairs needs all n^2 columns.
__global__ void stripe_doubles(tiled::Tables t,int n,int start,int width,
                               int offset,int rows,const double* d,double* out) {
  const int a=blockIdx.y, first=32*blockIdx.z;
  if (a>=start+first+32) return;
  const int lane=threadIdx.x, r0=blockIdx.x*32, b=start+first+lane;
  const int i=a%n,j=a/n;
  __shared__ double tile[32][33];
  for (int u=threadIdx.y;u<32;u+=blockDim.y) {
    double value=0.;
    if (r0+u<rows && a<=b && b<start+width) {
      const int r=offset+r0+u;
      value=ordered_dot(t,r,i,j,d+first+lane,width);
      if (j==b%n) value-=d[size_t(r)*width+(b/n*n+i-start)];
    }
    tile[u][lane]=value;
  }
  __syncthreads();
  for (int u=threadIdx.y;u<32 && first+u<width;u+=blockDim.y) {
    const int col=start+first+u;
    if (r0+lane<rows && a<=col) {
      const int pair=triangular_pairs(col)-triangular_pairs(start)+a;
      out[size_t(pair)*rows+r0+lane]=tile[lane][u];
    }
  }
}

void require_finite(const double* x,size_t count) {
  for (size_t i=0;i<count;++i)
    if (!std::isfinite(x[i])) throw runtime_error("Nonfinite GUGA RDM result");
}

int rdm_rows(size_t room,size_t fixed,size_t per,int rows,int cap=65536) {
  const size_t count=room>fixed ? std::min<size_t>((room-fixed)/per,std::min(rows,cap)) : 0;
  if (count<size_t(std::min(rows,128))) throw CapacityError("Insufficient memory for GUGA RDM rows");
  return count==size_t(rows) ? rows : int(count/128*128);
}

// Try the standard preparation precision only on repeated, full row tiles.
// Every shape starts with an independent FP64 comparison and timing. Keep
// the running sum separate from the tentative product so a failed device
// call cannot invalidate contributions from already completed row slabs.
struct StripeProducts {
  cublasHandle_t handle;
  int tile,moduli=0;
  size_t native=0,peak=0;
  Buffer<> part;
  std::unique_ptr<ozaki::Route> route;
  vector<uint8_t> eligible;
  ozaki::Stats stats;
  bool fallback=false;

  StripeProducts(cublasHandle_t h,int k,int rows,int p,int bw,int panels,size_t spare)
      : handle(h),tile(k),eligible(p,0) {
#ifdef BAGEL_GEMMUL8
    if (!Caspt2Device::ozaki() || rows/k<2 || k<512) return;
    size_t largest=0;
    for (int l=0;l<p;l+=bw) {
      const int m=triangular_pairs(std::min(p,l+bw))-triangular_pairs(l);
      const int n=(p-l)*panels;
      const size_t size=size_t(m)*n;
      if (std::min(m,n)>=128 && size<=INT_MAX && double(size)*k>=ozaki::Route::default_min_work)
        largest=std::max(largest,size);
    }
    if (!largest || largest*sizeof(double)>=spare) return;
    moduli=Caspt2Device::moduli();
    try {
      part.resize(largest);
      peak=largest*sizeof(double);
      route.reset(new ozaki::Route(1,spare-peak,moduli));
      std::fill(eligible.begin(),eligible.end(),1);
    } catch (const std::exception&) {
      cudaGetLastError();
      fallback=true;
    }
#endif
  }

  void add(int band,int m,int n,int k,const double* a,const double* b,double* c,bool sum) {
    const double one=1.,beta=sum ? 1. : 0.;
    const size_t size=size_t(m)*n;
    if (route && k==tile && eligible[band] && size<=part.count) {
      try {
        // Do not reuse a packed operand across row tiles at the same address.
        route->gemm(handle,CUBLAS_OP_T,m,n,k,a,b,sum ? part.p : c);
        peak=part.count*sizeof(double)+route->bytes();
      } catch (const std::exception&) {
        cudaGetLastError();
        route.reset();
        fallback=true;
      }
      if (route) {
        eligible[band]=route->stats.ozaki_calls!=stats.ozaki_calls;
        stats=route->stats;
        if (sum) check(cublasDaxpy(handle,int(size),&one,part.p,1,c,1));
        return;
      }
    }
    check(cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&one,a,k,b,k,&beta,c,m));
    ++native;
  }
};

} // namespace

struct TableFreeRdm::Storage {
  int n,p,states,rows;
  size_t limit,live=0;
  Blas blas;
  std::unique_ptr<tiled::Graph> graph;
  Buffer<> roots;

  Storage(int orbitals,int electrons,int count,size_t m,const double* c,size_t cap)
    : n(orbitals),states(count),limit(cap) {
    if (!c || n<2 || n>16 || count<1 || m<size_t(count) || m>size_t(INT_MAX/count))
      throw std::invalid_argument("Invalid GUGA RDM dimensions");
    p=n*n;
    rows=int(m);
    check(cudaSetDevice(Caspt2Device::current()));
    check(cublasCreate(&blas.h));
    const tiled::Paths paths(n,electrons);
    if (paths.csf.size()!=m) throw std::invalid_argument("Unexpected GUGA RDM root length");
    const size_t bytes=tiled::Graph::bytes(n,paths)+sizeof(double)*m*states;
    if (bytes>room_bytes()) throw CapacityError("Insufficient memory for GUGA RDM graph and roots");
    graph.reset(new tiled::Graph(n,paths));
    roots.upload(c,m*states);
    live=bytes;
  }

  size_t room_bytes() const {
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    return MemoryBudget{avail,total}.remaining(.8,live,limit);
  }

  const double* root(int state) const {
    if (state<0 || state>=states) throw std::out_of_range("Invalid GUGA RDM root");
    return roots.p+size_t(rows)*state;
  }

  void ordered(const double* x,int off,int k,double* d) const {
    tiled::walk<tiled::Action::ordered><<<dim3((k+127)/128,graph->p),128>>>(graph->t,n,off,k,x,d);
    check(cudaGetLastError());
  }

  // Keep W (one CI column) but never keep all E_ij C on the device.
  void weighted(int state,const double* fock,int tile,double* d,double* w) const {
    const double one=1.,zero=0.;
    for (int off=0;off<rows;off+=tile) {
      const int k=std::min(rows-off,tile);
      ordered(root(state),off,k,d);
      check(cublasDgemv(blas.h,CUBLAS_OP_N,k,p,&one,d,k,fock,1,&zero,w+off,1));
    }
  }
};

TableFreeRdm::TableFreeRdm(int n,int electrons,int states,size_t rows,const double* c,size_t limit)
  : storage_(new Storage(n,electrons,states,rows,c,limit)) {}
TableFreeRdm::~TableFreeRdm() = default;

void TableFreeRdm::update(const double* c) {
  if (!c) throw std::invalid_argument("Missing rotated GUGA RDM roots");
  auto& s=*storage_;
  s.roots.upload(c,s.roots.count);
}

void TableFreeRdm::fock_projection(const double* fock,double* out) {
  if (!fock || !out) throw std::invalid_argument("Missing GUGA Fock projection data");
  const auto& s=*storage_;
  const int p=s.p,r=s.rows,ns=s.states;
  const int tile=rdm_rows(s.room_bytes()/8,p+r+size_t(ns)*ns,p,r);
  Buffer<> f,weighted(r),d(size_t(p)*tile),proj(size_t(ns)*ns);
  f.upload(fock,p);
  const double one=1.,zero=0.;
  for (int state=0;state<ns;++state) {
    s.weighted(state,f.p,tile,d.p,weighted.p);
    check(cublasDgemv(s.blas.h,CUBLAS_OP_T,r,ns,&one,s.roots.p,r,weighted.p,1,
                      &zero,proj.p+size_t(state)*ns,1));
  }
  proj.download(out,proj.count);
  require_finite(out,proj.count);
  for (int i=0;i<ns;++i)
    for (int j=0;j<i;++j) out[i+ns*j]=out[j+ns*i];
}

void TableFreeRdm::lower(int bra,int ket,double* one,double* two) {
  if (!one || !two) throw std::invalid_argument("Missing GUGA lower density outputs");
  const auto& s=*storage_;
  const int n=s.n,p=s.p;
  const double *cb=s.root(bra),*ck=s.root(ket);
  const int tile=rdm_rows(s.room_bytes()/8,p+p*p,(bra==ket ? 1 : 2)*p,s.rows);
  Buffer<> db(size_t(p)*tile),other(bra==ket ? 0 : size_t(p)*tile),d1(p),gram(p*p);
  double* dk=bra==ket ? db.p : other.p;
  const double alpha=1.;
  for (int off=0;off<s.rows;off+=tile) {
    const int k=std::min(s.rows-off,tile);
    const double beta=off ? 1. : 0.;
    s.ordered(cb,off,k,db.p);
    if (bra!=ket) s.ordered(ck,off,k,dk);
    check(cublasDgemv(s.blas.h,CUBLAS_OP_T,k,p,&alpha,dk,k,cb+off,1,&beta,d1.p,1));
    check(cublasDgemm(s.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,p,p,k,&alpha,db.p,k,dk,k,&beta,gram.p,p));
  }
  vector<double> g(p*p);
  d1.download(one,p);
  gram.download(g.data(),g.size());
  require_finite(one,p);
  for (int l=0;l<n;++l) for (int k=0;k<n;++k)
    for (int j=0;j<n;++j) for (int i=0;i<n;++i)
      two[i+n*j+p*(k+n*l)]=g[j+n*i+p*(k+n*l)]-(j==k ? one[i+n*l] : 0.);
  require_finite(two,p*p);
}

size_t TableFreeRdm::higher(int bra,const vector<int>& kets,const vector<uint8_t>& need4,
                            const double* fock,int bw,vector<vector<double>>& grams) {
  const auto& s=*storage_;
  const int n=s.n,p=s.p,rows=s.rows;
  if (!fock || kets.empty() || kets.size()!=need4.size() || kets.size()>size_t(s.states) ||
      bw<1 || bw>p || grams.size()!=size_t((p+bw-1)/bw))
    throw std::invalid_argument("Invalid GUGA RDM Gram request");
  const double* cb=s.root(bra);
  int panels=0;
  for (size_t i=0;i<kets.size();++i) {
    s.root(kets[i]);
    if (need4[i]!=(bra==kets[i]) && !(kets.size()==1 && need4[i]==1))
      throw std::invalid_argument("Transition GUGA RDM4F requires a single ket");
    panels+=1+need4[i];
  }
  if (panels>65535/p) throw std::invalid_argument("Too many GUGA RDM panels");
  const int cols=p*panels;
  size_t count=0;
  for (int l=0;l<p;l+=bw) {
    const int u=std::min(l+bw,p);
    const size_t size=size_t(triangular_pairs(u))*(u-l)*panels;
    if (grams[l/bw].size()!=size) throw std::invalid_argument("Invalid GUGA RDM Gram size");
    count+=size;
  }

  // Budget the entire stage including graph, roots, weighted vector, output
  // and RHS packing. Widen the random-gather stripe while the row tile fits.
  const size_t room=s.room_bytes()/8,fixed=count+rows+p;
  const int h=triangular_pairs(p);
  auto double_cols=[&](int width) { return h-triangular_pairs(p-width); };
  const int tile=rdm_rows(room,fixed+size_t(rows)*n,2*cols+double_cols(n),rows,8192);
  int stripe=n;
  while (stripe<p && fixed+size_t(rows)*(stripe+n)+size_t(tile)*(2*cols+double_cols(stripe+n))<=room)
    stripe+=n;
  const size_t words=fixed+size_t(rows)*stripe+size_t(tile)*(2*cols+double_cols(stripe));
  const auto begin=Clock::now();
  const size_t h2d=device_traffic().h2d,d2h=device_traffic().d2h;
  Buffer<> f,w(rows),d(size_t(rows)*stripe),b(size_t(tile)*double_cols(stripe)),
           input(size_t(tile)*cols),packed(size_t(tile)*cols),out(count);
  f.upload(fock,p);
  StripeProducts products(s.blas.h,tile,rows,p,bw,panels,(room-words)*sizeof(double));
  if (std::find(need4.begin(),need4.end(),1)!=need4.end())
    s.weighted(kets.size()==1 ? kets.front() : bra,f.p,tile,input.p,w.p);
  const double one=1.,minus=-1.;
  for (int start=0;start<p;start+=stripe) {
    const int stop=std::min(p,start+stripe),width=stop-start;
    bra_stripe<<<dim3((rows+127)/128,width),128>>>(s.graph->t,n,rows,start,width,cb,d.p);
    check(cudaGetLastError());
    size_t used=0;
    for (int off=0;off<rows;off+=tile) {
      const int k=std::min(tile,rows-off);
      stripe_doubles<<<dim3((k+31)/32,stop,(width+31)/32),dim3(32,8)>>>(
          s.graph->t,n,start,width,off,k,d.p,b.p);
      check(cudaGetLastError());
      double* panel=input.p;
      for (size_t j=0;j<kets.size();++j) {
        s.ordered(s.root(kets[j]),off,k,panel);
        if (need4[j]) {
          double* weighted=panel+size_t(p)*k;
          s.ordered(w.p,off,k,weighted);
          check(cublasDgemm(s.blas.h,CUBLAS_OP_N,CUBLAS_OP_T,k*n,n,n,&minus,
                            panel,k*n,f.p,n,&one,weighted,k*n));
          panel=weighted;
        }
        panel+=size_t(p)*k;
      }
      pack_caspt2_rhs<<<dim3((k+255)/256,cols),256>>>(n,bw,panels,k,k,input.p,nullptr,packed.p);
      check(cudaGetLastError());

      // The original prefix layout admits floor(b/bw)<=floor(c/bw).
      // Group instead by b and multiply one consecutive slice of B against
      // all matching c columns. This covers exactly the same padded triples.
      used=0;
      for (int lo=start;lo<stop;) {
        const int c0=lo/bw*bw, hi=std::min(stop,c0+bw);
        const int m=triangular_pairs(hi)-triangular_pairs(lo),nrhs=(p-c0)*panels;
        const int pos=triangular_pairs(lo)-triangular_pairs(start);
        products.add(lo,m,nrhs,k,b.p+size_t(pos)*k,packed.p+size_t(c0)*panels*k,out.p+used,off!=0);
        used+=size_t(m)*nrhs;
        lo=hi;
      }
    }
    vector<double> result(used);
    out.download(result.data(),used);
    require_finite(result.data(),used);
    // Reassemble the old Gram layout once after all rows have contributed.
    size_t pos=0;
    for (int lo=start;lo<stop;) {
      const int first=lo/bw*bw,hi=std::min(stop,first+bw);
      const int m=triangular_pairs(hi)-triangular_pairs(lo);
      for (int c=first;c<p;c+=bw) {
        const int end=std::min(c+bw,p),ld=triangular_pairs(end);
        double* dst=grams[c/bw].data()+triangular_pairs(lo);
        for (int j=0;j<(end-c)*panels;++j) {
          std::copy_n(result.data()+pos,m,dst+size_t(j)*ld);
          pos+=m;
        }
      }
      lo=hi;
    }
    const double elapsed=std::chrono::duration<double>(Clock::now()-begin).count();
    std::printf("CASPT2_TABLE_FREE_RDM bra=%d columns=%d/%d tile=%d bytes=%zu elapsed=%.6f "
                "moduli=%d workspace=%zu ozaki=%zu fp64=%zu probes=%zu rejected=%zu "
                "error=%.12e first_ratio=%.6f fallback=%d\n",
                bra,stop,p,tile,s.live+8*words+products.peak,elapsed,products.moduli,products.peak,
                products.stats.ozaki_calls,products.native+products.stats.fp64_calls,
                products.stats.ozaki_probes,products.stats.ozaki_rejected,
                products.stats.ozaki_error,products.stats.ozaki_ratio,int(products.fallback));
    std::fflush(stdout);
  }
  const double seconds=std::chrono::duration<double>(Clock::now()-begin).count();
  std::printf("CASPT2_GPU_RDM bra=%d kets=%zu rows=%d panels=%d backend=cuda tile=%d bytes=%zu "
              "h2d=%zu d2h=%zu checked=0 failed=0 abs_fallback=0 max_abs=0 max_rel=0 "
              "seconds=%.6f reason=none resident=0 reused=0 streamed=1 sliced_csr=0 table_free=1 stripe=%d\n",
              bra,kets.size(),rows,panels,tile,s.live+8*words+products.peak,device_traffic().h2d-h2d,
              device_traffic().d2h-d2h,seconds,stripe);
  return size_t((rows+tile-1)/tile)*((p+stripe-1)/stripe);
}

} }

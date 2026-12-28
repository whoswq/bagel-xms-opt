// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/integral/cuda/df_gradient.h>
#include <src/integral/cuda/rys.cuh>
#include <src/integral/cuda/high_rys.cuh>
#include <cmath>
#include <map>

namespace bagel { namespace gpu {
namespace {

// Raising B uses (x-B) = (x-A) + (A-B), so only one extra column
// of joint moments is needed. Differentiate before spherical projection.
template<class Axis>
struct GradientAxis {
  const Axis& m;
  double exponent, ab;
  bool active, second;
  __device__ __forceinline__ double operator()(int i, int j, int k) const {
    if (!active) return m(i,j,k);
    const double raised = m(i+1,j,k) + (second ? ab*m(i,j,k) : 0.);
    const double lower = second ? (j ? j*m(i,j-1,k) : 0.) : (i ? i*m(i-1,j,k) : 0.);
    return 2.*exponent*raised - lower;
  }
};

struct Batch {
  const Shell *ao, *aux;
  const Primitive *ap, *cp;
  const Pair* pairs;
  const double* density;
  double* partial;
  int np, nc, naux, nt;
};

// Lanes traverse similar auxiliary contractions. Each thread produces
// a single Cartesian component and consumes it for both targets.
template<int A, int B, int C>
__global__ void derivative(Batch g) {
  const int job = blockIdx.x*blockDim.x+threadIdx.x;
  const int jobs = g.np*g.nc;
  if (job >= jobs) return;
  constexpr int na=2*A+1, nb=2*B+1, ns=2*C+1;
  constexpr int rank=(A+B+C+1)/2+1;
  const int ip=job/g.nc;
  const Pair pair=g.pairs[ip];
  const Shell a=g.ao[pair.a], b=g.ao[pair.b], c=g.aux[job%g.nc];
  const bool second=blockIdx.y>=3;
  const int axis=blockIdx.y%3;
  double sums[na*nb*ns]={};
  double r2=0.;
  for (int d=0; d<3; ++d) r2+=sq(a.xyz[d]-b.xyz[d]);
  // GradBatch(shell,0.) does not screen primitive pairs.
  for (int ia=a.first; ia<a.first+a.count; ++ia)
    for (int ib=b.first; ib<b.first+b.count; ++ib) {
      const Primitive pa=g.ap[ia], pb=g.ap[ib];
      const double p=pa.exponent+pb.exponent;
      const double e=exp(-r2*(pa.exponent*pb.exponent/p));
      const double alpha=second ? pb.exponent : pa.exponent;
      double center[3], dist=0.;
      for (int d=0; d<3; ++d) {
        center[d]=(pa.exponent*a.xyz[d]+pb.exponent*b.xyz[d])/p;
        dist+=sq(center[d]-c.xyz[d]);
      }
      for (int ic=c.first; ic<c.first+c.count; ++ic) {
        const Primitive pc=g.cp[ic];
        const double q=pc.exponent, t=p*q/(p+q)*dist;
        const double pref=2*pi*pi*sqrt(pi)*e/(p*q*sqrt(p+q))*pa.weight*pb.weight*pc.weight;
#pragma unroll 1
        for (int r=0; r<rank; ++r) {
          double u,w;
          Roots<rank>::get(t,r,u,w);
          const double h=u/(p+q);
          using Axis=Moments<A+1,B,C>;
          Axis v[3];
#pragma unroll
          for (int d=0; d<3; ++d) {
            const double delta=(c.xyz[d]-center[d])*h;
            v[d].build(center[d]-a.xyz[d]+q*delta,-p*delta,a.xyz[d]-b.xyz[d],
                       (1.-q*h)/(2*p),(1.-p*h)/(2*q),0.5*h);
          }
          using D=GradientAxis<Axis>;
          Contract<A,B,C>::template add<false>(
              D{v[0],alpha,a.xyz[0]-b.xyz[0],axis==0,second},
              D{v[1],alpha,a.xyz[1]-b.xyz[1],axis==1,second},
              D{v[2],alpha,a.xyz[2]-b.xyz[2],axis==2,second},pref*w,sums,0);
        }
      }
    }
  for (int t=0; t<g.nt; ++t) {
    const double* q=g.density+((t*g.np+ip)*na*nb)*g.naux+c.offset;
    double dot=0.;
#pragma unroll
    for (int ij=0; ij<na*nb; ++ij)
#pragma unroll
      for (int k=0; k<ns; ++k)
        dot+=sums[ij*ns+k]*q[ij*g.naux+k];
    g.partial[(t*6+blockIdx.y)*jobs+job]=dot;
  }
}

// Reduce each pair and auxiliary shell independently. Translational
// invariance gives the auxiliary contribution without a third derivative.
__global__ void reduce(const double* partial, int np, int nc, double* result) {
  const int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if (idx>=2*np+nc) return;
  const int jobs=np*nc;
  const double* a=partial+(blockIdx.y*6+blockIdx.z)*jobs;
  const double* b=a+3*jobs;
  double s=0.;
  if (idx<2*np) {
    const double* v=(idx<np?a:b)+(idx%np)*nc;
    for (int c=0; c<nc; ++c) s+=v[c];
  } else {
    for (int j=idx-2*np; j<jobs; j+=nc) s-=a[j]+b[j];
  }
  result[(blockIdx.y*3+blockIdx.z)*(2*np+nc)+idx]=s;
}

void launch(int key, Batch g, double* result, cudaStream_t stream) {
  const dim3 grid((g.np*g.nc+63)/64,6);
  switch (key) {
#define LAUNCH(A,B,C) \
    case 100*A+10*B+C: \
      derivative<A,B,C><<<grid,64,0,stream>>>(g); \
      break;
    DISPATCH_DERIVATIVE
#undef LAUNCH
    default:
      high_rys::launch<true>(key,g.ao,g.ap,g.pairs,g.aux,g.cp,g.nc,size_t(g.np)*g.nc,
                             g.partial,0,g.naux,0,false,g.density,g.nt,stream);
  }
  check(cudaGetLastError());
  const dim3 sums((2*g.np+g.nc+127)/128,g.nt,3);
  reduce<<<sums,128,0,stream>>>(g.partial,g.np,g.nc,result);
  check(cudaGetLastError());
}

struct Column {
  int l, first, count;
};

struct Panel {
  const Pair* pairs = nullptr;
  int np = 0;
  double* data = nullptr;
  cudaEvent_t done = nullptr;

  void init(size_t words) {
    check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    check(cudaMallocHost(&data,words*sizeof(double)));
  }
  ~Panel() {
    if (done) cudaEventDestroy(done);
    if (data) cudaFreeHost(data);
  }

  void collect(const GradientBasis& ao, const vector<int>& atom, const vector<Column>& cols,
               int natom, int nt, vector<double>& sum) {
    if (!np) return;
    check(cudaEventSynchronize(done));
    const double* p=data;
    for (const Column& col : cols)
      for (int t=0; t<nt; ++t)
        for (int d=0; d<3; ++d) {
          auto add=[&](int i) { sum[3*(t*natom+i)+d]+=*p++; };
          for (int j=0; j<np; ++j) add(ao.atom[pairs[j].a]);
          for (int j=0; j<np; ++j) add(ao.atom[pairs[j].b]);
          for (int c=0; c<col.count; ++c) add(atom[col.first+c]);
        }
    np=0;
  }
};

bool valid(const GradientBasis& basis, int lmax, int natom) {
  if (basis.n<=0 || basis.shells.size()!=basis.atom.size()) return false;
  int offset=0;
  for (size_t i=0; i<basis.shells.size(); ++i) {
    const Shell& s=basis.shells[i];
    if (s.l<0 || s.l>lmax || s.count<1 || s.first<0 || s.offset!=offset ||
        size_t(s.first)+s.count>basis.primitives.size() || basis.atom[i]<0 || basis.atom[i]>=natom)
      return false;
    offset+=2*s.l+1;
  }
  return offset==basis.n;
}

} // namespace

bool df_gradient(const GradientBasis& ao, const GradientBasis& aux, int natom,
                 const vector<const double*>& density, size_t budget,
                 int threads, vector<double>& out, GradientStats& stats) {
  const int nt=density.size();
  if (nt<1 || nt>2 || natom<=0 || threads<1 ||
      !valid(ao,primary_lmax,natom) || !valid(aux,auxiliary_lmax,natom)) return false;
  for (const auto* q : density) if (!q) return false;
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  budget=std::min({budget,free/2,size_t(256)<<20});
  const size_t meta=(ao.primitives.size()+aux.primitives.size())*sizeof(Primitive)
                   +(ao.shells.size()+aux.shells.size())*sizeof(Shell);
  if (budget<=meta) return false;
  vector<Shell> shells;
  vector<int> atom;
  vector<Column> cols;
  int largest=0;
  for (int l=0; l<=auxiliary_lmax; ++l) {
    vector<int> order;
    for (int i=0; i<int(aux.shells.size()); ++i)
      if (aux.shells[i].l==l) order.push_back(i);
    if (order.empty()) continue;
    std::stable_sort(order.begin(),order.end(),[&](int i,int j) {
      return aux.shells[i].count<aux.shells[j].count;
    });
    cols.push_back({l,int(shells.size()),int(order.size())});
    largest=std::max(largest,int(order.size()));
    for (int i : order) {
      shells.push_back(aux.shells[i]);
      atom.push_back(aux.atom[i]);
    }
  }
  std::map<int,vector<Pair>> groups;
  for (int j=0; j<int(ao.shells.size()); ++j)
    for (int i=0; i<=j; ++i) {
      const int a=ao.shells[i].l, b=ao.shells[j].l;
      if (a>b) groups[10*a+b].push_back({i,j});
      else groups[10*b+a].push_back({j,i});
    }
  // One device workspace is reused on the same stream. Only the host
  // buffers are doubled. Pack the next panel while the last one runs.
  const size_t fixed=3*nt*shells.size();
  const size_t limit=(budget-meta)/sizeof(double);
  if (limit<=fixed) return false;
  size_t staging=0, work=0;
  static_assert(sizeof(Pair)==sizeof(double), "one word per shell pair");
  std::map<int,size_t> widths;
  for (auto& group : groups) {
    const int key=group.first;
    const size_t stride=size_t(nt)*(2*(key/10)+1)*(2*(key%10)+1)*aux.n;
    const size_t temp=6*nt*(largest+cols.size());
    const size_t n=std::min(group.second.size(),(limit-fixed)/(stride+temp+1));
    if (!n) return false;
    widths[key]=n;
    staging=std::max({staging,n*stride,fixed+6*nt*n*cols.size()});
    work=std::max(work,fixed+n*(stride+temp+1));
    auto cost=[&](Pair p) { return ao.shells[p.a].count*ao.shells[p.b].count; };
    std::stable_sort(group.second.begin(),group.second.end(),[&](Pair i,Pair j) { return cost(i)<cost(j); });
  }
  stats.peak=meta+work*sizeof(double);
  if (stats.peak>budget) return false;
  stats.pinned=2*staging*sizeof(double);
  stats.h2d=meta;
  DeviceBasis dev;
  dev.init(ao);
  Buffer<Shell> cs;
  cs.upload(shells);
  Buffer<Primitive> cp;
  cp.upload(aux.primitives);
  Buffer<> scratch(work);
  vector<double> sum(size_t(3)*nt*natom,0.);
  Panel slots[2];
  for (Panel& slot : slots) slot.init(staging);
  const cudaStream_t stream=cudaStreamPerThread;
  try {
    for (const auto& group : groups) {
      const int key=group.first, na=2*(key/10)+1, nb=2*(key%10)+1;
      const auto& list=group.second;
      const size_t width=widths.at(key);
      for (size_t begin=0; begin<list.size(); begin+=width) {
        Panel& slot=slots[stats.panels++%2];
        slot.collect(ao,atom,cols,natom,nt,sum);
        const int np=std::min(width,list.size()-begin);
        slot.pairs=list.data()+begin;
        slot.np=np;
        const size_t nq=aux.n;
        const size_t words=nt*np*na*nb*nq;
        // Pack both AO orders exactly once. A diagonal shell already
        // contains both triangles, including every component on the diagonal.
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#endif
        for (int row=0; row<nt*np; ++row) {
          const Pair pair=slot.pairs[row%np];
          const double* src=density[row/np];
          const double scale=pair.a==pair.b ? 0.5 : 1.;
          for (int j=0; j<nb; ++j)
            for (int i=0; i<na; ++i) {
              const size_t mu=ao.shells[pair.a].offset+i, nu=ao.shells[pair.b].offset+j;
              const double* x=src+nq*(mu+ao.n*nu);
              const double* y=src+nq*(nu+ao.n*mu);
              double* z=slot.data+nq*((row*nb+j)*na+i);
              for (size_t k=0; k<nq; ++k) z[k]=scale*(x[k]+y[k]);
            }
        }
        auto* pairs=reinterpret_cast<Pair*>(scratch.p+words);
        check(cudaMemcpyAsync(pairs,slot.pairs,np*sizeof(Pair),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(scratch.p,slot.data,words*sizeof(double),cudaMemcpyHostToDevice,stream));
        stats.h2d+=np*sizeof(Pair)+words*sizeof(double);
        double* partial=scratch.p+words+np;
        double* result=partial+6*nt*np*largest;
        size_t count=0;
        for (const Column& col : cols) {
          Batch g{dev.shells.p,cs.p+col.first,dev.prim.p,cp.p,pairs,scratch.p,partial,np,col.count,aux.n,nt};
          launch(10*key+col.l,g,result+count,stream);
          count+=3*nt*(2*np+col.count);
        }
        check(cudaMemcpyAsync(slot.data,result,count*sizeof(double),cudaMemcpyDeviceToHost,stream));
        stats.d2h+=count*sizeof(double);
        check(cudaEventRecord(slot.done,stream));
      }
    }
    for (Panel& slot : slots) slot.collect(ao,atom,cols,natom,nt,sum);
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
  if (!std::all_of(sum.begin(),sum.end(),[](double x) { return std::isfinite(x); })) return false;
  out.swap(sum);
  return true;
}

} } // bagel::gpu

// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/residual.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/ozaki.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>

namespace bagel { namespace gpu { namespace a1 {
struct Data : Dimensions, Factors<const double*> {
  size_t available;
};
struct Vectors {
  double *arbs, *arbi, *airj, *risj, *airs, *arst, *rist;
};
} } }

#include <src/smith/caspt2/cuda/schur.cuh>
#include <src/smith/caspt2/cuda/pairs.cuh>
#include <src/smith/caspt2/cuda/triples.cuh>

namespace bagel { namespace gpu { namespace a1 {
namespace {
constexpr int threads = 256;
inline int blocks(int n) { return 1+(n-1)/threads; }

struct Sector {
  int offset, count, rank, outer, middle;
};

template<int S>
__global__ void initialize(Data d, Sector sector, Caspt2Space::Slot slot, double* diag) {
  const int k = blockIdx.x*threads+threadIdx.x;
  if (k>=sector.count) return;
  const int r=sector.rank, p=k/r, c=d.nc, v=d.nv;
  const double* ec=d.eig_c;
  const double* ev=d.eig_v;
  // Retain the summation orders of both DenominatorView (preconditioner)
  // and the CPU A1 operator, including cancellation against e0.
  double u=0., w=0.;
  if (S==0) {
    u=ev[p/v]+ev[p%v]-d.e0;
    w=ev[p/v]-d.e0+ev[p%v];
  } else if (S==1) {
    u=ev[p/(v*c)]-ec[p/v%c]+ev[p%v]-d.e0;
    w=ev[p/(v*c)]-d.e0-ec[p/v%c]+ev[p%v];
  } else if (S==2) {
    u=-ec[p/(c*v)]+ev[p/c%v]-ec[p%c]-d.e0;
    w=-ec[p/(c*v)]-d.e0+ev[p/c%v]-ec[p%c];
  } else if (S==3) {
    u=-ec[p/c]-ec[p%c]-d.e0;
    w=-ec[p/c]-d.e0-ec[p%c];
  } else if (S==4) {
    u=ev[p/c]-ec[p%c]-d.e0;
    w=ev[p/c]-d.e0-ec[p%c];
  } else if (S==5) {
    u=w=ev[p]-d.e0;
  } else {
    u=w=-ec[p]-d.e0;
  }
  const int i=sector.offset+k;
  const double phi=d.phi[S][k%r], den=u+phi;
  diag[i]=w+phi;
  slot.denom[i]=den;
  slot.next[i]=slot.grad[i]*(-1./(__dmul_rn(den,den)+d.shift2));
}

__global__ void normalize(int n, const double* x, double scale, const double* diag,
                          double* c, double* dx, double* yr) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i>=n) return;
  c[i]=x[i]*scale;
  dx[i]=diag[i]*c[i];
  yr[i]=0.;
}

template<bool Mixed>
__global__ void assemble(Sector s, double shift2, const double* diag, const double* c,
                         const double* y, double* sigma) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=s.count) return;
  const int i=s.offset+k;
  double v=y[i];
  if (Mixed) {
    const int a=k/s.rank%s.outer, b=k/(s.rank*s.outer*s.middle);
    const int swap=i+(a-b)*s.rank*(s.outer*s.middle-1);
    v=(2./3.)*v+(1./3.)*y[swap];
  }
  sigma[i]=(__dmul_rn(diag[i],diag[i])+shift2)*c[i]+v;
}

// Convert directly between the RMA block order and the square Schur
// workspace. The eliminated source remains in physical order on device.
template<bool Recover>
__global__ void boundary(Data d, const AibjTile* tiles, double* bd, double* h,
                         const double* m, int* bad, double scale) {
  const auto t=tiles[blockIdx.x];
  const int c=d.nc, v=d.nv, cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    const int ia=pos%cv, jb=pos/cv;
    const double D=d.eig_v[jb/c]-d.eig_c[jb%c]+d.eig_v[ia/c]-d.eig_c[ia%c];
    const double den=D*(D+d.e0loc)+d.shift2;
    double& value=bd[t.physical+k];
    if (Recover) {
      const double u=.25*((h[pos]+d.F_ca[ia]*m[jb])+(h[jb+cv*ia]+d.F_ca[jb]*m[ia]));
      value=-(value+u)/den;
      if (!isfinite(value)) atomicExch(bad,1);
    } else {
      // Each adjoint scales the same external source. Keep its scaled
      // copy in device tile order until back substitution, and leave
      // the original host tensor untouched for the other targets.
      if (scale!=1.) value*=scale;
      h[pos]=-(D/den)*value;
    }
  }
}

// Fold the factor 1/2 of the adjoint into the virtual exchange.
__global__ void exchange_rhs(int n, int c, int v, double* h) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i>=n) return;
  const int a=i/c%v, b=i/(c*c*v);
  if (a>b) return;
  const int j=i+(a-b)*c*(c*v-1);
  const double x=h[i], y=h[j];
  h[i]=4.*x-2.*y;
  if (a!=b) h[j]=4.*y-2.*x;
}

__global__ void add_rhs(Sector s, const double* y, double* grad) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=s.count) return;
  const int i=s.offset+k, a=k/s.rank%s.outer, b=k/(s.rank*s.outer*s.middle);
  const int j=i+(a-b)*s.rank*(s.outer*s.middle-1);
  grad[i]+=(2./3.)*y[i]+(1./3.)*y[j];
}

struct Event {
  cudaEvent_t event{};
  ~Event() { if (event) cudaEventDestroy(event); }
};
} // namespace

struct Residual::Storage {
  Data d{};
  Caspt2Space& space;
  Blas blas;
  Event begin, end;
  Sector sector[7];
  int n;
  Buffer<> mem, bd;
  double bd_scale=1.;
  Buffer<AibjTile> tiles;
  Buffer<int> bad;
  size_t remaining;
  std::unique_ptr<ozaki::Route> products;
  Caspt2Space::Slot front{};
  dim3 tile_grid() const {
    return dim3(tiles.count,std::min<size_t>(256,1+bd.count/tiles.count/threads));
  }
  double *diag, *dx, *yr, *work;
  Vectors views(double* p) const {
    return {p, p+sector[1].offset, p+sector[2].offset, p+sector[3].offset,
            p+sector[4].offset, p+sector[5].offset, p+sector[6].offset};
  }

  Storage(Dimensions dims, const Host& src, size_t rows, size_t limit, Caspt2Space& owner, bool profile)
      : space(owner) {
    static_cast<Dimensions&>(d)=dims;
    const size_t c=d.nc, v=d.nv, a=d.na;
    if (!rows || rows>INT_MAX || !c || !v || !a || c*v>INT_MAX || a*a*a>INT_MAX)
      throw runtime_error("unsupported_dimensions");
    n=int(rows);
    size_t off=0;
    auto append=[&](int i, int r, size_t first, size_t second=1, size_t last=1) {
      if (r<=0 || first*second*last>(rows-off)/r) throw runtime_error("sector_dimensions");
      const int count=int(r*first*second*last);
      sector[i]={int(off),count,r,int(first),int(second)};
      off+=count;
    };
    append(0,d.rxx,v,v);
    append(1,d.rx,v,c,v);
    append(2,d.rh,c,v,c);
    append(3,d.rhh,c,c);
    append(4,d.rxh,c,v);
    append(5,d.rxxh,v);
    append(6,d.rxhh,c);
    if (off!=rows) throw runtime_error("sector_dimensions");

    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,cudaStreamPerThread));
    size_t available,total;
    check(cudaMemGetInfo(&available,&total));
    if (limit && limit<=space.bytes()) throw runtime_error("budget");
    const size_t budget=MemoryBudget{available,total}.available(0.8,limit ? limit-space.bytes() : 0)/sizeof(double);
    // All factors share one allocation and one upload. Bounds are checked
    // against the host matrices before their addresses enter a GEMM.
    vector<double> values;
    auto bind=[&](bool upload) {
      size_t pos=0;
      auto take=[&](const vector<double>* f, size_t count) -> const double* {
        if (count>INT_MAX || !f || f->size()!=count) throw runtime_error("factor_dimensions");
        if (!upload) {
          if (count>budget-values.size()) throw runtime_error("budget");
          values.insert(values.end(),f->begin(),f->end());
          return nullptr;
        }
        auto ptr=mem.p+pos;
        pos+=count;
        return ptr;
      };
      d.eig_c=take(src.eig_c,c);
      d.eig_v=take(src.eig_v,v);
      d.F_cx=take(src.F_cx,c*a);
      d.F_ca=take(src.F_ca,c*v);
      d.F_xa=take(src.F_xa,a*v);
      d.M_cx_arbi=take(src.M_cx_arbi,c*d.rx);
      d.M_xa_airj=take(src.M_xa_airj,v*d.rh);
      d.v_airs_aibj=take(src.v_airs_aibj,d.rxh);
      d.K_arbs_arbi=take(src.K_arbs_arbi,a*d.rx*d.rxx);
      d.K_arbs_arbi_sw=take(src.K_arbs_arbi_sw,a*d.rx*d.rxx);
      d.K_risj_airj=take(src.K_risj_airj,a*d.rh*d.rhh);
      d.K_risj_airj_sw=take(src.K_risj_airj_sw,a*d.rh*d.rhh);
      d.K_airs_arbi=take(src.K_airs_arbi,2*a*d.rx*d.rxh);
      d.K_airs_airj=take(src.K_airs_airj,2*a*d.rh*d.rxh);
      d.Y_xx=take(src.Y_xx,a*a*d.rxx);
      d.Y_hh=take(src.Y_hh,a*a*d.rhh);
      d.Y_xh=take(src.Y_xh,2*a*a*d.rxh);
      d.Z_xxh=take(src.Z_xxh,a*a*a*d.rxxh);
      d.Z_xhh=take(src.Z_xhh,a*a*a*d.rxhh);
      d.W_tr_xxh=take(src.W_tr_xxh,a*d.rxxh);
      d.W_arbi_arst=take(src.W_arbi_arst,size_t(d.rx)*d.rxxh);
      d.W_tr_xhh_risj=take(src.W_tr_xhh_risj,a*d.rxhh);
      d.W_airj_rist=take(src.W_airj_rist,size_t(d.rh)*d.rxhh);
      for (int i=0;i<7;++i) d.phi[i]=take(src.phi[i],sector[i].rank);
    };
    bind(false);
    const size_t fixed=values.size()+3*rows;
    if (budget<fixed) throw runtime_error("budget");
    d.available=budget-fixed;
    const size_t scratch=std::max({schur::workspace(d),pairs::workspace(d),triples::workspace(d)});
    if (scratch>d.available) throw runtime_error("budget");
    mem.resize(fixed+scratch);
    remaining=(budget-fixed-scratch)*sizeof(double);
    bind(true);
    mem.upload(values);
    diag=mem.p+values.size();
    dx=diag+rows;
    yr=dx+rows;
    work=yr+rows;
    if (profile) {
      check(cudaEventCreate(&begin.event));
      check(cudaEventCreate(&end.event));
    }
  }

  template<int S> void init(Caspt2Space::Slot slot) {
    initialize<S><<<blocks(sector[S].count),threads>>>(d,sector[S],slot,diag);
  }
};

Residual::Residual(Dimensions dims, const Host& factors, size_t rows, size_t limit,
                   Caspt2Space& space, bool profile)
    : data_(new Storage(dims,factors,rows,limit,space,profile)) {}
Residual::~Residual() = default;
size_t Residual::bytes() const {
  auto& a=*data_;
  return (a.mem.count+a.bd.count)*sizeof(double)+a.tiles.count*sizeof(AibjTile)+a.bad.count*sizeof(int)
      +(a.products ? a.products->bytes() : 0);
}
int Residual::panel_width() const { return schur::panel_width(data_->d); }

bool Residual::prepare_schur(const vector<AibjTile>& tiles, const double* source) {
  return prepare_schur(tiles,source,1.);
}

bool Residual::prepare_schur(const vector<AibjTile>& tiles, const double* source, double scale) {
  auto& a=*data_;
  if (a.products || a.bd.p || tiles.empty() || !std::isfinite(scale) || panel_width()!=a.d.nv) return false;
  const size_t cv=a.d.nc*a.d.nv;
  const size_t extra=cv*cv*sizeof(double)+tiles.size()*sizeof(AibjTile)+sizeof(int);
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  if (extra>std::min(a.remaining,MemoryBudget{avail,total}.available(0.8))) return false;
  a.tiles.upload(tiles);
  a.bad.resize(1);
  a.bd.upload(source,cv*cv);
  a.bd_scale=scale;
  a.remaining-=extra;
  return true;
}

double Residual::start(const double* grad, double min_norm) {
  auto& a=*data_;
  auto slot=a.space.incoming();
  check(cudaMemcpy(slot.grad,grad,a.n*sizeof(double),cudaMemcpyHostToDevice));
  a.front=slot; // Only columns after the first participate in restart rotation.
  if (a.bd.p) {
    const auto& d=a.d;
    const int cv=d.nc*d.nv;
    const schur::Panel full{0,d.nv};
    const double one=1.;
    double *sum=a.work, *h=a.work+2*cv;
    auto y=a.views(a.yr);
    check(cudaMemsetAsync(sum,0,cv*sizeof(double)));
    check(cudaMemsetAsync(a.yr,0,a.n*sizeof(double)));
    boundary<false><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.bd.p,h,nullptr,nullptr,a.bd_scale);
    a.bd_scale=1.;
    exchange_rhs<<<blocks(cv*cv),threads>>>(cv*cv,d.nc,d.nv,h);
    schur::adjoint(a.blas.h,d,y,full,full,h,sum);
    for (int i : {1,2})
      add_rhs<<<blocks(a.sector[i].count),threads>>>(a.sector[i],a.yr,slot.grad);
    check(cublasDger(a.blas.h,d.rxh,cv,&one,d.v_airs_aibj,1,sum,1,a.views(slot.grad).airs,d.rxh));
    double rhs_norm;
    check(cublasDnrm2(a.blas.h,a.n,slot.grad,1,&rhs_norm));
    if (!std::isfinite(rhs_norm)) throw runtime_error("nonfinite");
    if (rhs_norm<min_norm) throw runtime_error("small_rhs");
  }
  a.init<0>(slot); a.init<1>(slot); a.init<2>(slot); a.init<3>(slot);
  a.init<4>(slot); a.init<5>(slot); a.init<6>(slot);
  check(cudaGetLastError());
  double norm;
  check(cublasDnrm2(a.blas.h,a.n,slot.next,1,&norm));
  return norm;
}

void Residual::read_gradient(double* grad) {
  check(cudaMemcpy(grad,data_->front.grad,data_->n*sizeof(double),cudaMemcpyDeviceToHost));
}

void Residual::finish(double* aibj) {
  auto& a=*data_;
  const auto& d=a.d;
  const double one=1.,zero=0.;
  check(cublasDaxpy(a.blas.h,a.n,&one,a.front.grad,1,a.front.sigma,1));
  if (!aibj) return;
  const int cv=d.nc*d.nv;
  const schur::Panel full{0,d.nv};
  auto x=a.views(a.dx);
  double *m=a.work, *h=a.work+2*cv;
  normalize<<<blocks(a.n),threads>>>(a.n,a.front.c,1.,a.diag,a.front.c,a.dx,a.yr);
  check(cublasDgemv(a.blas.h,CUBLAS_OP_T,d.rxh,cv,&one,x.airs,d.rxh,d.v_airs_aibj,1,&zero,m,1));
  schur::forward(a.blas.h,d,x,full,full,h);
  check(cudaMemsetAsync(a.bad.p,0,sizeof(int)));
  boundary<true><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.bd.p,h,m,a.bad.p,1.);
  check(cudaGetLastError());
  int bad;
  a.bad.download(&bad,1);
  if (bad) throw runtime_error("nonfinite");
  a.bd.download(aibj,a.bd.count);
}

void Residual::begin_iterations(int moduli) {
  auto& a=*data_;
  a.products.reset();
  if (!moduli) return;
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  const size_t budget=std::min(a.remaining,MemoryBudget{avail,total}.available(0.8));
  a.products.reset(new ozaki::Route(1,budget,moduli));
}

ozaki::Stats Residual::product_stats() const {
  return data_->products ? data_->products->stats : ozaki::Stats{};
}

void Residual::apply(double scale) {
  auto& a=*data_;
  auto slot=a.space.incoming();
  if (a.begin.event) check(cudaEventRecord(a.begin.event));
  normalize<<<blocks(a.n),threads>>>(a.n,slot.next,scale,a.diag,slot.c,a.dx,a.yr);
  auto x=a.views(a.dx), y=a.views(a.yr);
  schur::apply(a.blas.h,a.d,x,y,a.work);
  pairs::apply(a.blas.h,a.d,x,y,a.work);
  triples::apply(a.blas.h,a.d,x,y,a.work,a.products.get());
  for (int i=0;i<7;++i) {
    const auto& s=a.sector[i];
    if (i==1 || i==2)
      assemble<true><<<blocks(s.count),threads>>>(s,a.d.shift2,a.diag,slot.c,a.yr,slot.sigma);
    else
      assemble<false><<<blocks(s.count),threads>>>(s,a.d.shift2,a.diag,slot.c,a.yr,slot.sigma);
  }
  check(cudaGetLastError());
  if (a.end.event) check(cudaEventRecord(a.end.event));
}

void Residual::read_incoming(double* c, double* sigma) {
  auto slot=data_->space.incoming();
  if (c) check(cudaMemcpy(c,slot.c,data_->n*sizeof(double),cudaMemcpyDeviceToHost));
  if (sigma) check(cudaMemcpy(sigma,slot.sigma,data_->n*sizeof(double),cudaMemcpyDeviceToHost));
}

double Residual::elapsed() const {
  float ms=0.f;
  if (data_->end.event) check(cudaEventElapsedTime(&ms,data_->begin.event,data_->end.event));
  return .001*ms;
}

} } }

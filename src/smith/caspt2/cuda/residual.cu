// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/residual.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/ozaki.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>

namespace bagel { namespace gpu { namespace a1 {
struct Data : Dimensions, Factors<const double*> {
  size_t available;
  bool joint;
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

template<bool Gather>
__global__ void source_tiles(const SourceTile* tiles, const double* src, double* dst, int* bad) {
  const auto t=tiles[blockIdx.x];
  const unsigned count=t.n[0]*t.n[1]*t.n[2]*t.n[3];
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const unsigned j=k/t.n[0], l=j/t.n[1];
    const int pos=t.base+(k%t.n[0])*t.stride[0]+(j%t.n[1])*t.stride[1]
                        +(l%t.n[2])*t.stride[2]+(l/t.n[2])*t.stride[3];
    if (Gather) dst[pos]=src[t.physical+k];
    else {
      const double x=src[pos];
      if (!isfinite(x)) atomicExch(bad,1);
      dst[t.physical+k]=x;
    }
  }
}

// The two mixed sectors combine virtual and closed pairs respectively.
// Only the lower-index owner writes the pair, including a single diagonal.
__global__ void source_exchange(Sector s, double* x) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i>=s.count) return;
  const int a=i/s.rank%s.outer, b=i/(s.rank*s.outer*s.middle);
  if (a>b) return;
  const int j=i+(a-b)*s.rank*(s.outer*s.middle-1);
  const double u=x[i], v=x[j];
  x[i]=__dmul_rn(2./3.,u)+__dmul_rn(1./3.,v);
  if (a!=b) x[j]=__dmul_rn(2./3.,v)+__dmul_rn(1./3.,u);
}

dim3 source_grid(const std::vector<SourceTile>& tiles,size_t words) {
  auto require=[](bool ok) { if (!ok) throw runtime_error("lambda_layout"); };
  size_t total=0, largest=0;
  for (const auto& t:tiles) {
    size_t count=1, end=t.base;
    require(t.base>=0 && t.physical>=0);
    for (int d=0;d<4;++d) {
      require(t.n[d]>0 && t.stride[d]>=0 && count*t.n[d]<=words);
      count*=t.n[d];
      end+=size_t(t.n[d]-1)*t.stride[d];
    }
    require(end<words && t.physical+count<=words);
    total+=count;
    largest=std::max(largest,count);
  }
  require(total==words);
  return dim3(unsigned(tiles.size()),std::min(65535,blocks(int(largest))));
}

// Only used before the first action and after the last action. dx and
// yr are dead at both boundaries, including after Schur recovery.
template<bool Pack>
__global__ void reorder(Sector s, const LayoutTile* tiles, double* physical, double* compact) {
  const auto t=tiles[blockIdx.x];
  const unsigned count=t.rows*t.n1*t.n2*t.n3;
  for (unsigned i=blockIdx.y*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.y) {
    const int row=i%t.rows, col=i/t.rows;
    double& cell=physical[t.physical+row+t.pitch*col];
    if (t.compact<0) {
      if (!Pack) cell=0.;
      continue;
    }
    const int j=col/t.n1;
    const int pos=t.compact+row+s.rank*(col%t.n1+s.outer*(j%t.n2+s.middle*(j/t.n2)));
    if (Pack) compact[pos]=cell;
    else cell=compact[pos];
  }
}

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
                          double* c, double* dx, double* yr, int arbi, int risj) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i>=n) return;
  c[i]=x[i]*scale;
  dx[i]=diag[i]*c[i];
  // The first Schur products overwrite ARBI and AIRJ completely.
  if (i<arbi || i>=risj) yr[i]=0.;
}

__global__ void weight_solution(int n,const double* c,const double* diag,double* dx) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i<n) dx[i]=diag[i]*c[i];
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
template<bool Recover,bool Redundant=false,bool Unweighted=false>
__global__ void boundary(Data d, const AibjTile* tiles, double* bd, double* h,
                         const double* m, int* bad, double scale, double* original=nullptr) {
  const auto t=tiles[blockIdx.x];
  const int c=d.nc, v=d.nv, cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    const int ia=pos%cv, jb=pos/cv;
    const double D=d.eig_v[jb/c]-d.eig_c[jb%c]+d.eig_v[ia/c]-d.eig_c[ia%c];
    if (Redundant) {
      h[pos]=Unweighted ? bd[t.physical+k] : D*bd[t.physical+k];
      continue;
    }
    const double den=D*(D+d.e0loc)+d.shift2;
    double& value=bd[t.physical+k];
    if (scale!=1.) value*=scale;
    if (Recover) {
      if (original) original[pos]=value;
      const double u=.25*((h[pos]+d.F_ca[ia]*m[jb])+(h[jb+cv*ia]+d.F_ca[jb]*m[ia]));
      value=-(value+u)/den;
      if (!isfinite(value)) atomicExch(bad,1);
    } else {
      // Each adjoint scales the same external source. Keep its scaled
      // copy in device tile order until back substitution, and leave
      // the original host tensor untouched for the other targets.
      h[pos]=-(D/den)*value;
    }
  }
}

// The convergence table uses DenominatorView's ordering (slot.denom),
// not the numerically slightly different A1 diagonal. Form its two dot
// operands after the stopping test, leaving both Krylov columns intact.
template<bool Mixed>
__global__ void diagnostic(Sector s,Caspt2Space::Slot slot,double* source) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=s.count) return;
  const int i=s.offset+k;
  double x=slot.c[i];
  if (Mixed) {
    const int a=k/s.rank%s.outer, b=k/(s.rank*s.outer*s.middle);
    x=2.*x-slot.c[i+(a-b)*s.rank*(s.outer*s.middle-1)];
  }
  slot.next[i]=slot.denom[i]*x;
  source[i]+=slot.sigma[i];
}

// The eliminated sector has zero residual and the (8 I - 4 P_v)
// contravariant metric. Each owner updates both exchange partners.
__global__ void diagnostic_external(int n,int c,int v,const double* ec,const double* ev,double* h) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=n) return;
  const int a=k/c%v, b=k/(c*c*v);
  if (a>b) return;
  const int i=k%c, j=k/(c*v)%c, l=k+(a-b)*c*(c*v-1);
  const double x=h[k],y=h[l];
  h[k]=(8.*x-4.*y)*(ev[b]-ec[j]+ev[a]-ec[i]);
  if (a!=b) h[l]=(8.*y-4.*x)*(ev[a]-ec[j]+ev[b]-ec[i]);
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

struct LambdaSource::Storage {
  Buffer<> result;
  size_t bytes=0;
};

LambdaSource::LambdaSource(const SourcePlan& plan,const double* raw,size_t words,size_t limit)
    : data_(new Storage) {
  auto require=[](bool ok) { if (!ok) throw runtime_error("lambda_layout"); };
  require(words && words<=INT_MAX && raw);
  size_t matrix=0, sum=0;
  for (int s=0;s<7;++s) {
    const auto& m=plan.sectors[s];
    require(m.rows>0 && m.cols>0 && m.shalf && size_t(m.rows)*m.cols<=words-sum);
    if (s==1 || s==2)
      require(m.outer>0 && m.middle>0 && size_t(m.outer)*m.outer<=size_t(m.cols) &&
              size_t(m.outer)*m.outer*m.middle==size_t(m.cols));
    sum+=size_t(m.rows)*m.cols;
    matrix=std::max(matrix,size_t(m.rows)*m.rows);
  }
  require(sum==words);
  const auto gather=source_grid(plan.input,words), scatter=source_grid(plan.output,words);
  const size_t nt=std::max(plan.input.size(),plan.output.size());
  check(cudaSetDevice(Caspt2Device::current()));
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  const size_t budget=MemoryBudget{avail,total}.available(.8,limit);
  if (matrix>budget/sizeof(double)) throw runtime_error("budget");
  data_->bytes=(2*words+matrix)*sizeof(double)+nt*sizeof(SourceTile)+sizeof(int);
  if (data_->bytes>budget) throw runtime_error("budget");
  Blas blas;
  check(cublasCreate(&blas.h));
  Buffer<> work(words), shalf(matrix);
  Buffer<SourceTile> tiles(nt);
  Buffer<int> bad(1);
  auto& result=data_->result;
  result.upload(raw,words);
  tiles.upload(plan.input);
  source_tiles<true><<<gather,threads>>>(tiles.p,result.p,work.p,nullptr);
  check(cudaGetLastError());
  // Reuse the input after the gather, then reuse the packed matrices for
  // RMA output. No full-size host temporary is needed for either direction.
  size_t off=0;
  for (int s=0;s<7;++s) {
    const auto& m=plan.sectors[s];
    const int r=m.rows, count=r*m.cols;
    if (s==1 || s==2) {
      const Sector sec{0,count,r,m.outer,m.middle};
      source_exchange<<<blocks(count),threads>>>(sec,work.p+off);
      check(cudaGetLastError());
    }
    shalf.upload(m.shalf,size_t(r)*r);
    const double alpha=(s==0 || s==3) ? std::sqrt(.5) : 1., zero=0.;
    check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,r,m.cols,r,&alpha,
                      shalf.p,r,work.p+off,r,&zero,result.p+off,r));
    off+=count;
  }
  tiles.upload(plan.output);
  check(cudaMemset(bad.p,0,sizeof(int)));
  source_tiles<false><<<scatter,threads>>>(tiles.p,result.p,work.p,bad.p);
  check(cudaGetLastError());
  int invalid=0;
  bad.download(&invalid,1);
  if (invalid) throw runtime_error("nonfinite");
  std::swap(result.p,work.p);
}
LambdaSource::~LambdaSource()=default;
size_t LambdaSource::bytes() const { return data_->bytes; }
void LambdaSource::read(size_t offset,size_t words,double* dest) const {
  const auto& y=data_->result;
  if (!dest || offset>y.count || words>y.count-offset) throw runtime_error("lambda_layout");
  check(cudaMemcpy(dest,y.p+offset,words*sizeof(double),cudaMemcpyDeviceToHost));
  device_traffic().d2h+=words*sizeof(double);
}

struct Residual::Storage {
  Data d{};
  Caspt2Space& space;
  bool flat_exchange=false;
  Blas blas;
  Event begin, end;
  Sector sector[7];
  int n;
  Buffer<> mem, bd;
  double* temporary_bd=nullptr;
  const double* source_bd=nullptr;
  size_t external_size() const {
    const size_t cv=size_t(d.nc)*d.nv;
    return cv*cv;
  }
  double* external() const { return temporary_bd ? temporary_bd : bd.p; }
  double* full_panel() const {
    return schur::panel_width(d)==d.nv ? work+2*d.nc*d.nv : temporary_bd+external_size();
  }
  double bd_scale=1.;
  Buffer<AibjTile> tiles;
  Buffer<int> bad;
  size_t remaining;
  std::unique_ptr<ozaki::Route> products;
  Caspt2Space::Slot front{};
  dim3 tile_grid() const {
    return dim3(tiles.count,std::min<size_t>(256,1+external_size()/tiles.count/threads));
  }
  double *diag, *dx, *yr, *work;
  double* final_buffer=nullptr;
  double* original_bd=nullptr;
  Summary diagnostic_values{};
  bool summarized=false;
  size_t final_words=0;
  bool recovered=false;
  Vectors views(double* p) const {
    return {p, p+sector[1].offset, p+sector[2].offset, p+sector[3].offset,
            p+sector[4].offset, p+sector[5].offset, p+sector[6].offset};
  }

  Storage(Dimensions dims, const Host& src, size_t rows, size_t limit, Caspt2Space& owner, bool profile)
      : space(owner) {
    static_cast<Dimensions&>(d)=dims;
    const size_t c=d.nc, v=d.nv, a=d.na;
    if (!rows || rows>INT_MAX || d.nc<0 || d.nv<=0 || d.na<=0 || c*v>INT_MAX || a*a*a>INT_MAX)
      throw runtime_error("unsupported_dimensions");
    n=int(rows);
    size_t off=0;
    auto append=[&](int i, int r, size_t first, size_t second=1, size_t last=1) {
      if (!c && (!first || !second || !last)) {
        if (r) throw runtime_error("sector_dimensions");
        sector[i]={int(off),0,0,0,0};
        return;
      }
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

    // Remember the physical tail while the basis is empty. Only use it
    // after Schur recovery, when rotations and restarts are finished.
    const size_t cols[]={v*v,v*c*v,c*v*c,c*c,c*v,v,c};
    const size_t full[]={a*a,a,a,a*a,2*a*a,a*a*a,a*a*a};
    final_words=c*v*c*v;
    for (int s=0;s<7 && final_words<=INT_MAX;++s)
      final_words+=cols[s]*full[s];
    if (final_words<=INT_MAX) final_buffer=space.boundary_workspace(2*final_words);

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
        if (!count) return nullptr;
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
      if (c) d.W_tr_xxh=take(src.W_tr_xxh,a*d.rxxh);
      d.W_arbi_arst=take(src.W_arbi_arst,size_t(d.rx)*d.rxxh);
      d.W_tr_xhh_risj=take(src.W_tr_xhh_risj,a*d.rxhh);
      d.W_airj_rist=take(src.W_airj_rist,size_t(d.rh)*d.rxhh);
      for (int i=0;i<7;++i) d.phi[i]=take(src.phi[i],sector[i].rank);
    };
    bind(false);
    const size_t fixed=values.size()+3*rows;
    if (budget<fixed) throw runtime_error("budget");
    d.available=budget-fixed;
    const size_t scratch=c ? std::max({schur::workspace(d),pairs::workspace(d),triples::workspace(d)})
                           : triples::workspace(d);
    if (scratch>d.available) throw runtime_error("budget");
    const auto rates=device_rates(Caspt2Device::current());
    flat_exchange=c && pairs::flatten_exchange(d,scratch,rates);
    d.joint=schur::fuse_forward(d,rates);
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
    if (!sector[S].count) return;
    initialize<S><<<blocks(sector[S].count),threads>>>(d,sector[S],slot,diag);
  }

  template<bool Pack>
  void transfer(int index, const SectorLayout& layout, double* compact,
                const double* input, double* output) {
    recovered=false;
    const size_t count=layout.tiles.size();
    if (!compact || (Pack ? !input : !output) || index<0 || index>=7 ||
        !layout.words || layout.words>size_t(n) || !count ||
        count>size_t(n)*sizeof(double)/sizeof(LayoutTile))
      throw runtime_error("resident_layout");
    const auto& s=sector[index];
    if (!s.count) throw runtime_error("resident_layout");
    const int last=s.count/s.rank/s.outer/s.middle;
    size_t physical=0, retained=0;
    for (const auto& t:layout.tiles) {
      if (t.physical<0 || t.rows<=0 || t.pitch<t.rows || t.n1<=0 || t.n1>s.outer ||
          t.n2<=0 || t.n2>s.middle || t.n3<=0 || t.n3>last)
        throw runtime_error("resident_layout");
      const size_t cols=size_t(t.n1)*t.n2*t.n3;
      if (size_t(t.physical)+t.rows+(cols-1)*t.pitch>layout.words)
        throw runtime_error("resident_layout");
      physical+=cols*t.rows;
      if (t.compact==-1) continue;
      if (t.compact<s.offset || t.compact>=s.offset+s.count)
        throw runtime_error("resident_layout");
      const int start=t.compact-s.offset, col=start/s.rank;
      if (start%s.rank>s.rank-t.rows || col%s.outer>s.outer-t.n1 ||
          col/s.outer%s.middle>s.middle-t.n2 || col/s.outer/s.middle>last-t.n3)
        throw runtime_error("resident_layout");
      retained+=cols*t.rows;
    }
    if (physical!=layout.words || retained!=size_t(s.count))
      throw runtime_error("resident_layout");
    const size_t bytes=layout.words*sizeof(double);
    auto* tiles=reinterpret_cast<LayoutTile*>(yr);
    check(cudaMemcpy(tiles,layout.tiles.data(),count*sizeof(LayoutTile),cudaMemcpyHostToDevice));
    if (Pack) check(cudaMemcpy(dx,input,bytes,cudaMemcpyHostToDevice));
    const dim3 grid(count,std::min<size_t>(256,1+layout.words/count/threads));
    reorder<Pack><<<grid,threads>>>(s,tiles,dx,compact);
    check(cudaGetLastError());
    if (!Pack) check(cudaMemcpy(output,dx,bytes,cudaMemcpyDeviceToHost));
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
int Residual::panel_width() const { return data_->d.nc ? schur::panel_width(data_->d) : 0; }
bool Residual::flat_exchange() const { return data_->flat_exchange; }
bool Residual::joint_forward() const { return data_->d.joint; }

bool Residual::prepare_schur(const vector<AibjTile>& tiles, const double* source) {
  return prepare_schur(tiles,source,1.);
}

bool Residual::prepare_schur(const vector<AibjTile>& tiles, const double* source, double scale) {
  auto& a=*data_;
  if (a.products || a.external() || tiles.empty() || !std::isfinite(scale) || panel_width()!=a.d.nv) return false;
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

bool Residual::borrow_schur(const vector<AibjTile>& tiles, const double* source, double scale) {
  auto& a=*data_;
  if (!a.d.nc || a.products || a.external() || !source || tiles.empty() || !std::isfinite(scale) ||
      a.external_size()>INT_MAX) return false;
  const size_t extra=tiles.size()*sizeof(AibjTile)+sizeof(int);
  size_t avail,total;
  check(cudaMemGetInfo(&avail,&total));
  if (extra>std::min(a.remaining,MemoryBudget{avail,total}.available(0.8))) return false;
  // Tiled iterations lack a full H panel. At the two boundaries only,
  // place it next to the external vector in the otherwise dead columns.
  auto* ptr=a.space.boundary_workspace(a.external_size()*(panel_width()==a.d.nv ? 1 : 2));
  if (!ptr) return false;
  a.tiles.upload(tiles);
  a.bad.resize(1);
  check(cudaMemcpy(ptr,source,a.external_size()*sizeof(double),cudaMemcpyHostToDevice));
  a.source_bd=source;
  a.temporary_bd=ptr;
  a.bd_scale=scale;
  a.remaining-=extra;
  return true;
}

bool Residual::prepare_summary() {
  auto& a=*data_;
  if (!a.external() || a.front.grad || a.bd_scale!=1. || a.external_size()>INT_MAX) return false;
  // On the tiled, borrowed route the first two external panels hold
  // b_d and H. The original source for the final dot must follow both.
  const size_t count=a.temporary_bd ? (panel_width()==a.d.nv ? 2 : 3) : 1;
  auto* tail=a.space.boundary_workspace(count*a.external_size());
  if (!tail) return false;
  a.original_bd=tail+(count-1)*a.external_size();
  return true;
}

const Residual::Summary& Residual::summary() const {
  if (!data_->summarized) throw runtime_error("lambda_summary_unavailable");
  return data_->diagnostic_values;
}

double Residual::start(const double* grad, double min_norm) {
  auto& a=*data_;
  check(cudaMemcpy(a.space.incoming().grad,grad,a.n*sizeof(double),cudaMemcpyHostToDevice));
  return initialize_rhs(min_norm);
}

double Residual::start_tiled(const Layout& layout, const std::array<const double*,7>& inputs,
                             double min_norm) {
  auto& a=*data_;
  double* grad=a.space.incoming().grad;
  for (int s=0;s<7;++s)
    a.transfer<true>(s,layout[s],grad,inputs[s],nullptr);
  return initialize_rhs(min_norm);
}

void Residual::read_tiled(int s, const SectorLayout& layout, double* output, bool sigma) {
  auto& a=*data_;
  a.transfer<false>(s,layout,sigma ? a.front.sigma : a.front.c,nullptr,output);
}

double Residual::initialize_rhs(double min_norm) {
  auto& a=*data_;
  auto slot=a.space.incoming();
  a.front=slot; // Only columns after the first participate in restart rotation.
  if (a.external()) {
    const auto& d=a.d;
    const int cv=d.nc*d.nv;
    const schur::Panel full{0,d.nv};
    const double one=1.;
    double *sum=a.work, *h=a.full_panel();
    // Preserve pre-elimination s for the convergence table, not the
    // reduced RHS in grad. No extra device vector or host copy.
    if (a.original_bd)
      check(cudaMemcpyAsync(a.yr,slot.grad,a.n*sizeof(double),cudaMemcpyDeviceToDevice));
    auto y=a.views(a.dx);
    check(cudaMemsetAsync(sum,0,cv*sizeof(double)));
    boundary<false><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.external(),h,nullptr,nullptr,a.bd_scale);
    if (!a.temporary_bd) a.bd_scale=1.;
    exchange_rhs<<<blocks(cv*cv),threads>>>(cv*cv,d.nc,d.nv,h);
    schur::adjoint(a.blas.h,d,y,full,full,h,sum);
    for (int i : {1,2})
      add_rhs<<<blocks(a.sector[i].count),threads>>>(a.sector[i],a.dx,slot.grad);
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
  if (!d.nc) throw runtime_error("no_aibj");
  const int cv=d.nc*d.nv;
  const schur::Panel full{0,d.nv};
  auto x=a.views(a.dx);
  double *m=a.work, *h=a.full_panel();
  // All but the first Krylov pair have expired. Re-read the untouched
  // host source since the iteration overwrote the borrowed storage.
  if (a.temporary_bd)
    check(cudaMemcpy(a.temporary_bd,a.source_bd,a.external_size()*sizeof(double),cudaMemcpyHostToDevice));
  weight_solution<<<blocks(a.n),threads>>>(a.n,a.front.c,a.diag,a.dx);
  check(cublasDgemv(a.blas.h,CUBLAS_OP_T,d.rxh,cv,&one,x.airs,d.rxh,d.v_airs_aibj,1,&zero,m,1));
  schur::forward(a.blas.h,d,x,full,full,h);
  check(cudaMemsetAsync(a.bad.p,0,sizeof(int)));
  boundary<true><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.external(),h,m,a.bad.p,a.bd_scale,a.original_bd);
  check(cudaGetLastError());
  int bad;
  a.bad.download(&bad,1);
  if (bad) throw runtime_error("nonfinite");
  if (a.original_bd) {
    // H is dead. Recover a canonical copy of the external solution for
    // exchange, then reuse H again as the left operand of the dot.
    const int n=int(a.external_size());
    boundary<false,true,true><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.external(),h,nullptr,nullptr,1.);
    diagnostic_external<<<blocks(n),threads>>>(n,d.nc,d.nv,d.eig_c,d.eig_v,h);
    check(cudaGetLastError());
    check(cublasDdot(a.blas.h,n,h,1,a.original_bd,1,&a.diagnostic_values[7]));
    for (int s=0;s<7;++s) {
      const auto sec=a.sector[s];
      if (s==1 || s==2)
        diagnostic<true><<<blocks(sec.count),threads>>>(sec,a.front,a.yr);
      else
        diagnostic<false><<<blocks(sec.count),threads>>>(sec,a.front,a.yr);
      check(cudaGetLastError());
      check(cublasDdot(a.blas.h,sec.count,a.front.next+sec.offset,1,a.yr+sec.offset,1,
                       &a.diagnostic_values[s]));
    }
    for (double e:a.diagnostic_values)
      if (!std::isfinite(e)) throw runtime_error("nonfinite");
    a.summarized=true;
  }
  if (a.temporary_bd)
    check(cudaMemcpy(aibj,a.temporary_bd,a.external_size()*sizeof(double),cudaMemcpyDeviceToHost));
  else
    a.bd.download(aibj,a.bd.count);
  a.recovered=true;
}

bool Residual::can_expand() const {
  return data_->recovered && data_->final_buffer;
}

bool Residual::redundant(const SourcePlan& plan,const RetainedY& factors,double* output,size_t words) {
  auto& a=*data_;
  if (!a.recovered || !a.final_buffer || !output || words!=a.final_words ||
      plan.input.size()*sizeof(SourceTile)>size_t(a.n)*sizeof(double)) return false;
  const auto grid=source_grid(plan.input,words);
  const auto& d=a.d;
  const int u=d.na;
  const int full[]={u*u,u,u,u*u,2*u*u,u*u*u,u*u*u};
  for (int s=0;s<7;++s) {
    const auto& sec=a.sector[s];
    if (!factors[s] || factors[s]->size()!=size_t(full[s])*sec.rank ||
        factors[s]->size()>size_t(a.n) || plan.sectors[s].rows!=full[s] ||
        plan.sectors[s].cols!=sec.count/sec.rank) return false;
  }
  a.recovered=false;
  // The recovered external vector may alias the first part of the
  // borrowed tail. Consume it before writing the final RMA window.
  double* packed=a.final_buffer+words;
  boundary<false,true><<<a.tile_grid(),threads>>>(d,a.tiles.p,a.external(),
      packed+words-a.external_size(),nullptr,nullptr,1.);
  check(cudaGetLastError());
  size_t off=0;
  for (int s=0;s<7;++s) {
    const auto& sec=a.sector[s];
    const int cols=sec.count/sec.rank;
    const double alpha=(s==0 || s==3) ? std::sqrt(.5) : 1., zero=0.;
    // finish() has already formed D*x, in retained row order. The
    // discarded rows of x would be zero in the host transformation.
    check(cudaMemcpy(a.yr,factors[s]->data(),factors[s]->size()*sizeof(double),cudaMemcpyHostToDevice));
    check(cublasDgemm(a.blas.h,CUBLAS_OP_T,CUBLAS_OP_N,full[s],cols,sec.rank,&alpha,
                      a.yr,sec.rank,a.dx+sec.offset,sec.rank,&zero,packed+off,full[s]));
    off+=size_t(full[s])*cols;
  }
  auto* tiles=reinterpret_cast<SourceTile*>(a.yr);
  check(cudaMemcpy(tiles,plan.input.data(),plan.input.size()*sizeof(SourceTile),cudaMemcpyHostToDevice));
  check(cudaMemsetAsync(a.bad.p,0,sizeof(int)));
  source_tiles<false><<<grid,threads>>>(tiles,packed,a.final_buffer,a.bad.p);
  check(cudaGetLastError());
  int invalid;
  a.bad.download(&invalid,1);
  if (invalid) throw runtime_error("nonfinite");
  check(cudaMemcpy(output,a.final_buffer,words*sizeof(double),cudaMemcpyDeviceToHost));
  return true;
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
  // When tracking lambda diagnostics yr holds the original source.
  // normalize consumes next elementwise before reusing it for y.
  double* const yr=a.original_bd ? slot.next : a.yr;
  normalize<<<blocks(a.n),threads>>>(a.n,slot.next,scale,a.diag,slot.c,a.dx,yr,
                                     a.sector[1].offset,a.sector[3].offset);
  auto x=a.views(a.dx), y=a.views(yr);
  if (!a.d.nc) {
    triples::group<true,true>(a.blas.h,a.d,x,y,a.work,a.products.get());
  } else {
    schur::apply(a.blas.h,a.d,x,y,a.work);
    pairs::apply(a.blas.h,a.d,x,y,a.work,a.flat_exchange);
    triples::apply(a.blas.h,a.d,x,y,a.work,a.products.get());
  }
  for (int i=0;i<7;++i) {
    const auto& s=a.sector[i];
    if (!s.count) continue;
    if (i==1 || i==2)
      assemble<true><<<blocks(s.count),threads>>>(s,a.d.shift2,a.diag,slot.c,yr,slot.sigma);
    else
      assemble<false><<<blocks(s.count),threads>>>(s,a.d.shift2,a.diag,slot.c,yr,slot.sigma);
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

#include <src/smith/caspt2/cuda/msmr.cuh>
#include <src/smith/caspt2/cuda/msmr_transform.cuh>

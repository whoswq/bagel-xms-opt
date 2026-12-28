// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// This file shares the layout and contraction kernels in residual.cu.
#include <src/smith/caspt2/cuda/msmr.h>
namespace bagel { namespace gpu { namespace a1 {
namespace {
__global__ void joint_finite(int count, const double* values, int* bad) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k<count && !isfinite(values[k])) atomicExch(bad,1);
}

__device__ double joint_outer(const Data& d, int sector, int p) {
  const int c=d.nc, v=d.nv;
  const auto ec=d.eig_c, ev=d.eig_v;
  double w;
  switch (sector) {
    case 0: w=ev[p/v]-d.e0+ev[p%v]; break;
    case 1: w=ev[p/(v*c)]-d.e0-ec[p/v%c]+ev[p%v]; break;
    case 2: w=-ec[p/(c*v)]-d.e0+ev[p/c%v]-ec[p%c]; break;
    case 3: w=-ec[p/c]-d.e0-ec[p%c]; break;
    case 4: w=ev[p/c]-d.e0-ec[p%c]; break;
    case 5: w=ev[p]-d.e0; break;
    default:w=-ec[p]-d.e0;
  }
  return w;
}

__global__ void joint_begin(Data d, int sector, Sector s, double* sigma, double* dx,
                            const double* scaled=nullptr, bool recover=false) {
  const int k=blockIdx.x*threads + threadIdx.x;
  if (k>=s.count) return;
  const int r=s.rank;
  const double w=joint_outer(d,sector,k/r);
  const int i=s.offset+k;
  const double den=w+d.phi[sector][k%r], diag=__dmul_rn(den,den)+d.shift2;
  const double u=scaled ? scaled[i]/diag : sigma[i];
  dx[i]=den*u;
  sigma[i]=recover ? u : (scaled ? scaled[i] : diag*u);
}

// Before projection form (W + w S) Y^T D x using the actual matrices,
// including their off-diagonal and metric-null rows. After projection
// only the imaginary shift acts directly on x.
template<bool Projected>
__global__ void joint_diagonal(Data d, int sector, Sector s, const double* scaled,
                               const double* term, double* sigma) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=s.count) return;
  const double w=joint_outer(d,sector,k/s.rank);
  const int i=s.offset+k;
  if (Projected) {
    const double den=w+d.phi[sector][k%s.rank];
    sigma[i]=term[i]+d.shift2*(scaled[i]/(__dmul_rn(den,den)+d.shift2));
  } else sigma[i]+=w*term[k];
}

// R = A x + b. Supply <D x | G | b + R> without transferring R.
__global__ void joint_energy(bool mixed, Sector s, double* image, double* source,
                             const double* dx, double* dual) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=s.count) return;
  const int i=s.offset+k;
  image[i]+=source[i];
  source[i]+=image[i];
  double u=dx[i];
  if (mixed) {
    const int a=k/s.rank%s.outer, b=k/(s.rank*s.outer*s.middle);
    u=2.*u-dx[i+(a-b)*s.rank*(s.outer*s.middle-1)];
  }
  dual[i]=u;
}

__global__ void joint_finish(bool mixed, Sector s, double* sigma, const double* yr) {
  const int k=blockIdx.x*threads + threadIdx.x;
  if (k>=s.count) return;
  const int i=s.offset+k;
  double v=yr[i];
  if (mixed) {
    const int a=k/s.rank%s.outer, b=k/(s.rank*s.outer*s.middle);
    const int j=i+(a-b)*s.rank*(s.outer*s.middle-1);
    v=(2./3.)*v+(1./3.)*yr[j];
  }
  sigma[i]+=v;
}

// Each reference has one independent full external sector. Produce
// the external image and its weighted input in the same traversal.
__global__ void joint_external(Data d, double delta, const AibjTile* tiles,
                                double* physical, double* weighted, const double* H, const double* m) {
  const auto t=tiles[blockIdx.x];
  const int c=d.nc, v=d.nv, cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    const int ia=pos%cv, jb=pos/cv;
    const double D=d.eig_v[jb/c]-d.eig_c[jb%c]+d.eig_v[ia/c]-d.eig_c[ia%c]+delta;
    const double fwd=H[pos]+d.F_ca[ia]*m[jb], rev=H[jb+cv*ia]+d.F_ca[jb]*m[ia];
    double& val=physical[t.physical+k];
    weighted[pos]=D*val;
    val=(__dmul_rn(D,D)+d.shift2)*val+.25*(fwd+rev);
  }
}

__global__ void joint_mix(int cv, int c, const double* weighted, double* H) {
  const int k=blockIdx.x*threads+threadIdx.x;
  if (k>=cv*cv) return;
  const int ia=k%cv, jb=k/cv;
  const int exchange=ia%c+c*(jb/c)+cv*(jb%c+c*(ia/c));
  H[k]=4.*weighted[k]-2.*weighted[exchange];
}

// Eliminate each reference's aibj block independently. In the scaled
// coordinates the diagonal is D_I^2+eta^2, where D_I includes the shift
// E0_I-E0_target. The source and the solution stay in host tile order
// at the boundaries. No external vector is sent during the recurrence.
enum class SchurStage { full, source, image, recover, verify };
template<SchurStage stage>
__global__ void joint_schur(Data d, double delta, const AibjTile* tiles,
                            double* physical, double* weighted, const double* H, const double* m,
                            double* residual) {
  const auto t=tiles[blockIdx.x];
  const int c=d.nc, v=d.nv, cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    const int ia=pos%cv, jb=pos/cv;
    const double D=d.eig_v[jb/c]-d.eig_c[jb%c]+d.eig_v[ia/c]-d.eig_c[ia%c]+delta;
    const double source=stage==SchurStage::image ? 0. : physical[t.physical+k];
    double coupling=0.;
    if (stage!=SchurStage::source)
      coupling=.25*((H[pos]+d.F_ca[ia]*m[jb])+(H[jb+cv*ia]+d.F_ca[jb]*m[ia]));
    const double z=-(source+coupling)/(__dmul_rn(D,D)+d.shift2);
    if (stage==SchurStage::verify) {
      // Recover the external block and explicitly evaluate its equation
      // before the workspace is reused for the return edge.
      const double r=(D*(D*z)+d.shift2*z+coupling)+source;
      residual[pos]=r;
      weighted[pos]=source+r;
      physical[t.physical+k]=z;
    } else if (stage==SchurStage::recover) physical[t.physical+k]=z;
    else weighted[pos]=D*z;
  }
}

__global__ void joint_external_dx(Data d, double delta, const AibjTile* tiles,
                                   const double* physical, double* dx) {
  const auto t=tiles[blockIdx.x];
  const int c=d.nc, v=d.nv, cv=c*v;
  const unsigned count=t.ni*t.na*t.nj*t.nb;
  for (unsigned k=blockIdx.y*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.y) {
    const int ia0=k/t.ni, jb0=ia0/t.na;
    const int pos=t.base+int(k)%t.ni+c*(ia0%t.na+v*(jb0%t.nj+c*(jb0/t.nj)));
    const int ia=pos%cv, jb=pos/cv;
    const double D=d.eig_v[jb/c]-d.eig_c[jb%c]+d.eig_v[ia/c]-d.eig_c[ia%c]+delta;
    dx[pos]=D*physical[t.physical+k];
  }
}

__global__ void joint_step(int n,double alpha,double* x,double* r,const double* w) {
  const int i=blockIdx.x*threads+threadIdx.x;
  if (i<n) {
    const double old=r[i];
    x[i]-=alpha*old;
    r[i]=old-alpha*w[i];
  }
}
} // namespace

struct Joint::Storage {
  vector<Data> parts;
  vector<double> e;
  Blas blas;
  Sector sector[7]{};
  Buffer<> mem;
  Buffer<int> bad;
  Buffer<LayoutTile> layout[7];
  Buffer<AibjTile> ext;
  Equation original{};
  bool verify=false;
  size_t rows=0, square=0, metadata=0, capacity=0;
  double *sigma, *dx, *yr, *work;
  Vectors views(double* p) const {
    return {p,p+sector[1].offset,p+sector[2].offset,p+sector[3].offset,
            p+sector[4].offset,p+sector[5].offset,p+sector[6].offset};
  }
  static dim3 grid(size_t tiles, size_t n) {
    return dim3(tiles,std::min<size_t>(65535,1+n/tiles/threads));
  }

  Storage(Dimensions dims, const vector<Slice>& src, const Layout& tiles,
          const vector<AibjTile>& external,const Equation& factors,size_t limit) : parts(src.size()) {
    check(cudaSetDevice(Caspt2Device::current()));
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,cudaStreamPerThread));
    Data d{};
    static_cast<Dimensions&>(d)=dims;
    const size_t c=d.nc, v=d.nv, a=d.na, cv=c*v;
    if (d.nc<0 || d.nv<=0 || d.na<=0 || (c && cv>INT_MAX/cv) || a*a>INT_MAX/a ||
        src.size()<2 || (external.empty()!=(c==0)) || !(d.shift2>0.) || !std::isfinite(d.shift2))
      throw runtime_error("unsupported_dimensions");
    square=cv*cv;
    if (external.size()>square) throw runtime_error("msmr_external_tiles");
    metadata=sizeof(AibjTile)*external.size()+sizeof(int);
    auto append=[&](int i, int r, size_t first, size_t second=1, size_t last=1) {
      const auto n=tiles[i].words;
      if (r<=0 || first*second*last>(INT_MAX-rows)/r || r*first*second*last!=n ||
          tiles[i].tiles.empty() || tiles[i].tiles.size()>n)
        throw runtime_error("msmr_sector_dimensions");
      sector[i]={int(rows),int(n),r,int(first),int(second)};
      rows+=n;
      metadata+=sizeof(LayoutTile)*tiles[i].tiles.size();
    };
    append(0,d.rxx,v,v);
    if (c) {
      append(1,d.rx,v,c,v); append(2,d.rh,c,v,c);
      append(3,d.rhh,c,c); append(4,d.rxh,c,v);
    }
    append(5,d.rxxh,v);
    if (c) append(6,d.rxhh,c);
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    capacity=MemoryBudget{avail,total}.available(.8,limit);
    const auto bytes=capacity;
    if (bytes<=metadata) throw runtime_error("msmr_budget");
    const size_t budget=(bytes-metadata)/sizeof(double);
    size_t scratch=std::max({3*square+2*cv,c ? pairs::workspace(d) : size_t(0),triples::workspace(d)});
    for (const auto& s:sector) scratch=std::max(scratch,size_t(s.count));
    if (3*rows+scratch>budget) throw runtime_error("msmr_budget");
    // Never concatenate host factors. In particular, upload each large
    // Z slice directly from Denom_MSMR, then keep it for all iterations.
    auto bind=[&](bool upload) {
      size_t pos=3*rows+scratch;
      auto copy=[&](const double* from, size_t n) -> const double* {
        if (!from || !n || n>INT_MAX || n>budget-pos) throw runtime_error("msmr_factor_budget");
        const size_t start=pos;
        pos+=n;
        if (!upload) return nullptr;
        check(cudaMemcpy(mem.p+start,from,n*sizeof(double),cudaMemcpyHostToDevice));
        return mem.p+start;
      };
      auto take=[&](const vector<double>* from, size_t n) {
        if (!from || n!=from->size()) throw runtime_error("msmr_factor_dimensions");
        if (!n) return static_cast<const double*>(nullptr);
        return copy(from->data(),n);
      };
      const auto& f=src[0].h;
      d.eig_c=take(f.eig_c,c);
      d.eig_v=take(f.eig_v,v);
      d.F_cx=take(f.F_cx,c*a);
      d.F_ca=take(f.F_ca,c*v);
      d.F_xa=take(f.F_xa,a*v);
      d.K_arbs_arbi=take(f.K_arbs_arbi,a*d.rx*d.rxx);
      d.K_arbs_arbi_sw=take(f.K_arbs_arbi_sw,a*d.rx*d.rxx);
      d.K_risj_airj=take(f.K_risj_airj,a*d.rh*d.rhh);
      d.K_risj_airj_sw=take(f.K_risj_airj_sw,a*d.rh*d.rhh);
      d.K_airs_arbi=take(f.K_airs_arbi,2*a*d.rx*d.rxh);
      d.K_airs_airj=take(f.K_airs_airj,2*a*d.rh*d.rxh);
      d.W_arbi_arst=take(f.W_arbi_arst,size_t(d.rx)*d.rxxh);
      d.W_airj_rist=take(f.W_airj_rist,size_t(d.rh)*d.rxhh);
      for (int i=0;i<7;++i) d.phi[i]=take(f.phi[i],sector[i].rank);
      for (size_t i=0;i<src.size();++i) {
        const auto& q=src[i].h;
        d.M_cx_arbi=take(q.M_cx_arbi,c*d.rx);
        d.M_xa_airj=take(q.M_xa_airj,v*d.rh);
        d.v_airs_aibj=take(q.v_airs_aibj,d.rxh);
        d.Y_xx=take(q.Y_xx,a*a*d.rxx);
        d.Y_hh=take(q.Y_hh,a*a*d.rhh);
        d.Y_xh=take(q.Y_xh,2*a*a*d.rxh);
        d.Z_xxh=copy(src[i].z_xxh,a*a*a*d.rxxh);
        if (c) {
          d.Z_xhh=copy(src[i].z_xhh,a*a*a*d.rxhh);
          d.W_tr_xxh=take(q.W_tr_xxh,a*d.rxxh);
          d.W_tr_xhh_risj=take(q.W_tr_xhh_risj,a*d.rxhh);
        }
        parts[i]=d;
      }
      // Keep the recurrence available even when the original joint blocks
      // do not fit alongside its history. The caller then checks on host.
      size_t required=rows+std::max(rows,square);
      verify=true;
      for (int i=0;i<7;++i) if (sector[i].count) {
        const auto& b=factors[i];
        const size_t rank=sector[i].rank, n=rank*rank;
        verify=verify && b.y && b.s && b.w && n<=INT_MAX;
        required+=3*n;
      }
      verify=verify && required<=budget-pos;
      if (verify)
        for (int i=0;i<7;++i) if (sector[i].count) {
          const size_t n=size_t(sector[i].rank)*sector[i].rank;
          const auto& b=factors[i];
          original[i]={copy(b.y,n),copy(b.s,n),copy(b.w,n)};
        }
      return pos;
    };
    mem.resize(bind(false));
    bad.resize(1);
    bind(true);
    sigma=mem.p; dx=sigma+rows; yr=dx+rows; work=yr+rows;
    for (const auto& part:src) e.push_back(part.e0);
    for (int i=0;i<7;++i) if (sector[i].count) layout[i].upload(tiles[i].tiles);
    if (c) ext.upload(external);
  }

  template<SchurStage stage>
  void operate(int target, const vector<const double*>& in, const vector<double*>& out,
               const double* scaled=nullptr, double* r=nullptr, Run* run=nullptr) {
    constexpr bool full_action = stage==SchurStage::full;
    constexpr bool init = stage==SchurStage::source;
    constexpr bool finish = stage==SchurStage::recover;
    constexpr bool image = stage==SchurStage::image;
    constexpr bool audit = stage==SchurStage::verify;
    constexpr bool edges = image || full_action || audit;
    if (in.size()!=7+parts.size() || in.size()!=out.size()) throw runtime_error("msmr_vectors");
    check(cudaSetDevice(Caspt2Device::current()));
    Data d=parts.at(0);
    d.e0=e.at(target);
    check(cudaMemsetAsync(bad.p,0,sizeof(int)));
    const auto h=blas.h;
    const auto N=CUBLAS_OP_N, T=CUBLAS_OP_T;
    if (audit) {
      run->energy.fill(0.);
      run->full=0.;
    }
    for (int i=0;i<7;++i) {
      auto s=sector[i];
      if (!s.count) continue;
      if (full_action || init) {
        check(cudaMemcpy(work,in[i],s.count*sizeof(double),cudaMemcpyHostToDevice));
        reorder<true><<<grid(layout[i].count,s.count),threads>>>(s,layout[i].p,work,sigma);
      }
      if (!init) joint_begin<<<blocks(s.count),threads>>>(d,i,s,sigma,dx,scaled,finish);
      if (audit) {
        // Y^T D x gives the ordered ket columns. Left multiplication
        // by W and S includes all bra,ket pairs. The mixed sectors'
        // exchange metric cancels its inverse in each diagonal block.
        // Y on the left restores the original common orthogonal rows.
        const auto& b=original[i];
        const int m=s.rank, n=s.count/m;
        auto raw=yr+s.offset, dst=sigma+s.offset;
        triples::gemm(h,T,N,m,n,m,1.,b.y,dx+s.offset,0.,raw);
        triples::gemm(h,N,N,m,n,m,1.,b.s,raw,0.,work);
        triples::gemm(h,N,N,m,n,m,1.,b.w,raw,0.,dst);
        joint_diagonal<false><<<blocks(s.count),threads>>>(d,i,s,scaled,work,sigma);
        triples::gemm(h,N,N,m,n,m,1.,b.y,dst,0.,raw);
        joint_diagonal<true><<<blocks(s.count),threads>>>(d,i,s,scaled,yr,sigma);
      }
      check(cudaGetLastError());
    }
    if (!finish) check(cudaMemsetAsync(yr,0,rows*sizeof(double)));
    const auto x=views(dx);
    auto y=views(yr);
    if (d.nc && edges) pairs::apply(h,d,x,y,work,false);
    const int c=d.nc, v=d.nv, cv=c*v;
    const double one=1.,zero=0.;
    const schur::Panel full{0,v};
    for (size_t i=0;i<parts.size();++i) {
      const auto& q=parts[i];
      // Pair-to-triple and AIRS links are per reference. The two mixed
      // tails are sums over all references, hence applied once.
      if (!c) {
        if (edges) triples::group<true,true>(h,q,x,y,work,nullptr);
        continue;
      }
      if (edges) {
        triples::group<true>(h,q,x,y,work,nullptr,i==0);
        triples::group<false>(h,q,x,y,work,nullptr,i==0);
      }
      auto physical=work, weighted=physical+square, H=weighted+square, m=H+square, sum=m+cv;
      if (!image) check(cudaMemcpy(physical,in[7+i],square*sizeof(double),cudaMemcpyHostToDevice));
      if (!init) {
        schur::forward(h,q,x,full,full,H);
        check(cublasDgemv(h,T,q.rxh,cv,&one,x.airs,q.rxh,q.v_airs_aibj,1,&zero,m,1));
      }
      if (full_action)
        joint_external<<<grid(ext.count,square),threads>>>(q,e[i]-d.e0,ext.p,physical,weighted,H,m);
      else
        joint_schur<stage><<<grid(ext.count,square),threads>>>(q,e[i]-d.e0,ext.p,physical,weighted,H,m,r);
      if (finish || full_action || audit) {
        joint_finite<<<blocks(int(square)),threads>>>(int(square),physical,bad.p);
        check(cudaGetLastError());
        check(cudaMemcpy(out[7+i],physical,square*sizeof(double),cudaMemcpyDeviceToHost));
      }
      if (finish) continue;
      if (audit) {
        double norm=0., dot=0.;
        check(cublasDnrm2(h,int(square),r,1,&norm));
        run->full=std::hypot(run->full,norm);
        joint_external_dx<<<grid(ext.count,square),threads>>>(q,e[i]-d.e0,ext.p,physical,r);
        joint_mix<<<blocks(int(square)),threads>>>(cv,c,r,H);
        check(cublasDdot(h,int(square),H,1,weighted,1,&dot));
        run->energy[7]+=2.*dot;
      } else joint_mix<<<blocks(int(square)),threads>>>(cv,c,weighted,H);
      check(cudaGetLastError());
      triples::gemm(h,T,N,q.rx,v*c*v,c,-1.,q.M_cx_arbi,H,1.,y.arbi);
      triples::gemm(h,T,T,q.rh,c*v*c,v, 1.,q.M_xa_airj,H,1.,y.airj);
      triples::gemm(h,N,N,cv,1,cv,1.,H,q.F_ca,0.,sum);
      triples::gemm(h,N,T,q.rxh,cv,1,1.,q.v_airs_aibj,sum,1.,y.airs);
    }
    for (int i=0;i<7;++i) {
      auto s=sector[i];
      if (!s.count) continue;
      if (!finish) joint_finish<<<blocks(s.count),threads>>>(i==1||i==2,s,sigma,yr);
      if (image || init) continue;
      if (audit) {
        // The Schur residual is dead by now. Reuse it for the original
        // source, and yr for the contravariant physical amplitudes.
        check(cudaMemcpy(work,in[i],s.count*sizeof(double),cudaMemcpyHostToDevice));
        reorder<true><<<grid(layout[i].count,s.count),threads>>>(s,layout[i].p,work,r);
        joint_energy<<<blocks(s.count),threads>>>(i==1||i==2,s,sigma,r,dx,yr);
        check(cublasDdot(h,s.count,yr+s.offset,1,r+s.offset,1,&run->energy[i]));
        continue;
      }
      joint_finite<<<blocks(s.count),threads>>>(s.count,sigma+s.offset,bad.p);
      reorder<false><<<grid(layout[i].count,s.count),threads>>>(s,layout[i].p,work,sigma);
      check(cudaGetLastError());
      check(cudaMemcpy(out[i],work,s.count*sizeof(double),cudaMemcpyDeviceToHost));
    }
    check(cudaGetLastError());
    if (image || init) return;
    if (audit) {
      double norm=0.;
      check(cublasDnrm2(h,int(rows),sigma,1,&norm));
      run->full=std::hypot(run->full,norm);
      if (!std::isfinite(run->full)) throw runtime_error("msmr_full_residual_nonfinite");
      for (double val:run->energy)
        if (!std::isfinite(val)) throw runtime_error("msmr_energy_nonfinite");
    }
    int invalid=0;
    bad.download(&invalid,1);
    if (invalid) throw runtime_error("msmr_nonfinite");
  }

  Run solve(int target,const vector<const double*>& rhs,const vector<double*>& out,
            int maxiter,double scale,double threshold) {
    check(cudaSetDevice(Caspt2Device::current()));
    if (maxiter<1 || !(scale>0.) || !(threshold>0.) || !std::isfinite(scale+threshold))
      throw runtime_error("msmr_invalid_solve");
    size_t avail,total;
    check(cudaMemGetInfo(&avail,&total));
    const size_t live=mem.count*sizeof(double)+metadata;
    Run run;
    run.workspace=(rows+(verify ? std::max(rows,square) : rows))*sizeof(double);
    if (capacity<=live || run.workspace>MemoryBudget{avail,total}.available(.8,capacity-live))
      throw runtime_error("msmr_iteration_budget");
    // Minimal residual on the right-preconditioned Schur equation. In
    // z=(D^2+eta^2)x coordinates the existing action scratch holds A P r.
    // Only z and the current residual persist, independent of subspace size.
    Buffer<> states(run.workspace/sizeof(double));
    auto z=states.p, r=states.p+rows;
    check(cudaMemsetAsync(z,0,rows*sizeof(double)));
    operate<SchurStage::source>(target,rhs,out);
    check(cudaMemcpyAsync(r,sigma,rows*sizeof(double),cudaMemcpyDeviceToDevice));
    const auto h=blas.h;
    const int n=int(rows);
    auto residual=[&] {
      double norm=0.;
      check(cublasDnrm2(h,n,r,1,&norm));
      if (!std::isfinite(norm)) throw runtime_error("msmr_iteration_nonfinite");
      return norm/scale;
    };
    double error=residual();
    int stalled=0;
    for (int k=0;k<maxiter && error>=threshold;++k) {
      operate<SchurStage::image>(target,rhs,out,r);
      double rr=0.,rw=0.;
      check(cublasDdot(h,n,sigma,1,sigma,1,&rr));
      check(cublasDdot(h,n,sigma,1,r,1,&rw));
      if (!(rr>0.) || !std::isfinite(rr) || !std::isfinite(rw/rr))
        throw runtime_error("msmr_iteration_breakdown");
      joint_step<<<blocks(n),threads>>>(n,rw/rr,z,r,sigma);
      check(cudaGetLastError());
      const double previous=error;
      error=residual();
      run.errors.push_back(error);
      stalled=error>.95*previous ? stalled+1 : 0;
      // Keep the best finite iterate when progress stalls. The caller
      // verifies it and only has maxiter-(k+1) steps for a correction.
      if (stalled>=3) break;
    }
    if (run.errors.empty()) run.errors.push_back(error);
    run.uploaded=(rows+2*square*parts.size())*sizeof(double);
    run.downloaded=(rows+square*parts.size())*sizeof(double);
    if (!verify) {
      operate<SchurStage::recover>(target,rhs,out,z);
      return run;
    }
    const auto start=Clock::now();
    double previous=0.;
    for (;;) {
      operate<SchurStage::verify>(target,rhs,out,z,r,&run);
      run.uploaded+=rows*sizeof(double);
      run.full/=scale;
      if (!run.corrections) run.first=run.full;
      // In these coordinates a diagonally preconditioned correction is
      // z <- z - R. The external amplitudes are recovered afresh, never
      // updated by the reduced residual. Count every correction against
      // maxiter, and return a stalled solve for the original host path.
      if (run.full<threshold || int(run.errors.size())+run.corrections>=maxiter ||
          error>=threshold || (run.corrections && run.full>=.95*previous)) break;
      previous=run.full;
      const double minus=-1.;
      check(cublasDaxpy(h,n,&minus,sigma,1,z,1));
      ++run.corrections;
      run.uploaded+=square*parts.size()*sizeof(double);
      run.downloaded+=square*parts.size()*sizeof(double);
    }
    Data d=parts.front();
    d.e0=e.at(target);
    for (int i=0;i<7;++i) {
      const auto s=sector[i];
      if (!s.count) continue;
      joint_begin<<<blocks(s.count),threads>>>(d,i,s,sigma,dx,z,true);
      reorder<false><<<grid(layout[i].count,s.count),threads>>>(s,layout[i].p,work,sigma);
      check(cudaGetLastError());
      check(cudaMemcpy(out[i],work,s.count*sizeof(double),cudaMemcpyDeviceToHost));
    }
    run.verify_seconds=std::chrono::duration<double>(Clock::now()-start).count();
    return run;
  }
};

Joint::Joint(Dimensions d, const vector<Slice>& parts, const Layout& layout,
             const vector<AibjTile>& ext,const Equation& original,size_t limit)
    : data_(new Storage(d,parts,layout,ext,original,limit)) {}
Joint::~Joint()=default;
size_t Joint::bytes() const { return data_->mem.count*sizeof(double)+data_->metadata; }
void Joint::apply(int target, const vector<const double*>& in, const vector<double*>& out) {
  data_->operate<SchurStage::full>(target,in,out);
}
Joint::Run Joint::solve(int target,const vector<const double*>& rhs,const vector<double*>& out,
                        int maxiter,double scale,double threshold) {
  return data_->solve(target,rhs,out,maxiter,scale,threshold);
}
} } }

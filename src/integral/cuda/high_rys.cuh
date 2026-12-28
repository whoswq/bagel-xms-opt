// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/integral/cuda/rys.cuh>

namespace bagel { namespace gpu { namespace high_rys {

// Use a block for one contracted triple. Even (gg|i) has 1053 spherical
// components. Share the three moment tables instead of replicating these
// tables and a fully unrolled Cartesian contraction in each thread.
struct Axis {
  double* m;
  int ni, nk;
  __device__ double& at(int i, int j, int k) const {
    return m[(j*ni+i)*nk+k];
  }

  // One warp builds the j=0 plane for all axes. Lanes with different
  // auxiliary powers k depend only on the preceding i planes.
  __device__ void seed(int lane, double x, double y, double xx, double yy, double xy) const {
    if (!lane) {
      at(0,0,0) = 1.;
      for (int k=1; k<nk; ++k)
        at(0,0,k) = y*at(0,0,k-1) + (k>1 ? (k-1)*yy*at(0,0,k-2) : 0.);
    }
    __syncwarp();
    for (int i=1; i<ni; ++i) {
      if (lane<nk)
        at(i,0,lane) = x*at(i-1,0,lane) + (i>1 ? (i-1)*xx*at(i-2,0,lane) : 0.)
                     + (lane ? lane*xy*at(i-1,0,lane-1) : 0.);
      __syncwarp();
    }
  }

  template<bool Gradient>
  __device__ double value(int i, int j, int k, bool active, bool second, double alpha, double ab) const {
    if (!Gradient || !active) return at(i,j,k);
    const double raised = at(i+1,j,k) + (second ? ab*at(i,j,k) : 0.);
    const double lower = second ? (j ? j*at(i,j-1,k) : 0.) : (i ? i*at(i-1,j,k) : 0.);
    return 2.*alpha*raised - lower;
  }
};

// The sparse terms and their order come from the same BAGEL transforms
// as Contract<A,B,C>. Differentiate before projecting each Cartesian term.
template<bool Gradient>
__device__ double spherical(const Axis* v, int a, int b, int c, int axis, bool second,
                            double alpha, const double* ab) {
  double result = 0.;
  for (int k=spherical_offsets[c]; k<spherical_offsets[c+1]; ++k) {
    const auto z = spherical_terms[k];
    double pair = 0.;
    for (int j=spherical_offsets[b]; j<spherical_offsets[b+1]; ++j) {
      const auto y = spherical_terms[j];
      double first = 0.;
      for (int i=spherical_offsets[a]; i<spherical_offsets[a+1]; ++i) {
        const auto x = spherical_terms[i];
        const double xyz = v[0].value<Gradient>(x.x,y.x,z.x,axis==0,second,alpha,ab[0])
                         * v[1].value<Gradient>(x.y,y.y,z.y,axis==1,second,alpha,ab[1])
                         * v[2].value<Gradient>(x.z,y.z,z.z,axis==2,second,alpha,ab[2]);
        first += x.factor*xyz;
      }
      pair += y.factor*first;
    }
    result += z.factor*pair;
  }
  return result;
}

template<bool Gradient>
__global__ void compute(const Shell* ao, const Primitive* ap, const Pair* pairs, const Shell* aux,
                        const Primitive* cp, int nc, size_t jobs, size_t first, double* dst,
                        size_t base, int ld, int q0, bool metric, const double* density, int nt) {
  const size_t job = first+blockIdx.x, ip = job/nc;
  const Pair pair = pairs[ip];
  const Shell a = ao[pair.a], b = ao[pair.b], c = aux[job%nc];
  const int na = 2*a.l+1, nb = 2*b.l+1, ns = 2*c.l+1, n = na*nb*ns;
  const int ni = a.l+b.l+1+int(Gradient), nk = c.l+1;
  const int stride = (b.l+1)*ni*nk, rank = (ni+c.l-1)/2+1;
  extern __shared__ double sums[];
  Axis v[] = {{sums+n,ni,nk},{sums+n+stride,ni,nk},{sums+n+2*stride,ni,nk}};
  const int tid = threadIdx.x, axis = blockIdx.y%3;
  const bool second = blockIdx.y>=3;
  for (int l=tid; l<n; l+=blockDim.x) sums[l] = 0.;
  double r2 = 0., ab[3];
  for (int d=0; d<3; ++d) {
    ab[d] = a.xyz[d]-b.xyz[d];
    r2 += sq(ab[d]);
  }
  const double line2 = metric || Gradient ? 0. : line_distance2(a,b,c);
  const double pm = a.minimum+b.minimum, abm = a.minimum*(metric ? 1. : b.minimum);
  const double min_overlap = Gradient ? 0. : exp(-r2*(a.minimum*b.minimum/pm));
  for (int ia=a.first; ia<a.first+a.count; ++ia)
    for (int ib=b.first; ib<b.first+b.count; ++ib) {
      const Primitive pa=ap[ia], pb=ap[ib];
      const double p=pa.exponent+pb.exponent, e=exp(-r2*(pa.exponent*pb.exponent/p));
      if (!Gradient && screen(bound(c.minimum,p,c.minimum*pa.exponent*(metric ? 1. : pb.exponent),e),
                              c.minimum,p,line2,true)) continue;
      double center[3], dist=0.;
      for (int d=0; d<3; ++d) {
        center[d] = (pa.exponent*a.xyz[d]+pb.exponent*b.xyz[d])/p;
        dist += sq(center[d]-c.xyz[d]);
      }
      for (int ic=c.first; ic<c.first+c.count; ++ic) {
        const Primitive pc=cp[ic];
        const double q=pc.exponent;
        if (!Gradient && screen(bound(q,pm,q*abm,min_overlap),q,pm,line2,false)) continue;
        const double t=p*q/(p+q)*dist;
        const double pref=2*pi*pi*sqrt(pi)*e/(p*q*sqrt(p+q))*pa.weight*pb.weight*pc.weight;
        for (int r=0; r<rank; ++r) {
          double u,w;
          wide_root(rank,t,r,u,w);
          const double h=u/(p+q);
          if (tid<32) {
            // Seven lanes suffice for s through i. Remaining lanes take
            // part in warp barriers without writing to the moment tables.
            constexpr int width=auxiliary_lmax+1;
            static_assert(3*width<=32, "auxiliary moments exceed one warp");
            const int d=min(tid/width,2);
            const double delta=(c.xyz[d]-center[d])*h;
            v[d].seed(tid-d*width,center[d]-a.xyz[d]+q*delta,-p*delta,
                      (1.-q*h)/(2*p),(1.-p*h)/(2*q),0.5*h);
          }
          __syncthreads();
          for (int j=1; j<=b.l; ++j) {
            const int size=(ni-j)*nk;
            for (int l=tid; l<3*size; l+=blockDim.x) {
              const int d=l/size, i=(l%size)/nk, k=l%nk;
              v[d].at(i,j,k) = v[d].at(i+1,j-1,k)+ab[d]*v[d].at(i,j-1,k);
            }
            __syncthreads();
          }
          for (int l=tid; l<n; l+=blockDim.x)
            sums[l] += (pref*w)*spherical<Gradient>(v,a.l*a.l+l/ns%na,b.l*b.l+l/ns/na,c.l*c.l+l%ns,
                                                  axis,second,second ? pb.exponent : pa.exponent,ab);
          __syncthreads();
        }
      }
    }
  if (!Gradient) {
    for (int l=tid; l<n; l+=blockDim.x) {
      const int i=l/ns%na, j=l/ns/na;
      if (pair.a==pair.b && i>j) continue;
      const int mu=a.offset+i, nu=b.offset+j;
      const size_t col = metric ? mu : triangle(max(mu,nu))+min(mu,nu)-base;
      dst[col*ld+(c.offset-q0)+l%ns] = sums[l];
    }
  } else {
    // Reuse the moment storage for warp sums. Every lane participates.
    double* partial=sums+n;
    for (int t=0; t<nt; ++t) {
      const double* q = density+((t*(jobs/nc)+ip)*na*nb)*ld+c.offset;
      double dot=0.;
      for (int l=tid; l<n; l+=blockDim.x) dot+=sums[l]*q[(l/ns)*ld+l%ns];
      for (int k=16; k>0; k/=2) dot+=__shfl_down_sync(0xffffffffu,dot,k);
      if (tid%32==0) partial[tid/32]=dot;
      __syncthreads();
      if (!tid) {
        double total=0.;
        for (int i=0; i<blockDim.x/32; ++i) total+=partial[i];
        dst[(t*6+blockIdx.y)*jobs+job]=total;
      }
      __syncthreads();
    }
  }
}

template<bool Gradient>
inline void launch(int key, const Shell* ao, const Primitive* ap, const Pair* pairs, const Shell* aux,
                   const Primitive* cp, int nc, size_t jobs, double* dst, size_t base, int ld, int q0,
                   bool metric, const double* density, int nt, cudaStream_t stream) {
  const int a=key/100, b=key/10%10, c=key%10;
  if (a>(metric ? auxiliary_lmax : primary_lmax) || b>(metric ? 0 : a) || c>auxiliary_lmax)
    throw runtime_error("Unsupported CUDA shell triple; use gpu.integrals=false");
  const int n=(2*a+1)*(2*b+1)*(2*c+1);
  const int threads=std::min(256,32*((n+31)/32));
  const int moments=3*(b+1)*(a+b+1+int(Gradient))*(c+1);
  const size_t bytes=(n+std::max(moments,threads/32))*sizeof(double);
  for (size_t start=0; start<jobs;) {
    const int count=std::min<size_t>(jobs-start,2147483647);
    compute<Gradient><<<dim3(count,Gradient ? 6 : 1),threads,bytes,stream>>>
        (ao,ap,pairs,aux,cp,nc,jobs,start,dst,base,ld,q0,metric,density,nt);
    check(cudaGetLastError());
    start+=count;
  }
}

} } } // namespace bagel::gpu::high_rys

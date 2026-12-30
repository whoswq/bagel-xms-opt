// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/cc/solver.h>
#include <src/cc/cc3.h>
#include <src/cc/cuda/cc3_gemm.cuh>
#include <src/cc/cuda/cc3_tensor.cuh>
#include <src/cc/triples_plan.h>
#include <src/util/cuda/runtime.cuh>
#include <iostream>
#include <type_traits>

namespace bagel { namespace cc { namespace cc3 {
namespace device_detail {
using gpu::check;
using triples_detail::Job;

constexpr int threads=256;
inline int grid(size_t n) { return std::min<size_t>(65535,(n+threads-1)/threads); }

// A slot is one *ordered* occupied triple. Six slots are a complete
// distinct orbit or two repeated orbits. With o>=2 the count is always
// divisible by six. The W storage becomes contravariant T3 in place.
struct Plan {
  size_t fixed,unit;
  int slots;
  Plan(const Layout& l,size_t words,int group=1) {
    const size_t o=l.o,v=l.v,vv=v*v,cube=v*vv;
    const size_t g=group,padded=((o+g-1)/g)*g,block=g*g*g;
    fixed=o*o*vv+o+o*v;
    if (g>1) fixed+=2*o*padded*vv+o*o*padded*v+(padded>o ? g*cube : 0);
    // Per slot: W, max(Z, feedback panels), ten pointers, one int3,
    // one packed or expanded Job, and one entry per occupied reduction list.
    unit=cube+std::max(g>1 ? cube : (cube+2)/3,o*vv+v)+10+2+5+o;
    static_assert(sizeof(double*)==8 && sizeof(int3)<=16 && sizeof(Job)<=40);
    const size_t target=std::max<size_t>(6*block,(size_t(256)<<20)/sizeof(double)/unit);
    const size_t cap=words>fixed ? (words-fixed)/unit : 0;
    const size_t batch=std::min<size_t>({target,cap,1020});
    const size_t total=padded*padded*padded-(g==1 ? o : 0);
    slots=batch>=total ? total : batch/(6*block)*(6*block);
  }
  size_t words() const { return slots ? fixed+slots*unit : 0; }
};

// For a width G, the two numerator products share this layout:
// W[j,i,a,b,k,c] = (bf|ai)' T[kj,cf] - (mj|ai)' T[mk,bc].
// Feedback uses U[k,j,i,a,b,c]. Its i axis widens both contractions.
template<class T> struct Pack {
  T *first,*second,*holes,*tail;
};

template<int G,class T>
__global__ void pack(int o,int v,int padded,const T* t2,const T* ovoo,
                     const T* vvvo,Pack<T> p) {
  const int vv=v*v;
  const size_t start=blockIdx.x*blockDim.x+threadIdx.x,step=gridDim.x*blockDim.x;
  for (size_t q=start;q<size_t(o)*padded*vv;q+=step) {
    const int c=q%v,b=q/v%v,k=q/vv%padded,m=q/vv/padded;
    p.first[q]=k<o ? t2[(k*o+m)*vv+b*v+c] : 0.;
    const size_t row=(size_t(k/G)*o+m)*v+b;
    p.second[(row*G+k%G)*v+c]=k<o ? t2[(m*o+k)*vv+b*v+c] : 0.;
  }
  for (size_t q=start;q<size_t(o)*padded*o*v;q+=step) {
    const int m=q%o,ia=q/o%(padded*v),j=q/o/(padded*v);
    p.holes[q]=ia<o*v ? ovoo[(ia*o+j)*o+m] : 0.;
  }
  if (padded>o) for (size_t q=start;q<size_t(G)*v*vv;q+=step) {
    const size_t r=size_t(padded-G)*v*vv+q;
    p.tail[q]=r<size_t(o)*v*vv ? vvvo[r] : 0.;
  }
}

template<class T> struct Batch {
  int o,v,pitch;
  const T *t2,*vvvo,*ovoo,*ovvv,*hole;
  T *raw,*tmp;
  T** ptr;
  int3* keys;
  Pack<T> p;
  T* paired=nullptr;
  const T* pairs=nullptr;

  template<int G>
  __device__ void bind(int tile,int i,int j,int k,int local) const {
    const int vv=v*v,base=tile*G*G*G;
    const size_t cube=size_t(v)*vv;
    const int a=local%G,b=local/G%G,c=local/(G*G);
    const int ii=G*i+a,jj=G*j+b,kk=G*k+c;
    const bool valid=ii<o && jj<o && kk<o;
    keys[base+local]=valid ? make_int3(ii,jj,kk) : make_int3(o,0,0);
    if (local<G) {
      const int s=tile*G+local;
      if constexpr (G==1) {
        ptr[s]=const_cast<T*>(t2)+(k*o+j)*vv;
        ptr[s+pitch]=const_cast<T*>(vvvo)+i*cube;
        ptr[s+2*pitch]=const_cast<T*>(t2)+k*vv;
        ptr[s+3*pitch]=const_cast<T*>(ovoo)+i*v*o*o+j*o;
      } else {
        const int padded=((o+G-1)/G)*G,y=min(j*G+local,o-1);
        ptr[s]=p.first+(size_t(y)*padded+k*G)*vv;
        ptr[s+pitch]=(i+1)*G<=o ? const_cast<T*>(vvvo)+i*G*cube : p.tail;
        ptr[s+2*pitch]=p.second+size_t(k*G)*o*vv;
        ptr[s+3*pitch]=p.holes+(size_t(y)*padded+i*G)*o*v;
      }
      ptr[s+4*pitch]=raw+size_t(s)*G*G*cube;
    }
    if (a==0) {
      const int s=(base+local)/G,y=min(jj,o-1),z=min(kk,o-1);
      ptr[s+5*pitch]=const_cast<T*>(hole)+(z*o+y)*o*v;
      ptr[s+7*pitch]=tmp+size_t(s)*o*G*vv;
      ptr[s+9*pitch]=raw+size_t(s)*G*cube;
      if constexpr (G==1 && std::is_same_v<T,float>) if (paired) {
        if (s%2==0) {
          ptr[s/2+6*pitch]=const_cast<T*>(ovvv)+z*cube;
          ptr[s/2+6*pitch+pitch/2]=ptr[s+9*pitch];
          ptr[s/2+8*pitch]=paired+size_t(s)*vv;
        }
        return;
      }
      ptr[s+6*pitch]=pairs ? const_cast<T*>(pairs)+size_t(z)*o*vv : const_cast<T*>(ovvv)+z*cube;
      ptr[s+8*pitch]=ptr[s+7*pitch]+y*G*vv;
    }
  }
};

// Rank the strictly decreasing triples first and the two equal-label
// cases last. Inverse tetrahedral/triangular ranks need no CPU job list.
template<int G,class T>
__global__ void jobs(Batch<T> x,int begin,int count,int strict,int total_strict,int repeated_jobs,Job* dst) {
  constexpr int width=G*G*G;
  const int index=blockIdx.x*blockDim.x+threadIdx.x;
  if (index>=count) return;
  const int q=index/width,local=index%width,groups=(x.o+G-1)/G;
  int i,j,k;
  if (q<strict) {
    int r=begin/6+q;
    i=2;
    for (int hi=groups;hi-i>1;) {
      const int m=(hi+i)/2;
      if (m*(m-1)*(m-2)/6<=r) i=m;
      else hi=m;
    }
    r-=i*(i-1)*(i-2)/6;
    j=1;
    for (int hi=i;hi-j>1;) {
      const int m=(hi+j)/2;
      if (m*(m-1)/2<=r) j=m;
      else hi=m;
    }
    k=r-j*(j-1)/2;
  } else if (q<strict+repeated_jobs) {
    const int r=(begin+6*strict-total_strict)/3+q-strict;
    const int repeated=r/(groups-1),rem=r%(groups-1);
    const int other=rem+(rem>=repeated);
    i=max(other,repeated);
    j=repeated;
    k=min(other,repeated);
  } else {
    i=j=k=begin+6*strict+3*repeated_jobs+q-strict-repeated_jobs-(groups*groups*groups-groups);
  }
  const int s=q+2*min(q,strict+repeated_jobs)+3*min(q,strict);
  Job job{i,j,k,{}};
  job.slot[0]=s;
  job.slot[1]=s+(j!=k);
  job.slot[2]=s+(i==j ? 0 : j==k ? 1 : 2);
  job.slot[3]=s+(i==j ? 1 : j==k ? 2 : 3);
  job.slot[4]=s+(q<strict ? 4 : i==j ? 2 : 1);
  job.slot[5]=s+(q<strict ? 5 : 2);
  if (i==k) for (int p=1;p<6;++p) job.slot[p]=s;
  // In complete distinct orbits, adjacent orientations can share the
  // same last occupied label and particle panel.
  if (x.paired) job=Job{i,j,k,{s,s+2,s+1,s+4,s+3,s+5}};
  x.template bind<G>(s,i,j,k,local);
  if (j!=k) x.template bind<G>(job.slot[1],i,k,j,local);
  if (i!=j) x.template bind<G>(job.slot[2],j,i,k,local);
  if (i!=j) x.template bind<G>(job.slot[3],j,k,i,local);
  if (j!=k) x.template bind<G>(job.slot[4],k,i,j,local);
  if (q<strict) x.template bind<G>(job.slot[5],k,j,i,local);
  if constexpr (G>1) {
    // A local permutation changes both the ordered tile and its offset.
    const int a=local%G,b=local/G%G,c=local/(G*G);
    job.i=i*G+a;
    job.j=j*G+b;
    job.k=k*G+c;
    const int offsets[]={local,a+G*(c+G*b),b+G*(a+G*c),b+G*(c+G*a),c+G*(a+G*b),c+G*(b+G*a)};
    #pragma unroll
    for (int p=0;p<6;++p) job.slot[p]=job.slot[p]*width+offsets[p];
  }
  dst[index]=job;
}

// One stable list per first occupied label. Every output element has a
// single writer even if many different triples contribute to it.
__global__ void lists(int o,int pitch,int n,const int3* keys,int* rows) {
  const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
  if (i>=o) return;
  int* row=rows+i*(pitch+1);
  int used=0;
  for (int start=0;start<n;start+=32) {
    const int s=start+lane;
    const unsigned mask=__ballot_sync(0xffffffffu,s<n && keys[s].x==i);
    if (mask & (1u<<lane)) row[1+used+__popc(mask & ((1u<<lane)-1))]=s;
    used+=__popc(mask);
  }
  if (!lane) row[0]=used;
}

// Form just one covariant cube per unordered triple. The hole and
// particle terms already share their destination and sign.
template<int G,class T>
__global__ void covariant(int o,int v,const Job* jobs,const double* eps,
                          const T* raw,T* tmp,double omega) {
  const Job job=jobs[blockIdx.y];
  const int cube=v*v*v;
  if constexpr (G>1)
    if (job.i>=o || job.i<job.j || job.j<job.k || job.i==job.k) return;
  const double eo=eps[job.i]+eps[job.j]+eps[job.k]+omega;
  const T* w[6];
  #pragma unroll
  for (int p=0;p<6;++p) {
    const int s=job.slot[p];
    const int ji=s/(G*G*G)*G*G+s%(G*G);
    w[p]=raw+size_t(ji)*G*cube+(s/(G*G)%G)*v;
  }
  T* out=tmp+size_t(blockIdx.y)*cube;
  for (unsigned q=blockIdx.x*blockDim.x+threadIdx.x;q<cube;q+=gridDim.x*blockDim.x) {
    const int a=q/(v*v),b=q/v%v,c=q%v;
    const int stride=v*G;
    const T t=w[0][(a*v+b)*stride+c]+w[1][(a*v+c)*stride+b]+w[2][(b*v+a)*stride+c]
                  +w[3][(b*v+c)*stride+a]+w[4][(c*v+a)*stride+b]+w[5][(c*v+b)*stride+a];
    out[q]=t/(eo-eps[o+a]-eps[o+b]-eps[o+c]);
  }
}

// Read the six assignments once, reuse their parity sums, then store
// all distinct ordered cubes coalesced. The two 3-cycles are inverses.
template<int G,class T>
__global__ void contravariant(int o,int v,const Job* jobs,const T* tmp,T* raw) {
  const Job job=jobs[blockIdx.y];
  const int cube=v*v*v;
  if constexpr (G>1) {
    if (job.i<job.j || job.j<job.k) return;
    if (job.i>=o || job.i==job.k) {
      for (unsigned q=blockIdx.x*blockDim.x+threadIdx.x;q<cube;q+=gridDim.x*blockDim.x)
        for (int p=0;p<6;++p) raw[size_t(job.slot[p])*cube+q]=0.;
      return;
    }
  }
  const T* z=tmp+size_t(blockIdx.y)*cube;
  T* u[6];
  #pragma unroll
  for (int p=0;p<6;++p) u[p]=raw+size_t(job.slot[p])*cube;
  for (unsigned q=blockIdx.x*blockDim.x+threadIdx.x;q<cube;q+=gridDim.x*blockDim.x) {
    const int a=q/(v*v),b=q/v%v,c=q%v;
    const T z0=z[q],z1=z[(a*v+c)*v+b],z2=z[(b*v+a)*v+c];
    const T z3=z[(b*v+c)*v+a],z4=z[(c*v+a)*v+b],z5=z[(c*v+b)*v+a];
    const T even=z0+z3+z4,odd=z1+z2+z5;
    const T e=even-T(2)*odd,d=odd-T(2)*even;
    u[0][q]=T(3)*z0+e;
    if (job.j!=job.k) u[1][q]=T(3)*z1+d;
    if (job.i!=job.j) u[2][q]=T(3)*z2+d;
    if (job.i!=job.j) u[3][q]=T(3)*z4+e;
    if (job.j!=job.k) u[4][q]=T(3)*z3+e;
    if (job.i!=job.j && job.j!=job.k) u[5][q]=T(3)*z5+d;
  }
}

template<class T>
__global__ void singles(int o,int v,const int3* keys,const T* ovov,const T* raw,T* result) {
  const int s=blockIdx.y,lane=threadIdx.x%32;
  const int a=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (a>=v) return;
  const int3 label=keys[s];
  // Simultaneous (j,b) <-> (k,c) leaves both U and (jb|kc) unchanged.
  // Keep one orientation of the pair and retain the diagonal half-weight.
  if (label.y<label.z) {
    if (!lane) result[s*v+a]=T(0);
    return;
  }
  const T* g=ovov+(label.z*o+label.y)*v*v; // [k,j,b,c] = (jb|kc)
  const T* u=raw+(size_t(s)*v+a)*v*v;
  T dot=0.;
  for (int bc=lane;bc<v*v;bc+=32) dot+=u[bc]*g[bc];
  for (int d=16;d;d/=2) dot+=__shfl_down_sync(0xffffffffu,dot,d);
  if (!lane) result[s*v+a]=label.y==label.z ? T(.5)*dot : dot;
}

template<int G,class T>
__global__ void gather(int o,int v,int pitch,const int* rows,const T* tmp,
                       const T* single,double* r1,double* acc,const int3* keys,const T* paired) {
  const int i=blockIdx.y,n=o*v*v;
  const int* row=rows+i*(pitch+1);
  if (!row[0]) return;
  for (unsigned q=blockIdx.x*blockDim.x+threadIdx.x;q<n;q+=gridDim.x*blockDim.x) {
    double d=acc[i*n+q];
    const int vv=v*v,l=q/vv,ab=q%vv;
    for (int p=1;p<=row[0];++p) {
      const int s=row[p];
      T value=tmp[((size_t(s/G)*o+l)*G+s%G)*vv+ab];
      if constexpr (G==1 && std::is_same_v<T,float>)
        if (paired && l==keys[s].y) value+=paired[size_t(s)*vv+ab];
      d+=value;
    }
    acc[i*n+q]=d;
    if (single && q<v) {
      double s=r1[i*v+q];
      for (int p=1;p<=row[0];++p) s+=single[row[p]*v+q];
      r1[i*v+q]=s;
    }
  }
}

// Sum the Q[ij,a,m] partials in stable slot order. The per-slot panel
// occupies the first o*v elements of the usual o*v*v scratch slab.
__global__ void gather_q(int o,int v,int pitch,const int* rows,const int3* keys,
                         const double* tmp,double* q) {
  const int i=blockIdx.y,n=o*o*v;
  const int* row=rows+i*(pitch+1);
  if (!row[0]) return;
  for (unsigned e=blockIdx.x*blockDim.x+threadIdx.x;e<n;e+=gridDim.x*blockDim.x) {
    const int j=e/(o*v),am=e%(o*v);
    double sum=q[size_t(i)*n+e];
    for (int p=1;p<=row[0];++p) {
      const int s=row[p];
      if (keys[s].y==j) sum+=tmp[size_t(s)*o*v*v+am];
    }
    q[size_t(i)*n+e]=sum;
  }
}

__global__ void finish(int o,int v,const double* acc,double* r2) {
  const int vv=v*v;
  for (unsigned q=blockIdx.x*blockDim.x+threadIdx.x;q<o*o*vv;q+=gridDim.x*blockDim.x) {
    const int ij=q/vv,ji=(ij%o)*o+ij/o,ab=q%vv,ba=(ab%v)*v+ab/v;
    r2[q]+=(2.*(acc[q]+acc[ji*vv+ba])+(acc[ij*vv+ba]+acc[ji*vv+ab]))/3.;
  }
}

template<class T> struct Direction {
  const T *t2=nullptr,*vvvo=nullptr,*ovoo=nullptr;
  double omega=0.;
  double* z=nullptr;
  bool reuse=false,prime=false;
  double* q=nullptr;
  const double *pairs=nullptr,*direction=nullptr;
};

using Response=Direction<double>;

// Reuse the numerator pointer lists and accumulate the R1 contribution
// into the R2 numerator before the simultaneous permutations.
template<class T>
__global__ void rebind(int n,int pitch,int o,int v,const int3* keys,Direction<T> f,T** ptr) {
  const int s=blockDim.x*blockIdx.x+threadIdx.x;
  if (s>=n) return;
  const int3 a=keys[s];
  const int vv=v*v;
  ptr[s]=const_cast<T*>(f.t2)+(a.z*o+a.y)*vv;
  ptr[s+pitch]=const_cast<T*>(f.vvvo)+a.x*v*vv;
  ptr[s+2*pitch]=const_cast<T*>(f.t2)+a.z*vv;
  ptr[s+3*pitch]=const_cast<T*>(f.ovoo)+a.x*v*o*o+a.y*o;
}

// Trial batches write only to scratch. They cover all four contractions,
// both permutations, and deterministic reduction on the actual operands.
template<int G,class T=double>
inline double execute(cublasHandle_t handle,const Layout& l,const double* eps,
    const T* t2,const T* ovov,const T* vvvo,const T* ovoo,
    const T* ovvv,const T* ooov,double* r1,double* r2,
    double* work,size_t words,bool report,bool trial,bool compact=false,int sample=0,bool pair=false,
    Direction<T> f={},double* integer=nullptr) {
  const Plan plan(l,words,G);
  const int o=l.o,v=l.v,vv=v*v,cube=vv*v,pitch=plan.slots;
  constexpr int width=G*G*G;
  const int groups=(o+G-1)/G,padded=G*groups,distinct=groups*(groups-1)*(groups-2);
  const int nonuniform=groups*groups*groups-groups,total=G==1 ? nonuniform : groups*groups*groups;
  if (!pitch) throw std::length_error("CC3 insufficient device scratch");
  if (report)
    std::cout<<"CC3_ROUTE backend=gpu order=occupied group="<<G
             <<" arithmetic="<<(integer ? "int8_split":"fp64")<<" slots="<<pitch
             <<" compact="<<compact<<" triples="<<o*o*o-o<<" padded="<<padded<<" batches="<<(total*width+pitch-1)/pitch
             <<" workspace_bytes="<<plan.words()*sizeof(double)<<std::endl;
  double* acc=work;
  T* raw=reinterpret_cast<T*>(acc+l.n);
  Pack<T> packed{};
  if constexpr (G>1) {
    const size_t slab=size_t(o)*padded*vv;
    packed={raw,raw+slab,raw+2*slab,raw+2*slab+size_t(o)*o*padded*v};
    pack<G><<<grid(slab),threads>>>(o,v,padded,t2,ovoo,vvvo,packed);
    check(cudaGetLastError());
    raw=packed.tail+(padded>o ? size_t(G)*cube : 0);
  }
  // Metadata is word-aligned even with odd-sized single precision panels.
  double* workspace=work+plan.fixed-o+size_t(pitch)*cube;
  auto ptr=reinterpret_cast<T**>(workspace);
  auto keys=reinterpret_cast<int3*>(workspace+10*pitch);
  auto table=reinterpret_cast<Job*>(workspace+12*pitch);
  auto rows=reinterpret_cast<int*>(workspace+17*pitch);
  T* tmp=reinterpret_cast<T*>(workspace+17*pitch+o*(pitch+1));
  Batch<T> x{o,v,pitch,t2,vvvo,ovoo,ovvv,ooov,raw,tmp,ptr,keys,packed};
  if constexpr (G==1 && std::is_same_v<T,double>) if (f.q && !f.reuse) {
    x.pairs=f.pairs;
    check(cudaMemsetAsync(f.q,0,sizeof(double)*o*o*o*v));
  }
  check(cudaMemsetAsync(acc,0,sizeof(double)*(o*o*vv+o*v)));
  const T one=1.,zero=0.,minus=-1.;
  constexpr auto gemm=[] {
    if constexpr (std::is_same_v<T,double>) return cublasDgemmBatched;
    else return cublasSgemmBatched;
  }();
  auto product=[&](bool trans,int m,int n,int k,T alpha,T** a,int lda,T** b,int ldb,
                   T beta,T** c,int count) {
    if constexpr (G==1) {
      if constexpr (std::is_same_v<T,double>) {
        if (integer && trans && m==v && (n==vv || n==v))
          return tensor::product(m,n,k,a,b,c,count,beta!=0.,integer);
        if (compact) {
          if (trans) return narrow<true>(m,n,k,alpha,a,lda,b,ldb,beta,c,count);
          return narrow<false>(m,n,k,alpha,a,lda,b,ldb,beta,c,count);
        }
      } else if (compact && trans && m==vv && n==o) {
        return narrow<true>(m,n,k,alpha,a,lda,b,ldb,beta,c,count);
      }
    }
    check(gemm(handle,trans ? CUBLAS_OP_T:CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,
               &alpha,a,lda,b,ldb,&beta,c,m,count));
  };
  for (int begin=0;begin<total;begin+=pitch/width) {
    const int cap=trial && G==1 && sample ? std::min(sample,pitch) : pitch;
    const int tiles=std::min(cap/width,total-begin),n=tiles*width;
    const int strict=std::max(0,std::min(tiles,distinct-begin))/6;
    const int repeated=std::max(0,std::min(tiles,nonuniform-begin)-6*strict)/3;
    const int count=(tiles-5*strict-2*repeated)*width;
    // FP32 has two floats for each planned FP64 word. One extra v*v
    // panel per slot fits after the o*v*v hole and v singles entries.
    if constexpr (G==1 && std::is_same_v<T,float>)
      x.paired=pair && 6*strict==n ? tmp+size_t(n)*(o*vv+v) : nullptr;
    jobs<G><<<grid(count),threads>>>(x,begin,count,strict,distinct,repeated,table);
    check(cudaGetLastError());
    lists<<<grid(o*32),threads>>>(o,pitch,n,keys,rows);
    check(cudaGetLastError());
    const dim3 blocks(grid(cube),count);
    T* z=tmp;
    if constexpr (G==1 && std::is_same_v<T,double>) if (f.z) {
      // Complete orbits always precede repeated ones, including across
      // batch boundaries. The offset is independent of the batch size.
      const int rank=std::min(begin,distinct)/6+std::max(0,begin-distinct)/3;
      z=f.z+size_t(rank)*cube;
    }
    if (!f.reuse || !f.z) {
      product(true,G*v,G*vv,v,one,ptr,v,ptr+pitch,v,zero,ptr+4*pitch,n/(G*G));
      product(false,G*vv,G*v,o,minus,ptr+2*pitch,(G==1 ? o : G)*vv,
              ptr+3*pitch,(G==1 ? o*o : o),one,ptr+4*pitch,n/(G*G));
      if constexpr (G==1) if (f.t2) {
        rebind<<<grid(n),threads>>>(n,pitch,o,v,keys,f,ptr);
        check(cudaGetLastError());
        product(true,v,vv,v,one,ptr,v,ptr+pitch,v,one,ptr+4*pitch,n);
        product(false,vv,v,o,minus,ptr+2*pitch,o*vv,ptr+3*pitch,o*o,one,ptr+4*pitch,n);
      }
      covariant<G><<<blocks,threads>>>(o,v,table,eps,raw,z,f.omega);
      check(cudaGetLastError());
    }
    contravariant<G><<<blocks,threads>>>(o,v,table,z,raw);
    check(cudaGetLastError());
    if constexpr (G==1 && std::is_same_v<T,double>) if (f.q && !f.reuse) {
      // d(db|kc)' = -sum_m R[m,d] (mb|kc). Contract the fixed pair
      // integral with ground U now, then multiply by each new direction.
      product(true,o,v,vv,one,ptr+6*pitch,vv,ptr+9*pitch,vv,zero,ptr+7*pitch,n);
      gather_q<<<dim3(grid(o*o*v),o),threads>>>(o,v,pitch,rows,keys,tmp,f.q);
      check(cudaGetLastError());
    }
    if (f.prime) continue;
    // tmp[k,j,l,i,a,b] = U[abc] (delta[j,l] F[kc]/2 - (jl|kc)').
    // Add U[abc] (db|kc)' to l=j, either directly or at gather time.
    product(true,G*vv,o,v,minus,ptr+9*pitch,v,ptr+5*pitch,v,zero,ptr+7*pitch,n/G);
    if (x.paired)
      product(true,v,2*v,vv,one,ptr+6*pitch,vv,ptr+6*pitch+pitch/2,vv,zero,ptr+8*pitch,n/2);
    else if (!f.q)
      product(true,v,G*v,vv,one,ptr+6*pitch,vv,ptr+9*pitch,vv,one,ptr+8*pitch,n/G);
    // The derivative of (jb|kc) is identically zero.
    T* single=ovov ? tmp+size_t(n)*o*vv : nullptr;
    if (single) {
      singles<<<dim3(grid(v*32),n),threads>>>(o,v,keys,ovov,raw,single);
      check(cudaGetLastError());
    }
    gather<G><<<dim3(grid(o*vv),o),threads>>>(o,v,pitch,rows,tmp,single,trial ? acc+o*o*vv : r1,acc,keys,x.paired);
    check(cudaGetLastError());
    if (trial) return double(total*width)/n;
  }
  if (f.prime) return 0.;
  if constexpr (G==1 && std::is_same_v<T,double>) if (f.q)
    check(cublasDgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,v,o*o*v,o,&minus,
                      f.direction,v,f.q,o,&one,acc,v));
  finish<<<grid(o*o*vv),threads>>>(o,v,acc,r2);
  check(cudaGetLastError());
  return 0.;
}
} // namespace device_detail

inline size_t response_prefix(const Layout& l) { return panel_words(l)+response_extra(l); }

inline size_t gpu_sigma_words(const Layout& l,size_t budget) {
  const size_t prefix=response_prefix(l);
  if (budget<prefix+dress_words(l)) return 0;
  const size_t batch=device_detail::Plan(l,budget-prefix).words();
  return batch ? prefix+std::max(batch,dress_words(l)) : 0;
}

// The cache belongs to one converged ground state and one integral set.
// Keep Q[ij,a,m] and, when it fits, one unshifted FP64 Z cube per
// unordered, nonuniform occupied triple. Q alone still saves a v^4 term.
struct GroundCache {
  gpu::Buffer<> data;
  bool ready=false;

  static size_t q_words(const Layout& l) { return l.o*l.o*l.o*l.v; }
  static size_t words(const Layout& l) {
    if (l.o<2 || l.v<2) return 0;
    return q_words(l)+(l.o*(l.o-1)*(l.o-2)/6+l.o*(l.o-1))*l.v*l.v*l.v;
  }
  size_t prepare(const Layout& l,size_t budget) {
    ready=false;
    data.clear();
    if (!words(l)) return 0;
    for (size_t need:{words(l),q_words(l)}) {
      if (need>budget) continue;
      try { data.resize(need); break; }
      catch (const std::runtime_error&) {
        if (cudaGetLastError()!=cudaErrorMemoryAllocation) throw;
      }
    }
    return data.count;
  }
  device_detail::Response bind(const Layout& l,const Panels& p,const double* u) const {
    device_detail::Response f;
    f.z=data.count>q_words(l) ? data.p : nullptr;
    f.q=data.p+(data.count-q_words(l));
    f.pairs=p.pairs;
    f.direction=u;
    f.reuse=ready;
    return f;
  }
};

// Populate before a paired precision trial so both timings use the same cache.
// A native search without a trial may populate as part of its first action.
template<class Backend>
void prime_ground(Backend& B,cublasHandle_t h,const Layout& l,const double* g,
                  const double* t,double* work,size_t words,bool compact,GroundCache& cache) {
  if (cache.ready || !cache.data.p) return;
  if (!gpu_sigma_words(l,words)) throw std::length_error("CC3 insufficient device response scratch");
  const Panels p(l,work);
  dress(B,l,g,t,p);
  auto ground=cache.bind(l,p,nullptr);
  ground.prime=true;
  device_detail::execute<1,double>(h,l,g,t+l.x,nullptr,p.vvvo,p.ovoo,p.ovvv,p.ooov,
      nullptr,nullptr,work+response_prefix(l),words-response_prefix(l),false,false,
      compact,0,false,ground);
  cache.ready=true;
}

// Only the inexact search may use SGEMM. The DF transform uses
// the ordinary CC precision policy. Denominators and sums over occupied
// triples are always computed in FP64.
// With the canonical gap > 1e-10 and dense LP64 extents, this bound
// leaves headroom for the two successive products and their spin sums.
__global__ void convert(size_t n,const double* src,float* dst,int* reject) {
  for (size_t k=blockDim.x*blockIdx.x+threadIdx.x;k<n;k+=gridDim.x*blockDim.x) {
    const double x=src[k];
    if (!(fabs(x)<=1024.)) atomicExch(reject,1);
    dst[k]=float(x);
  }
}

// Only the shifted response is eligible for a single precision search.
// Ground feedback and the persistent result are kept in double precision.
inline size_t shifted_words(const Layout& l) {
  // The shifted action uses only the numerator derivative, not the
  // projection derivative already applied to ground T3 in FP64.
  return 1+(panel_words(l)+numerator_words(l)+1)/2+l.x*l.x;
}

template<class Backend>
bool gpu_sigma(Backend& B,cublasHandle_t h,const Layout& l,const double* g,
               const double* t,const double* u,double omega,double* s,double* work,
               size_t words,bool compact,double* integer=nullptr,GroundCache* cache=nullptr,
               double* single=nullptr) {
  if (!gpu_sigma_words(l,words)) throw std::length_error("CC3 insufficient device response scratch");
  const Panels p(l,work),d=p.tangent(l);
  response(B,l,g,t,u,p,d);
  const auto budget=words-response_prefix(l);
  device_detail::Response ground;
  if (cache && cache->data.p && (cache->ready || !integer)) ground=cache->bind(l,p,u);
  device_detail::execute<1,double>(h,l,g,t+l.x,nullptr,p.vvvo,p.ovoo,d.ovvv,d.ooov,
      s,s+l.x,d.scratch,budget,false,false,compact,0,false,ground,integer);
  if (ground.q) cache->ready=true;
  if (single) {
    using namespace device_detail;
    auto bad=reinterpret_cast<int*>(single);
    float* panel=reinterpret_cast<float*>(single+1);
    float* delta=panel+panel_words(l);
    float* t2=delta+numerator_words(l);
    float* u2=t2+l.x*l.x;
    check(cudaMemsetAsync(bad,0,sizeof(int)));
    convert<<<grid(panel_words(l)),threads>>>(panel_words(l),p.pairs,panel,bad);
    convert<<<grid(numerator_words(l)),threads>>>(numerator_words(l),d.vvvo,delta,bad);
    for (auto item:{std::pair<const double*,float*>{t+l.x,t2},{u+l.x,u2}})
      convert<<<grid(l.x*l.x),threads>>>(l.x*l.x,item.first,item.second,bad);
    check(cudaGetLastError());
    int reject;
    check(cudaMemcpy(&reject,bad,sizeof(int),cudaMemcpyDeviceToHost));
    gpu::device_traffic().d2h+=sizeof(int);
    if (reject) return false;
    auto view=[&](double* a) { return panel+(a-p.pairs); };
    execute<1,float>(h,l,g,u2,panel,view(p.vvvo),view(p.ovoo),view(p.ovvv),view(p.ooov),
                     s,s+l.x,d.scratch,budget,false,false,l.o<=16,0,false,
                     {t2,delta,delta+(d.ovoo-d.vvvo),omega});
    return true;
  }
  device_detail::execute<1>(h,l,g,u+l.x,p.pairs,p.vvvo,p.ovoo,p.ovvv,p.ooov,
                            s,s+l.x,d.scratch,budget,false,false,compact,0,false,
                            {t+l.x,d.vvvo,d.ovoo,omega},integer);
  return true;
}

inline int candidate(const Layout& l,size_t words) {
  // Skip two-way tuning when one or two direct batches cover the
  // molecule. In that regime the probes can cost several iterations.
  if (l.o>=6 && l.v>=24 && l.o*l.o*l.o-l.o>2*size_t(device_detail::Plan(l,words).slots)) {
    for (int g:{3,2}) {
      const size_t padded=(l.o+g-1)/g*g;
      if ((padded-l.o)*10>l.o) continue;
      const auto bytes=device_detail::Plan(l,words,g).words()*sizeof(double);
      if (bytes && bytes<=(size_t(2)<<30)) return g;
    }
  }
  return 1;
}
inline size_t gpu_words(const Layout& l,size_t budget_words) {
  if (l.o<2 || l.v<2) return 1;
  const size_t direct=device_detail::Plan(l,budget_words).words();
  const int g=candidate(l,budget_words);
  return g==1 ? direct : std::max(direct,device_detail::Plan(l,budget_words,g).words());
}

struct Route {
  int group=1;
  bool compact=false;
  bool split=false;
};

inline void gpu_residual(cublasHandle_t handle,const Layout& l,const double* eps,
    const double* t2,const double* ovov,const double* vvvo,const double* ovoo,
    const double* ovvv,const double* ooov,double* r1,double* r2,
    double* work,size_t words,bool first,Route& route,double* ms=nullptr,double* integer=nullptr) {
  using namespace device_detail;
  if (l.o<2 || l.v<2) return;
  auto run=[&](Route r,bool trial,int sample=0) {
    const int g=r.group;
    const auto fn=g==3 ? execute<3,double> : g==2 ? execute<2,double> : execute<1,double>;
    return fn(handle,l,eps,t2,ovov,vvvo,ovoo,ovvv,ooov,r1,r2,work,words,first && !trial,
              trial,r.compact,sample,false,{},r.split ? integer+l.n : nullptr);
  };
  if (first) {
    route={};
    const int test=candidate(l,words);
    if (test>1 || (l.v>=16 && l.x>=128)) {
      // Benchmark complete permutation orbits. Limit the first-batch
      // probes to enough blocks for the last (v x v) product.
      const int sample=6*((96*1024+6*l.v*l.v-1)/(6*l.v*l.v));
      auto measure=[&](Route r) {
        run(r,true,6);
        check(cudaStreamSynchronize(nullptr));
        const auto start=gpu::Clock::now();
        const double scale=run(r,true,sample);
        check(cudaStreamSynchronize(nullptr));
        return scale*std::chrono::duration<double,std::milli>(gpu::Clock::now()-start).count();
      };
      const double direct=measure({1,false}),compact=measure({1,true});
      if (compact<.97*direct) route.compact=true;
      // The compact trial left one complete set of ordered triples in
      // the accumulator. Validate the same set before trusting INT8.
      if (integer && route.compact) {
        const double minus=-1.;
        double norm,error;
        check(cublasDcopy(handle,l.n,work,1,integer,1));
        const double split=measure({1,true,true});
        check(cublasDnrm2(handle,l.n,integer,1,&norm));
        check(cublasDaxpy(handle,l.n,&minus,work,1,integer,1));
        check(cublasDnrm2(handle,l.n,integer,1,&error));
        gpu::device_traffic().d2h+=2*sizeof(double);
        route.split=norm>0 && std::isfinite(norm) && std::isfinite(error)
                    && error<=1.e-12*norm && split<.95*compact;
        std::cout<<"CC3_TENSOR estimate_ms="<<split<<" reference="<<norm
                 <<" difference="<<error<<" selected="<<route.split<<std::endl;
      }
      const double grouped=!route.split && test>1 && compact>=.7*direct ? measure({test,false}) : 0.;
      if (grouped>0 && grouped<.97*std::min(direct,compact)) route={test,false};
      std::cout<<"CC3_TRIAL group="<<test<<" direct_est_ms="<<direct
               <<" compact_est_ms="<<compact<<" grouped_est_ms="<<grouped
               <<" selected="<<route.group<<" compact="<<route.compact<<std::endl;
    }
  }
  if (ms) {
    check(cudaStreamSynchronize(nullptr));
    const auto start=gpu::Clock::now();
    run(route,false);
    check(cudaStreamSynchronize(nullptr));
    *ms=std::chrono::duration<double,std::milli>(gpu::Clock::now()-start).count();
  } else run(route,false);
}

} } } // namespace bagel::cc::cc3

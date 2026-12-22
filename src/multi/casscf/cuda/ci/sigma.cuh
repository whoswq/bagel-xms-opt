// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu. The integral convention is that of csf_sigma::Operator:
// B_A = S_A c, W = B V/2, Hc = B h + sum_A S_A W_A.
#pragma once
namespace ci_sigma {

struct Csr {
  const uint32_t* off;
  const uint32_t* col;
  const double* val;
};

// Build a second CSR for [ S_0 | S_1 | ... ]. Each output CSF can gather
// its own W entries in ascending pair order without atomics or zero rows.
__global__ void pack_rows(int rows,int pairs,Csr s,const uint32_t* row_off,
                          uint32_t* col,double* val) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  uint32_t pos=row_off[i];
  for (int a=0;a<pairs;++a) {
    const int r=a*rows+i;
    for (uint32_t k=s.off[r];k<s.off[r+1];++k,++pos) {
      col[pos]=a*rows+s.col[k];
      val[pos]=s.val[k];
    }
  }
}

// H_ii = sum_a h_a S_a(ii) + 1/2 sum_abj S_a(ij) V_ab S_b(ij).
// Include cross terms even if multiple different generators reach the
// same column. The links and two-electron integrals are symmetric.
__global__ void diagonal(int rows,int pairs,Csr s,const double* h,const double* v,double* dst,
                         unsigned char* check_offdiag) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows) return;
  const uint32_t begin=s.off[i],end=s.off[i+1];
  // The link indices are fixed across orbital updates. The first diagonal
  // checks every pair. Once a row has proved its non-self targets unique,
  // only the self target can contribute cross terms in subsequent calls.
  const bool full=check_offdiag[i]!=0;
  bool repeated=false;
  // Only self links need cross terms on a certified row. Their encounter
  // order is also the order of the original inner sum. If the small list
  // fills, use the complete scan for every remaining self link.
  constexpr int capacity=16;
  uint32_t self[capacity];
  int used=0;
  double d=0.;
  for (uint32_t k=begin;k<end;++k) {
    const uint32_t a=s.col[k]/rows,j=s.col[k]-a*rows;
    const double vk=s.val[k];
    if (j==i) d+=vk*h[a];
    d+=.5*vk*vk*v[a*pairs+a];
    if (!full && j!=i) continue;
    if (!full && used<capacity) {
      for (int t=0;t<used;++t) {
        const uint32_t l=self[t],b=s.col[l]/rows;
        d+=vk*v[a*pairs+b]*s.val[l];
      }
      self[used++]=k;
      continue;
    }
    for (uint32_t l=begin;l<k;++l) {
      const uint32_t b=s.col[l]/rows;
      if (s.col[l]-b*rows==j) {
        repeated|=j!=i;
        d+=vk*v[a*pairs+b]*s.val[l];
      }
    }
  }
  if (full) check_offdiag[i]=repeated;
  dst[i]=d;
}

__global__ void pack_h(int pairs,const double* h,double* extra) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<pairs) extra[i]=2.*h[i];
}

__global__ void pack_trials(int rows,int nvec,const double* c,double* packed) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<rows) packed[i*nvec+blockIdx.y]=c[blockIdx.y*rows+i];
}

// Schur keeps reference pairs root-major for transition RDMs. Pack them
// into the regular interleaved Sigma workspace and use the otherwise idle
// trial buffer for [dV | 2 dh]. The current Hamiltonian remains untouched.
template<int Count>
__global__ void pack_derivative(int rp,int pairs,const double* ref,const double* dh,
                                const double* dv,double* packed,double* panel) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,pp=pairs*pairs;
  if (i<rp*Count) packed[i]=ref[i/Count+rp*(i%Count)];
  if (i<pp) panel[i]=dv[i];
  else if (i<pp+pairs) panel[i]=2.*dh[i-pp];
}

// External pair buffers use (rows,pairs,roots) in column-major order.
// Internal batches interleave roots (roots,rows,pairs) so adjacent lanes
// gather contiguous values for each indirect access and share CSR indices.
template<bool Interleaved>
__global__ void prepare(int rows,int rp,int nvec,Csr s,const double* c,double* b) {
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rp*nvec) return;
  const uint32_t r=Interleaved ? i/nvec : i%rp;
  const uint32_t base=Interleaved ? i-r*nvec : (i/rp)*rows;
  const int stride=Interleaved ? nvec : 1;
  double value=0.;
  for (uint32_t k=s.off[r];k<s.off[r+1];++k)
    value+=s.val[k]*c[base+stride*s.col[k]];
  b[i]=value;
}

template<bool Interleaved>
__global__ void reduce(int rows,int rp,int nvec,Csr s,const double* w,double* out,
                       const double* b=nullptr,const double* h=nullptr) {
  const uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows*nvec) return;
  const uint32_t r=Interleaved ? i/nvec : i%rows;
  const uint32_t lane=Interleaved ? i-r*nvec : i/rows;
  const uint32_t base=Interleaved ? lane : lane*rp;
  const int stride=Interleaved ? nvec : 1;
  double sum=0.;
  if (Interleaved) sum=w[rp*nvec+i]; // final GEMM column = B h
  else if (h)
    for (int k=0;k<rp;k+=rows) sum+=b[base+k+r]*h[k/rows];
  const uint32_t end=s.off[r+1];
  #pragma unroll 4
  for (uint32_t k=s.off[r];k<end;++k)
    sum+=s.val[k]*w[base+stride*s.col[k]];
  out[lane*rows+r]=sum;
}

// The vertical CSR usually has 0-2 entries per row. Use aligned pairs
// of roots for even batch sizes so one load of an index and coefficient
// feeds two FP64 products. Odd batches keep a scalar stride.
template<int Count>
struct Batch {
  static constexpr bool paired=Count%2==0;
  static constexpr int width=paired ? Count/2 : Count;

  __device__ static void add(double2& acc,double val,const double* x,int index) {
    if constexpr (paired) {
      const double2 u=reinterpret_cast<const double2*>(x)[index];
      acc.x+=val*u.x;
      acc.y+=val*u.y;
    } else {
      acc.x+=val*x[index];
    }
  }
};

template<int Count>
__global__ void prepare_short(int rp,Csr s,const double* __restrict__ c,double* __restrict__ b) {
  using B=Batch<Count>;
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rp*B::width) return;
  const int row=i/B::width,lane=i%B::width;
  double2 sum={0.,0.};
  const uint32_t end=s.off[row+1];
  #pragma unroll 2
  for (uint32_t k=s.off[row];k<end;++k)
    B::add(sum,s.val[k],c,B::width*s.col[k]+lane);
  if constexpr (B::paired) reinterpret_cast<double2*>(b)[i]=sum;
  else b[i]=sum.x;
}

// Each warp owns a horizontal CSR row. A group of lanes loads all
// roots of one nonzero contiguously. Other groups traverse the same
// row in parallel, then add their contributions in a fixed order.
template<int Count>
__global__ void reduce_warp(int rows,int rp,Csr s,const double* __restrict__ w,
                            double* __restrict__ out) {
  using B=Batch<Count>;
  constexpr int group=B::width<=1 ? 1 : B::width<=2 ? 2 : B::width<=4 ? 4 : 8;
  const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (row>=rows) return;
  const int lane=threadIdx.x%32,root=lane%group;
  double2 sum={0.,0.};
  if (root<B::width) {
    const uint32_t end=s.off[row+1];
    #pragma unroll 4
    for (uint32_t k=s.off[row]+lane/group;k<end;k+=32/group)
      B::add(sum,s.val[k],w,B::width*s.col[k]+root);
  }
  #pragma unroll
  for (int step=16;step>=group;step/=2) {
    sum.x+=__shfl_down_sync(0xffffffffu,sum.x,step);
    if constexpr (B::paired) sum.y+=__shfl_down_sync(0xffffffffu,sum.y,step);
  }
  if (lane<B::width) {
    const int state=B::paired ? 2*root : root;
    const double* one=w+(rp+row)*Count;
    out[row+state*rows]=sum.x+one[state];
    if constexpr (B::paired) out[row+(state+1)*rows]=sum.y+one[state+1];
  }
}

// A narrow output strip per thread keeps B coalesced and broadcasts
// [V | 2h] through the read-only cache. No padding of the input or copies
// of the integral panel are required, including for the last strip.
constexpr int strip=8;
__global__ void tiled_multiply(int m,int p,const double* __restrict__ b,int ldb,
                               const double* __restrict__ v,double* __restrict__ w) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,base=blockIdx.y*strip;
  if (row>=m) return;
  double sums[strip]={};
  #pragma unroll 2
  for (int k=0;k<p;++k) {
    const double x=b[row+size_t(k)*ldb];
    #pragma unroll
    for (int j=0;j<strip;++j) sums[j]+=x*v[k+p*min(base+j,p)];
  }
  #pragma unroll
  for (int j=0;j<strip;++j)
    if (base+j<=p) w[row+size_t(base+j)*m]=.5*sums[j];
}

// For a diagonal orbital pair d, S_d is diagonal in the CSF basis, so
// B_id = n_id c_i. Eliminate those pairs from both dimensions of B V.
// For every integral update, cache F_ia = sum_d n_id V_da / 2 and
// G_ia = h_a + sum_d n_id V_ad / 2. Do not assume bitwise symmetry of V.
__global__ void occupation_terms(int rows,int p,Csr s,const double* h,const double* v,
                                 double* f,double* g) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x,a=blockIdx.y;
  if (i>=rows) return;
  double left=0.,right=h[a];
  for (int d=0,step=2;d<p;d+=step++) {
    const int pos=d*rows+i;
    double occ=0.;
    for (unsigned k=s.off[pos];k<s.off[pos+1];++k) occ+=s.val[k];
    left+=.5*occ*v[d+p*a];
    right+=.5*occ*v[a+p*d];
  }
  f[i+a*rows]=left;
  g[i+a*rows]=right;
}

// G contains every term whose leftmost generator is diagonal, plus
// the one-body operator. Fold them into the usual final column of W.
__global__ void occupied_dot(int rows,int count,int p,const double* __restrict__ b,
                             const double* __restrict__ g,double* __restrict__ w) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,m=rows*count;
  if (row>=m) return;
  const int i=row/count;
  double sum=0.;
  #pragma unroll 4
  for (int k=0;k<p;++k) sum+=b[row+k*m]*g[i+k*rows];
  w[row+p*m]=sum;
  for (int d=0,step=2;d<p;d+=step++) w[row+d*m]=0.;
}

// Each thread owns one strip of off-diagonal pairs. Keep the original
// B and W pitches so both sparse maps can be reused without repacking.
template<int Width>
__global__ void occupied_multiply(int rows,int count,int p,int off,
                                  const double* __restrict__ b,const double* __restrict__ c,
                                  const double* __restrict__ v,const double* __restrict__ f,
                                  double* __restrict__ w) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x,m=rows*count;
  if (row>=m) return;
  const int base=blockIdx.y*Width;
  int col[Width];
  double sums[Width]={};
  #pragma unroll
  for (int j=0;j<Width;++j) {
    const int a=min(base+j,off-1);
    const int q=int(.5f+sqrtf(.25f+2.f*a));
    col[j]=a+q;
  }
  for (int k=1,d=2,step=3;k<p;++k) {
    if (k==d) { d+=step++; continue; }
    const double x=b[row+k*m];
    #pragma unroll
    for (int j=0;j<Width;++j) sums[j]+=x*v[k+p*col[j]];
  }
  const int i=row/count;
  #pragma unroll
  for (int j=0;j<Width;++j)
    if (base+j<off) w[row+col[j]*m]=.5*sums[j]+c[row]*f[i+col[j]*rows];
}

struct SparsePlan {
  bool tiled=false;
  bool specialize=false,parallel=false;
  void setup(int rows,int pairs,size_t nnz) {
    tiled=ci_tuning().tiled_gemm;
    if (ci_tuning().legacy_csr) return;
    int device=0;
    cudaDeviceProp hw{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&hw,device));
    if (hw.warpSize!=32 || hw.major<7) return;
    // On tiny problems the scalar path avoids the overhead of cooperatively
    // reducing short rows. Require enough work to cover the available SMs.
    specialize=size_t(rows)*pairs>=size_t(hw.multiProcessorCount)*64;
    parallel=rows>=2*hw.multiProcessorCount && nnz>=size_t(rows)*16;
  }
  void multiply(cublasHandle_t blas,int m,int p,const double* b,const double* v,double* w,
                int ldb=0) const {
    if (!ldb) ldb=m;
    if (tiled) {
      tiled_multiply<<<dim3((m+127)/128,(p+strip)/strip),128>>>(m,p,b,ldb,v,w);
      check(cudaGetLastError());
    } else {
      const double half=.5,zero=0.;
      check(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,p+1,p,&half,b,ldb,v,p,&zero,w,m));
    }
  }
};

}  // namespace ci_sigma

#include "matrix.cuh"
struct CasCiSigma {
  ci_matrix::Matrix matrix;
  int rows=0,pairs=0,rp=0,capacity=0;
  Buffer<uint32_t> offsets,columns,row_offsets,row_columns;
  Buffer<unsigned char> check_offdiag;
  // Sigma and the RDM Gram never run concurrently. The two Sigma panels
  // together have (2*pairs+1) columns per root, enough for all n*n
  // ordered excitations during RDM formation. Keep W double2-aligned.
  Buffer<> values,row_values,h,v,trials,panels;
  size_t cache_cells() const { return 2*size_t(rp); }
  double* b() const { return panels.p; }
  double* w() const { return panels.p+((size_t(rp)*capacity+1)/2)*2; }
  ci_sigma::SparsePlan sparse;
  Buffer<> occupation;
  int off_pairs=0;
  bool refresh=false;

  ci_sigma::Csr vertical() const { return {offsets.p,columns.p,values.p}; }
  ci_sigma::Csr horizontal() const { return {row_offsets.p,row_columns.p,row_values.p}; }

  void setup(int n,int p,int batch,const uint32_t* off,const uint32_t* col,const double* val,size_t budget,const plan::CiPlan& config) {
    const size_t limit=std::numeric_limits<int>::max();
    if (n<=0 || p<=0 || batch<=0 || !off || !col || !val ||
        size_t(p)*p>limit || size_t(n)*(p+size_t(1))>limit/batch)
      throw runtime_error("Unsupported CUDA CSF dimensions or CSR representation");
    rows=n;
    pairs=p;
    rp=n*p;
    capacity=batch;
    const size_t nnz=off[rp];
    sparse.setup(n,p,nnz);
    offsets.upload(off,size_t(rp)+1);
    columns.upload(col,nnz);
    values.upload(val,nnz);
    // Only static row counts are prepared on the host at initialization.
    vector<uint32_t> ptr(rows+1,0);
    for (int a=0;a<pairs;++a)
      for (int r=0;r<rows;++r)
        ptr[r+1]+=off[a*rows+r+1]-off[a*rows+r];
    for (int r=0;r<rows;++r) ptr[r+1]+=ptr[r];
    row_offsets.upload(ptr);
    row_columns.resize(nnz);
    row_values.resize(nnz);
    ci_sigma::pack_rows<<<(rows+127)/128,128>>>(rows,pairs,vertical(),row_offsets.p,
                                                  row_columns.p,row_values.p);
    check(cudaGetLastError());
    matrix.setup(rows,pairs,capacity,ptr,horizontal(),budget,config);
    if (!matrix.nnz) {
      check_offdiag.resize(rows);
      check(cudaMemset(check_offdiag.p,1,rows));
    }
    h.resize(pairs);
    v.resize(size_t(pairs)*(pairs+1));
    trials.resize(size_t(rows)*batch);
    const size_t size=size_t(rp)*batch;
    panels.resize(size+(size%2)+size_t(rp+rows)*batch);
    // Verify the diagonal-generator structure on the original host table.
    // Reserve space only for an implicit operator with a sizable GEMM.
    if (!matrix.nnz && sparse.specialize && sparse.parallel && capacity<=8 &&
        2*size_t(rp)*sizeof(double)<=budget && plan::valid_rate(config.device.fp64) &&
        2.*rp*pairs/config.device.fp64>10000.*plan::launch_margin(config.device)) {
      int orbitals=0;
      for (int d=0;d<pairs;d+=orbitals+1) {
        ++orbitals;
        for (int i=0;i<rows;++i)
          for (unsigned k=off[d*rows+i];k<off[d*rows+i+1];++k)
            if (col[k]!=unsigned(i)) return;
      }
      if (orbitals*(orbitals+1)/2==pairs && orbitals>1) off_pairs=pairs-orbitals;
    }
  }

  // MOFile has already incorporated the normal-order correction in h.
  void integrals(const double* one,const double* two) {
    refresh=true;
    h.upload(one,pairs);
    v.upload(two,size_t(pairs)*pairs);
    ci_sigma::pack_h<<<(pairs+127)/128,128>>>(pairs,h.p,v.p+size_t(pairs)*pairs);
    matrix.build(v.p);
    check(cudaGetLastError());
  }

  void occupied(int count,const double* input) {
    if (refresh) {
      ci_sigma::occupation_terms<<<dim3((rows+127)/128,pairs),128>>>(
          rows,pairs,vertical(),h.p,v.p,occupation.p,occupation.p+rp);
      refresh=false;
    }
    const int blocks=(rows*count+127)/128;
    // Prefer full strips when possible to avoid padding the last tile.
    if (off_pairs%11==0)
      ci_sigma::occupied_multiply<11><<<dim3(blocks,off_pairs/11),128>>>(
          rows,count,pairs,off_pairs,b(),input,v.p,occupation.p,w());
    else
      ci_sigma::occupied_multiply<8><<<dim3(blocks,(off_pairs+7)/8),128>>>(
          rows,count,pairs,off_pairs,b(),input,v.p,occupation.p,w());
    ci_sigma::occupied_dot<<<blocks,128>>>(rows,count,pairs,b(),occupation.p+rp,w());
  }

  void diagonal(double* dst) const {
    if (matrix.nnz) return matrix.diagonal(dst);
    ci_sigma::diagonal<<<(rows+127)/128,128>>>(rows,pairs,horizontal(),h.p,v.p,dst,check_offdiag.p);
    check(cudaGetLastError());
  }

  template<int Count>
  void interleaved(cublasHandle_t blas,int count,const double* input,double* out,bool compact) {
    const int m=rows*count;
    if constexpr (Count>0) {
      const size_t work=size_t(rp)*ci_sigma::Batch<Count>::width;
      ci_sigma::prepare_short<Count><<<(work+255)/256,256>>>(rp,vertical(),input,b());
    } else {
      ci_sigma::prepare<true><<<(size_t(rp)*count+255)/256,256>>>(rows,rp,count,vertical(),input,b());
    }
    check(cudaGetLastError());
    if (compact) occupied(count,input);
    else sparse.multiply(blas,m,pairs,b(),v.p,w());
    check(cudaGetLastError());
    if constexpr (Count>0) {
      if (sparse.parallel) {
        ci_sigma::reduce_warp<Count><<<(rows+3)/4,128>>>(rows,rp,horizontal(),w(),out);
        check(cudaGetLastError());
        return;
      }
    }
    ci_sigma::reduce<true><<<(m+127)/128,128>>>(rows,rp,count,horizontal(),w(),out);
    check(cudaGetLastError());
  }

  // Device pointers. Use a single tall GEMM for all active roots and
  // append 2h to V to avoid reading B back for the one-electron term.
  void apply(cublasHandle_t blas,int nvec,const double* c,double* out,bool compact=false) {
    while (nvec>0) {
      const int count=std::min(capacity,nvec),m=rows*count;
      if(matrix.nnz) {matrix.apply(count,c,out); c+=m; out+=m; nvec-=count;continue;}
      const double* input=c;
      if (count>1) {
        ci_sigma::pack_trials<<<dim3((rows+255)/256,count),256>>>(rows,count,c,trials.p);
        input=trials.p;
      }
      switch (sparse.specialize ? count : 0) {
        case 1: interleaved<1>(blas,1,input,out,compact); break;
        case 2: interleaved<2>(blas,2,input,out,compact); break;
        case 3: interleaved<3>(blas,3,input,out,compact); break;
        case 4: interleaved<4>(blas,4,input,out,compact); break;
        case 5: interleaved<5>(blas,5,input,out,compact); break;
        case 6: interleaved<6>(blas,6,input,out,compact); break;
        case 7: interleaved<7>(blas,7,input,out,compact); break;
        case 8: interleaved<8>(blas,8,input,out,compact); break;
        default: interleaved<0>(blas,count,input,out,compact); break;
      }
      c+=m;
      out+=m;
      nvec-=count;
    }
  }

  void prepare(int nvec,const double* c,double* dst) const {
    while (nvec>0) {
      const int count=std::min(capacity,nvec);
      ci_sigma::prepare<false><<<(size_t(rp)*count+255)/256,256>>>(rows,rp,count,vertical(),c,dst);
      check(cudaGetLastError());
      c+=rows*count;
      dst+=rp*count;
      nvec-=count;
    }
  }

  void reduce(int nvec,const double* work,double* out) const {
    while (nvec>0) {
      const int count=std::min(capacity,nvec);
      ci_sigma::reduce<false><<<(rows*count+127)/128,128>>>(rows,rp,count,horizontal(),work,out);
      check(cudaGetLastError());
      work+=rp*count;
      out+=rows*count;
      nvec-=count;
    }
  }

  template<int Count>
  void derivative(cublasHandle_t blas,const double* ref,const double* dh,const double* dv,
                  double* out,const ci_sigma::SparsePlan& plan) {
    const int pp=pairs*pairs;
    trials.resize(pp+pairs);
    const size_t work=std::max(size_t(rp)*Count,size_t(pp+pairs));
    ci_sigma::pack_derivative<Count><<<(work+255)/256,256>>>(
        rp,pairs,ref,dh,dv,b(),trials.p);
    plan.multiply(blas,rows*Count,pairs,b(),trials.p,w());
    ci_sigma::reduce_warp<Count><<<(rows+3)/4,128>>>(rows,rp,horizontal(),w(),out);
  }

  // Schur RHS uses cached S_A c with device-resident derivative integrals.
  void apply_prepared(cublasHandle_t blas,int nvec,const double* ref,
                      const double* dh,const double* dv,double* out) {
    const double half=.5,zero=0.;
    auto plan=sparse;
    const int mode=ci_tuning().schur_rhs;
    if (mode>0) plan.tiled=mode==2;
    while (nvec>0) {
      const int count=std::min(capacity,nvec);
      switch (mode && plan.parallel && plan.specialize ? count : 0) {
        case 1: derivative<1>(blas,ref,dh,dv,out,plan); break;
        case 2: derivative<2>(blas,ref,dh,dv,out,plan); break;
        case 3: derivative<3>(blas,ref,dh,dv,out,plan); break;
        case 4: derivative<4>(blas,ref,dh,dv,out,plan); break;
        case 5: derivative<5>(blas,ref,dh,dv,out,plan); break;
        case 6: derivative<6>(blas,ref,dh,dv,out,plan); break;
        case 7: derivative<7>(blas,ref,dh,dv,out,plan); break;
        case 8: derivative<8>(blas,ref,dh,dv,out,plan); break;
        default:
          check(cublasDgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,rows,pairs,pairs,
                                          &half,ref,rows,rp,dv,pairs,0,&zero,w(),rows,rp,count));
          ci_sigma::reduce<false><<<(rows*count+127)/128,128>>>(rows,rp,count,horizontal(),w(),out,ref,dh);
          break;
      }
      check(cudaGetLastError());
      ref+=rp*count;
      out+=rows*count;
      nvec-=count;
    }
  }
};

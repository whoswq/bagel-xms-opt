// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/pt2/nevpt2/cuda/gram.h>
#include <src/pt2/nevpt2/cuda/ozaki.cuh>
#include <src/util/cuda/runtime.cuh>
#include <climits>
#include <cmath>

namespace bagel { namespace gpu {
namespace {

// Apply E_kl to D_ij = E_ij|psi>, then normal order in registers. Only
// ij<=kl is stored. One warp walks a single CSR row in its original order.
// A shared transpose coalesces both the gathers from D and stores to B.
__global__ void csf_pairs(int n, size_t rows, size_t offset, int k, CiCsr ops,
                          const double* singles_t, double* b) {
  const int p=n*n, kl=blockIdx.y, first=blockIdx.z*32;
  if (first>kl) return;
  const int lane=threadIdx.x, ij=first+lane, base=blockIdx.x*32;
  __shared__ double block[32][33];
  for (int i=threadIdx.y;i<32;i+=blockDim.y) {
    double value=0.;
    if (base+i<k && ij<=kl) {
      const size_t row=offset+base+i, pos=kl*rows+row;
      const auto end=ops.offsets[pos+1];
      for (auto m=ops.offsets[pos];m<end;++m)
        value+=ops.values[m]*singles_t[size_t(ops.columns[m])*p+ij];
      if (ij%n==kl/n) value-=singles_t[row*p+kl%n+n*(ij/n)];
    }
    block[i][lane]=value;
  }
  __syncthreads();
  for (int i=threadIdx.y;i<32 && first+i<=kl;i+=blockDim.y) {
    const int lo=first+i, col=lo*(2*p-lo+1)/2+kl-lo;
    if (base+lane<k) b[size_t(k)*col+base+lane]=block[lane][i];
  }
}

// Each warp copies contiguous determinant rows. Both orientations of the
// integral matrix reuse this same packed panel for fixed c.
__global__ void pack_triple(int n, int k, int c, const double* b, double* panel) {
  const int t=blockIdx.y, p=n*n;
  const int df=t%n+n*(t/p), ec=(t/n)%n+n*c;
  const int lo=min(df,ec), hi=max(df,ec);
  const size_t col=size_t(lo)*(2*p-lo+1)/2+hi-lo;
  for (int row=blockIdx.x*blockDim.x+threadIdx.x;row<k;row+=gridDim.x*blockDim.x)
    panel[row+size_t(k)*t]=b[row+size_t(k)*col];
}

} // namespace

size_t nevpt2_gram(int n, size_t rows, int tile, const double* singles,
                    const double* v, const double* vt, const DoubleSlab& produce,
                    size_t limit, double* gram3, double* projected,
                    const GramCsf* csf, GramStats* stats, int ozaki) {
  if (n<1 || n>40 || !rows || tile<1 || !singles || !produce || !v || !gram3 || !projected)
    throw runtime_error("unsupported NEVPT2 Gram dimensions or input");
  const int p=n*n, h=p*(p+1)/2, width=vt ? 2*p : p, rhs=p+width;
  // B is reused for the transpose of the third Gram after the reduction.
  const size_t fixed=sizeof(double)*(size_t(h)*rhs+size_t(p)*width);
  const size_t per_row=sizeof(double)*(h+rhs+n*p);
  const size_t h2d=device_traffic().h2d, d2h=device_traffic().d2h;
  Blas blas;
  check(cublasCreate(&blas.h));
  size_t available,total;
  check(cudaMemGetInfo(&available,&total));
  const size_t budget=std::min(available-available/5,limit ? limit : available);
  size_t cap=std::min(rows,size_t(tile)), extra=0;
  if (fixed>budget) throw runtime_error("insufficient device memory for the NEVPT2 Grams");

  // Ship the sparse operators once only if cheaper than streaming all B.
  // Keep the combined skinny RHS close to L2 size, with enough rows to
  // launch a full wave even when the cache is small.
  if (csf && rows<=INT_MAX && csf->transposed && csf->excitation.offsets &&
      csf->excitation.columns && csf->excitation.values && csf->excitation.nnz<=budget/12) {
    const size_t sparse=sizeof(uint64_t)*(rows*p+1)+sizeof(double)*rows*p+
                        (sizeof(uint32_t)+sizeof(double))*csf->excitation.nnz;
    if (sparse<sizeof(double)*rows*(h+p) && sparse<budget-fixed &&
        (budget-fixed-sparse)/per_row>=size_t(p)) {
      int dev,l2,sm;
      check(cudaGetDevice(&dev));
      check(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,dev));
      check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev));
      const size_t target=std::max({size_t(p),size_t(sm)*32,size_t(l2)/(sizeof(double)*rhs)});
      const size_t allowed=std::min((budget-fixed-sparse)/per_row,(target+127)/128*128);
      cap=std::min(rows,allowed);
      extra=sparse;
    }
  }
  const size_t bytes=fixed+extra+cap*per_row+sizeof(double)*(std::max(cap,size_t(p))-cap)*h;
  if (bytes>budget)
    throw runtime_error("insufficient device memory for the NEVPT2 Gram slab");
  Buffer<> b(std::max(cap,size_t(p))*h), panel(cap*p*n), z(cap*rhs);
  Buffer<> g(size_t(h)*rhs), eri(size_t(p)*width), first_t, values;
  Buffer<uint64_t> offsets;
  Buffer<uint32_t> columns;
  if (extra) {
    const auto& ex=csf->excitation;
    first_t.upload(csf->transposed,rows*p);
    offsets.upload(ex.offsets,rows*p+1);
    columns.upload(ex.columns,ex.nnz);
    values.upload(ex.values,ex.nnz);
  }
  eri.upload(v,size_t(p)*p);
  if (vt) {
    check(cudaMemcpy(eri.p+size_t(p)*p,vt,sizeof(double)*p*p,cudaMemcpyHostToDevice));
    device_traffic().h2d+=sizeof(double)*p*p;
  }
  // A short final slab cannot amortize a new timing/validation pair.
  // Keep one-off shapes in native precision unless an explicit probe is requested.
  nevpt2_ozaki::Route route(ozaki,budget-bytes);
  const double one=1., zero=0.;
  for (size_t off=0;off<rows;off+=cap) {
    const int k=std::min(cap,rows-off);
    const double beta=off ? 1. : 0.;
    double* d=z.p+size_t(k)*width;
    if (extra) {
      const CiCsr ops{offsets.p,columns.p,values.p,values.count};
      csf_pairs<<<dim3(1+(k-1)/32,p,(p+31)/32),dim3(32,8)>>>(n,rows,off,k,ops,first_t.p,b.p);
      check(cudaGetLastError());
      const double* slab=first_t.p+off*p;
      check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,k,p,&one,slab,p,&zero,slab,p,d,k));
    } else {
      b.upload(produce(off,k),size_t(k)*h);
      check(cudaMemcpy2D(d,sizeof(double)*k,singles+off,sizeof(double)*rows,
                         sizeof(double)*k,p,cudaMemcpyHostToDevice));
      device_traffic().h2d+=sizeof(double)*k*p;
    }
    for (int c=0;c<n;++c) {
      const dim3 grid(std::min(1024,1+(k-1)/256),n*p);
      pack_triple<<<grid,256>>>(n,k,c,b.p,panel.p);
      check(cudaGetLastError());
      // Keep both weights in a single matrix and interleave Z and Zt by c.
      check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,k,width/n,p*n,&one,panel.p,k,eri.p,n*p,
                        &zero,z.p+size_t(k)*(width/n)*c,k));
    }
    // B^T [Z,Zt,D] in one operation. No second pass over the wide B panel.
    if (ozaki==1 && (size_t(k)<cap || rows<2*cap)) {
      check(cublasDgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,h,rhs,k,&one,b.p,k,z.p,k,&beta,g.p,h));
      ++route.stats.fp64_calls;
    } else {
      route.gemm(blas.h,CUBLAS_OP_T,h,rhs,k,b.p,z.p,g.p,off!=0);
    }
  }
  const double* tail=g.p+size_t(h)*width;
  check(cublasDgeam(blas.h,CUBLAS_OP_T,CUBLAS_OP_T,p,h,&one,tail,h,&zero,tail,h,b.p,p));
  b.download(gram3,size_t(p)*h);
  // Restore the two separate projection blocks on the way to the CPU.
  const size_t stripe=size_t(n)*h;
  for (int order=0;order<width/p;++order) {
    check(cudaMemcpy2D(projected+order*n*stripe,sizeof(double)*stripe,
                       g.p+order*stripe,sizeof(double)*stripe*(width/p),
                       sizeof(double)*stripe,n,cudaMemcpyDeviceToHost));
    device_traffic().d2h+=sizeof(double)*stripe*n;
  }
  for (size_t i=0;i<size_t(h)*p;++i)
    if (!std::isfinite(gram3[i])) throw runtime_error("nonfinite NEVPT2 third Gram");
  for (size_t i=0;i<size_t(h)*width;++i)
    if (!std::isfinite(projected[i])) throw runtime_error("nonfinite NEVPT2 projected Gram");
  if (stats) *stats=GramStats{extra!=0,cap,device_traffic().h2d-h2d,device_traffic().d2h-d2h,route.stats};
  return bytes+route.bytes();
}

} }

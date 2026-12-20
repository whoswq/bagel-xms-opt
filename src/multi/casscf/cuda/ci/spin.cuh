// SPDX-License-Identifier: GPL-3.0-or-later
// Included inside bagel::gpu. This path does not require cuSOLVER.
namespace ci_spin {
__device__ inline double sum(double value) {
  __shared__ double warp[8];
  const int t=threadIdx.x;
  for (int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
  if (!(t%32)) warp[t/32]=value;
  __syncthreads();
  if (t<32) {
    value=t<8 ? warp[t] : 0.;
    for (int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
  }
  return value;
}

// Each thread gathers the exchange terms for a single target determinant
// in the same (i,j) order as Civector::spin, then forms its dot product.
__global__ void exchange(int na,int nb,int pairs,double diagonal,const int* alpha,
                         const int* beta,const double* roots,double* parts) {
  const int idx=blockIdx.x*blockDim.x+threadIdx.x;
  double product=0.;
  if (idx<na*nb) {
    const int ia=idx/nb,ib=idx%nb;
    const double* c=roots+size_t(blockIdx.y)*na*nb;
    double s=diagonal*c[idx];
    for (int p=0;p<pairs;++p) {
      const int a=alpha[p*na+ia],b=beta[p*nb+ib];
      if (a && b) {
        const double v=c[(abs(a)-1)*nb+abs(b)-1];
        s-=(a<0)==(b<0) ? v : -v;
      }
    }
    product=c[idx]*s;
  }
  const double total=sum(product);
  if (!threadIdx.x) parts[size_t(blockIdx.y)*gridDim.x+blockIdx.x]=total;
}

__global__ void finish(int blocks,const double* parts,double* out) {
  double value=0.;
  for (int i=threadIdx.x;i<blocks;i+=blockDim.x)
    value+=parts[size_t(blockIdx.x)*blocks+i];
  const double total=sum(value);
  if (!threadIdx.x) out[blockIdx.x]=total;
}
}  // namespace ci_spin

void ci_spin_expectations(int na,int nb,int pairs,int states,double diagonal,
                          const int* maps,const double* roots,double* expectations) {
  const size_t n=size_t(na)*nb;
  const int blocks=(n+255)/256;
  Buffer<int> table;
  Buffer<> c,parts(size_t(blocks)*states),result(states);
  table.upload(maps,(size_t(na)+nb)*pairs);
  c.upload(roots,n*states);
  ci_spin::exchange<<<dim3(blocks,states),256>>>(na,nb,pairs,diagonal,table.p,
      table.p+size_t(na)*pairs,c.p,parts.p);
  ci_spin::finish<<<states,256>>>(blocks,parts.p,result.p);
  check(cudaGetLastError());
  result.download(expectations,states);
}

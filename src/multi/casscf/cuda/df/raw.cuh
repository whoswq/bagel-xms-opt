// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu. B(Q,mu,nu) is the original unwhitened tensor.
// Accumulate in AO order, using one thread per (Q,nu) and several active
// columns per load. Keep the auxiliary index contiguous for both halves.
template<int Columns,bool Second=false>
__global__ void cas_raw_half(const double* __restrict__ head,const double* __restrict__ tail,
                             size_t split,const double* __restrict__ x,double* __restrict__ out,
                             int n,int q,int a,int block,int first) {
  const int p=blockIdx.x*blockDim.x+threadIdx.x, nu=blockIdx.y;
  if (p>=q) return;
  const size_t base=triangle(nu);
  double sum[Columns]={};
  for (int start=0;start<n;) {
    // Balance the last two contraction blocks as in a blocked BLAS product.
    const int left=n-start;
    const int end=start+(left<=block ? left : left>=2*block ? block : (left+1)/2);
    double partial[Columns]={};
#pragma unroll 8
    for (int i=start;i<end;++i) {
      const size_t pair=i<=nu ? base+i : triangle(i)+nu;
      double b;
      if (Second) b=head[(size_t(i)*a+nu)*q+p];
      else b=pair<split ? head[pair*q+p] : tail[(pair-split)*q+p];
#pragma unroll
      for (int j=0;j<Columns;++j)
        if (first+j<a) partial[j]=__fma_rn(b,x[i+n*(first+j)],partial[j]);
    }
#pragma unroll
    for (int j=0;j<Columns;++j) sum[j]+=partial[j];
    start=end;
  }
#pragma unroll
  for (int j=0;j<Columns;++j)
    if (first+j<a) out[size_t(Second ? (first+j)*a+nu : nu*a+first+j)*q+p]=sum[j];
}

// The auxiliary metric may be ill-conditioned. Mirror the contraction
// order of the verified raw product instead of a parallel K reduction.
__global__ void cas_raw_metric(const double* metric,const double* pairs,double* out,int q,int block,bool balance,
                               int groups) {
  const int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row>=q) return;
  const size_t base=size_t(blockIdx.y)*q;
  // Some host BLAS implementations split K between workers. The first
  // worker adds its result to the reduction of the other partial sums.
  // Treat this as a candidate, validated against the full host ERI.
  double first=0.,tail=0.;
  for (int g=0;g<groups;++g) {
    const int stop=(g+1)*(q/groups)+min(g+1,q%groups);
    double sum=0.;
    for (int start=g*(q/groups)+min(g,q%groups);start<stop;) {
      const int left=stop-start;
      const int end=start+(left<=block ? left : !balance || left>=2*block ? block : (left+1)/2);
      double part=0.;
#pragma unroll 8
      for (int i=start;i<end;++i) part=__fma_rn(metric[row+size_t(i)*q],pairs[base+i],part);
      sum+=part;
      start=end;
    }
    if (!g) first=sum;
    else tail+=sum;
  }
  out[base+row]=first+tail;
}

// One contiguous Q-vector per active orbital. No mixed-precision math.
__global__ void cas_raw_rotate(const double* src,const double* u,double* dst,int q,int a) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
  if (i>=q) return;
  const size_t first=size_t(blockIdx.z)*q*a+i;
  double x=0.;
  for (int k=0;k<a;++k) x=__fma_rn(src[first+k*q],u[k+a*j],x);
  dst[first+j*q]=x;
}

struct RawHalf {
  // BLAS summation-order candidates, independent of the storage tile.
  // Compare against the actual host product before enabling ERI reuse.
  static constexpr int initial_block=384;
  Buffer<unsigned char> head;
  // Independent of the response slab so a later host fallback can
  // request the original raw half even after whitening or a Hessian call.
  Buffer<unsigned char> deferred;
  double* pending_host=nullptr;
  bool defer=false,current_closed=false;
  size_t deferred_writes=0,materializations=0;
  double* host=nullptr;
  cudaStream_t copy=nullptr;
  const double *source=nullptr,*mirror=nullptr;
  size_t split=0,spill=0,hits=0,rotations=0,staged=0;
  int block=0,second_block=0,metric_block=0,metric_groups=1;
  bool eri_tested=false,eri_ready=false,metric_balance=true;
  size_t second_hits=0;
  bool planned=false,verified=false,pending=false,copying=false;
  void release() {
    if (copy) {
      cudaStreamSynchronize(copy);
      cudaStreamDestroy(copy);
      copy=nullptr;
    }
    if (host) cudaFreeHost(host);
    host=nullptr;
  }
  ~RawHalf() { release(); }
};

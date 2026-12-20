// SPDX-License-Identifier: GPL-3.0-or-later
// Included in bagel::gpu. C[s] = A[s]^T B[s], packed column-major
// (k,m) and (k,n) inputs and (m,n) outputs, with arbitrary input strides.
namespace ci_gram {

// A warp accumulates one 8x8 outer product tile. Consecutive lanes load
// consecutive CSFs, so even the last columns of short panels coalesce.
template<bool symmetric>
__global__ void partial(int m,int n,int k,const double* a,size_t sa,
                        const double* b,size_t sb,double* parts,int chunk) {
  constexpr int tile=8;
  const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  const int mt=(m+tile-1)/tile;
  const int i0=(warp%mt)*tile,j0=(warp/mt)*tile;
  if (j0>=n || (symmetric && i0<j0)) return;
  const int first=blockIdx.y*chunk,last=min(k,first+chunk);
  a+=blockIdx.z*sa;
  b+=blockIdx.z*sb;
  double dot[tile][tile]={};
  for (int r=first+lane;r<last;r+=32) {
    double x[tile],y[tile];
#pragma unroll
    for (int i=0;i<tile;++i) {
      x[i]=i0+i<m ? a[r+(i0+i)*k] : 0.;
      y[i]=j0+i<n ? b[r+(j0+i)*k] : 0.;
    }
#pragma unroll
    for (int j=0;j<tile;++j)
#pragma unroll
      for (int i=0;i<tile;++i) dot[j][i]+=x[i]*y[j];
  }
  parts+=size_t(blockIdx.z*gridDim.y+blockIdx.y)*m*n;
#pragma unroll
  for (int j=0;j<tile;++j) {
    double val=0.;
#pragma unroll
    for (int i=0;i<tile;++i) {
      double t=dot[j][i];
#pragma unroll
      for (int d=16;d;d/=2) t+=__shfl_xor_sync(0xffffffff,t,d);
      if (lane==i) val=t;
    }
    if (lane<tile && i0+lane<m && j0+j<n) parts[i0+lane+(j0+j)*m]=val;
  }
}

// No floating-point atomics. The inter-warp reduction always consumes
// consecutive chunks in order and mirrors self-Grams exactly.
template<bool symmetric>
__global__ void finish(int m,int mn,int splits,const double* parts,double* out) {
  const int idx=blockIdx.x*blockDim.x+threadIdx.x;
  if (idx>=mn) return;
  int src=idx;
  if (symmetric && idx%m<idx/m) src=idx/m+(idx%m)*m;
  parts+=size_t(blockIdx.y)*mn*splits+src;
  double val=0.;
  for (int i=0;i<splits;++i) val+=parts[i*mn];
  out[size_t(blockIdx.y)*mn+idx]=val;
}
}  // namespace ci_gram

struct CasCiGram {
  Buffer<> scratch;
  plan::Hardware hardware;
  std::array<size_t,7> cached{};
  int splits=0;

  void apply(cublasHandle_t blas,int m,int n,int k,const double* a,size_t sa,
             const double* b,size_t sb,double* out,int states) {
    // Each owner (RDM or Schur) normally has one shape for the geometry.
    const bool self=a==b && m==n && sa==sb;
    const std::array<size_t,7> shape{{size_t(m),size_t(n),size_t(k),sa,sb,size_t(states),self}};
    const int mn=m*n;
    const size_t batch=size_t(mn)*states;
    const auto library=[&] {
      const double one=1.,zero=0.;
      check(cublasDgemmStridedBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,
          &one,a,k,sa,b,k,sb,&zero,out,m,mn,states));
    };
    const int mt=(m+7)/8,nt=(n+7)/8;
    const auto tiled=[&](double* dst) {
      const int chunk=((k+32*splits-1)/(32*splits))*32;
      const dim3 grid((mt*nt+3)/4,splits,states);
      const dim3 reduce((mn+255)/256,states);
      if (self) {
        ci_gram::partial<true><<<grid,128>>>(m,n,k,a,sa,b,sb,scratch.p,chunk);
        ci_gram::finish<true><<<reduce,256>>>(m,mn,splits,scratch.p,dst);
      } else {
        ci_gram::partial<false><<<grid,128>>>(m,n,k,a,sa,b,sb,scratch.p,chunk);
        ci_gram::finish<false><<<reduce,256>>>(m,mn,splits,scratch.p,dst);
      }
      check(cudaGetLastError());
    };
    if (cached==shape) {
      if (splits) tiled(out);
      else library();
      return;
    }
    cached=shape;
    splits=0;
    // 0 forces cuBLAS, 1 forces tiling, larger values request split counts.
    const int mode=ci_tuning().gram;
    int device=0,warp=0,blocks=0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&warp,cudaDevAttrWarpSize,device));
    if (!mode || warp!=32 || k>INT_MAX/std::max(m,n) || states>65535) return library();
    if (self) check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ci_gram::partial<true>,128,0));
    else check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,ci_gram::partial<false>,128,0));
    const int warps=states*(self ? mt*(mt+1)/2 : mt*nt);
    const int resident=hardware.sm*blocks*(128/warp);
    // Keep partials and verification storage within one input panel.
    const int capacity=std::min({k/std::max(m,n)-(mode<0),(k+warp-1)/warp,65535,INT_MAX/mn});
    splits=mode>1 ? std::min(mode,capacity) : plan::gram_splits(k,warps,resident,warp,capacity);
    if (splits<=0) { splits=0; return library(); }
    scratch.resize(batch*splits);
    if (mode>0) return tiled(out);

    // A full batched Gram can take milliseconds. Keep one useful output
    // from this first invocation and charge just one competing multiply.
    Buffer<> candidate(batch);
    ci_probe::SampleEvent t[3];
    t[0].record(); library(); t[1].record(); tiled(candidate.p); t[2].record();
    ci_probe::errors<<<states,256>>>(mn,out,candidate.p,scratch.p);
    check(cudaGetLastError());
    vector<double> errors(states);
    scratch.download(errors.data(),states);
    const double error=*std::max_element(errors.begin(),errors.end());
    const double base=t[1].us(t[0]),test=t[2].us(t[1]);
    const bool use=plan::prefer_trial(hardware,base,test,error<=1.e-12);
    std::printf("  CUDA_CI_GRAM m=%d n=%d k=%d batch=%d self=%d splits=%d selected=%s "
                "blas_us=%.3f tiled_us=%.3f error=%.3g\n",m,n,k,states,int(self),splits,
                use?"tiled":"cublas",base,test,error);
    if (use) check(cudaMemcpyAsync(out,candidate.p,batch*sizeof(double),cudaMemcpyDeviceToDevice));
    else { splits=0; scratch.clear(); }
  }
};

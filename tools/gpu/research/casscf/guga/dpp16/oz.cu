// SPDX-License-Identifier: GPL-3.0-or-later
// One full-length fixed-vector Hc. Alternate paired timings of all
// products, caching only the integral operand. No effect on Davidson.
#include <climits>
#include <fstream>
#include <random>
#include <gemmul8.hpp>
#include "walk.cuh"

using namespace bagel::gpu;
using namespace tiled;

struct Event {
  cudaEvent_t e{};
  Event() { check(cudaEventCreate(&e)); }
  ~Event() { cudaEventDestroy(e); }
  void record() { check(cudaEventRecord(e)); }
  double ms(const Event& start) const {
    float value=0.;
    check(cudaEventElapsedTime(&value,start.e,e));
    return value;
  }
};

__global__ void error(int len,const double* a,const double* b,double3* out) {
  __shared__ double3 partial[256];
  const int t=threadIdx.x;
  double x=0.,y=0.,z=0.;
  for (int i=t+blockIdx.x*256;i<len;i+=gridDim.x*256) {
    const double u=a[i],v=b[i];
    x+=u*u; y+=v*v; z+=(u-v)*(u-v);
  }
  partial[t]=make_double3(x,y,z);
  __syncthreads();
  for (int d=128;d;d/=2) {
    if (t<d) {
      partial[t].x+=partial[t+d].x;
      partial[t].y+=partial[t+d].y;
      partial[t].z+=partial[t+d].z;
    }
    __syncthreads();
  }
  if (!t) out[blockIdx.x]=partial[0];
}

double relative(const vector<double3>& sums) {
  long double x=0.,y=0.,z=0.;
  for (auto v:sums) { x+=v.x; y+=v.y; z+=v.z; }
  if (!std::isfinite(x+y+z) || x==0.) throw runtime_error("Invalid numerical result");
  return std::sqrt(z/std::max(x,y));
}

int main(int argc,char** argv) try {
  if (argc<2 || argc>3) return 2;
  constexpr int n=16,p=136,blocks=256;
  const int tile=argc==3 ? std::stoi(argv[2]) : 262144;
  if (tile<8192 || tile>524288) return 2;
  std::ifstream in(argv[1],std::ios::binary);
  vector<double> ints(p*(p+1));
  in.seekg(8);
  if (!in.read(reinterpret_cast<char*>(ints.data()+p*p),8*p) ||
      !in.read(reinterpret_cast<char*>(ints.data()),8*p*p) || in.peek()!=EOF)
    throw runtime_error("Invalid molecular integrals");
  for (int i=p*p;i<p*(p+1);++i) ints[i]*=2.;
  Blas blas;
  check(cublasCreate(&blas.h));
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  if (cold::device_room(free,device_traffic().live)<(size_t(8)<<30))
    throw runtime_error("Insufficient GPU memory");
  const Paths paths(n,n);
  Operator op(n,tile,paths,ints);
  const int m=op.m,num=(m+tile-1)/tile;
  vector<double> x(m);
  std::mt19937 gen(4711);
  std::normal_distribution<double> dist(0.,1./std::sqrt(double(m)));
  for (auto& a:x) a=dist(gen);
  Buffer<> c,ref(m),test(m),alt(tile*(p+1));
  c.upload(x);
  Buffer<double3> diff(blocks*num);
  vector<double3> host(blocks*num);
  double *b=op.panel.p,*w=b+tile*p;
  const double one=1.,half=.5,zero=0.;
  for (int mods : {13,18}) {
    if (argc==3 && mods!=13) continue;
    Buffer<unsigned char> work,right;
    auto oz=[&](int len,bool reuse) {
      return gemmul8::gemm<double>(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,
             &half,b,len,op.hv.p,p,&zero,alt.p,len,mods,true,work.p,nullptr,right.p,
             false,true,false,reuse);
    };
    size_t scratch=0,cache=0;
    for (int len : {tile,m%tile}) {
      if (!len) continue;
      auto sizes=oz(len,false);
      if (sizes.size()<3 || !(sizes[0]>0 && sizes[0]<1.e12 && sizes[2]>0 && sizes[2]<1.e12))
        throw runtime_error("Invalid Ozaki request");
      scratch=std::max(scratch,size_t(sizes[0]));
      if (cache && cache!=size_t(sizes[2])) throw runtime_error("Inconsistent cached operand");
      cache=size_t(sizes[2]);
    }
    check(cudaMemGetInfo(&free,&total));
    if (scratch+cache+(size_t(2)<<30)>cold::device_room(free,device_traffic().live))
      throw runtime_error("GEMMul8 exceeds budget");
    work.resize(scratch); right.resize(cache);
    check(cudaMemsetAsync(ref.p,0,m*8)); check(cudaMemsetAsync(test.p,0,m*8));
    Event t[6];
    double proj=0.,fp=0.,crt=0.,back=0.,back2=0.;
    for (int k=0;k<num;++k) {
      const int start=k*tile,len=std::min(tile,m-start);
      const dim3 grid((len+127)/128,p);
      auto project=[&] { walk<Action::project><<<grid,128>>>(op.t,n,start,len,c.p,b); };
      auto gemm=[&] {
        check(cublasDgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_N,len,p+1,p,&half,b,len,
                          op.hv.p,p,&zero,w,len));
      };
      auto scatter=[&](double* product,double* dst) {
        check(cublasDaxpy(blas.h,len,&one,product+len*p,1,dst+start,1));
        walk<Action::scatter><<<grid,128>>>(op.t,n,start,len,product,dst);
      };
      if (!k) { project(); gemm(); oz(len,false); }
      t[0].record(); project(); t[1].record();
      if (k%2) { oz(len,true); t[2].record(); gemm(); }
      else { gemm(); t[2].record(); oz(len,true); }
      t[3].record();
      scatter(w,ref.p); t[4].record();
      scatter(alt.p,test.p); t[5].record();
      error<<<blocks,256>>>(len*(p+1),w,alt.p,diff.p+blocks*k);
      check(cudaGetLastError());
      check(cudaEventSynchronize(t[5].e));
      proj+=t[1].ms(t[0]); fp+=t[2+k%2].ms(t[1+k%2]); crt+=t[3-k%2].ms(t[2-k%2]);
      back+=t[4].ms(t[3]); back2+=t[5].ms(t[4]);
    }
    host.resize(blocks*num);
    diff.download(host.data(),host.size());
    const double e1=relative(host);
    error<<<blocks,256>>>(m,ref.p,test.p,diff.p);
    check(cudaGetLastError());
    host.resize(blocks);
    diff.download(host.data(),blocks);
    const double e2=relative(host);
    std::printf("mods=%d tiles=%d work=%zu cached=%zu project_ms=%.6f fp64_ms=%.6f oz_ms=%.6f "
                "back_fp64_ms=%.6f back_oz_ms=%.6f W_rel=%.8g Hc_rel=%.8g failed=%d abs_fallback=0\n",
                mods,num,scratch,cache,proj,fp,crt,back,back2,e1,e2,int(e1>1.e-12)+int(e2>1.e-12));
  }
} catch (const std::exception& e) {
  std::fprintf(stderr,"probe failed: %s\n",e.what());
  return 1;
}

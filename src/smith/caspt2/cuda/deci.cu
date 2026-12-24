// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/deci.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <src/util/cuda/ozaki.cuh>
#include <src/smith/caspt2/cuda/contract_plan.h>
#include <cmath>
#include <climits>
#include <mutex>
#include <cstring>
#include <atomic>
#include <cstdio>
#include <src/smith/caspt2/cuda/deci_graph.h>

namespace bagel { namespace gpu { namespace deci {
namespace {

// Never pin an entire SMITH/RMA window. Two bounded staging pages let
// the host copy the next segment during the preceding PCIe transfer.
struct Transfer {
  static constexpr size_t words=1u<<19;
  double* pages=nullptr;
  size_t capacity=0;
  cudaEvent_t ready[2]{};
  int current=0;
  ~Transfer() {
    for (auto event : ready) if (event) cudaEventDestroy(event);
    if (pages) cudaFreeHost(pages);
  }
  void init(size_t size,size_t output) {
    // After the last input copy the same pages can receive the result.
    capacity=size>=16*words ? 2*words : std::min(output,2*words);
    if (!capacity) return;
    if (cudaMallocHost(&pages,capacity*sizeof(double))!=cudaSuccess) {
      cudaGetLastError();
      pages=nullptr;
      return;
    }
    if (capacity==2*words)
      for (auto& event : ready) check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
  }
  void copy(double* target, Window input, cudaStream_t stream) {
    if (!pages || capacity<2*words || input.count<words) {
      check(cudaMemcpyAsync(target,input.base,input.count*sizeof(double),cudaMemcpyHostToDevice,stream));
      return;
    }
    for (size_t i=0;i<input.count;i+=words) {
      double* page=pages+current*words;
      const size_t bytes=std::min(words,input.count-i)*sizeof(double);
      check(cudaEventSynchronize(ready[current]));
      std::memcpy(page,input.base+i,bytes);
      check(cudaMemcpyAsync(target+i,page,bytes,cudaMemcpyHostToDevice,stream));
      check(cudaEventRecord(ready[current],stream));
      current^=1;
    }
  }
};

// The normal kernels take a raw pointer. Only the over-budget variants
// translate virtual input indices across a single read-only host interval.
struct Split {
  const double* host;
  const double* gpu;
  int begin,count;
  __device__ double operator[](int i) const {
    if (i<begin) return gpu[i];
    return i<begin+count ? host[i-begin] : gpu[i-count];
  }
};

void graph_step(void*,void*,double*,double*,double*,size_t,int);
void graph_launch(void* ctx,void* stream,double* data,double* scratch,double* out,size_t index) {
  graph_step(ctx,stream,data,scratch,out,index,0);
}

// Do not register caller-owned RMA windows. Each in-flight batch gets a
// private snapshot and all state teams share the same pinning ceiling.
struct Spill {
  double* copy=nullptr;
  double* mapped=nullptr;
  int start=0,size=0;
  static std::atomic<size_t>& pinned() {
    static std::atomic<size_t> words{0};
    return words;
  }
  ~Spill() {
    if (copy) cudaFreeHost(copy);
    if (size) pinned().fetch_sub(size);
  }

  void plan(const Batch& b,size_t deficit,double mix) {
    constexpr size_t limit=(size_t(512)<<20)/sizeof(double);
    const size_t n=(deficit+sizeof(double)-1)/sizeof(double);
    if (n>limit || n>b.input_words || (b.epilogue && b.epilogue!=graph_launch))
      throw runtime_error("deci memory budget");
    size_t base=0;
    double best=std::numeric_limits<double>::infinity();
    const double* selected=nullptr;
    // Prefer the least accessed input per word. Mixing writes L in place,
    // so only T can be mapped in that case. Keep factors and Fock resident.
    for (const auto& window : b.inputs) {
      const size_t end=base+window.count;
      if (end>b.input_words) throw runtime_error("deci input bounds");
      if (window.count>=n) {
        bool usable=true;
        if (b.epilogue) {
          const auto& g=*static_cast<const Graph*>(b.context);
          if (size_t(g.fock)<base+n && size_t(g.fock)+size_t(g.active)*g.active>base) usable=false;
        }
        double reads=0.;
        for (const auto& p : b.products) {
          if (p.transform && size_t(p.matrix)<base+n &&
              size_t(p.matrix)+size_t(std::abs(p.transform))*std::abs(p.transform)>base) usable=false;
          for (const auto* panel : {&p.a,&p.b})
            for (int i=0;i<panel->count;++i) {
              const auto& t=b.tiles[panel->start+i];
              for (int j=0;j<panel->terms;++j)
                if (size_t(t.src[j].start)>=base && size_t(t.src[j].start)<end) reads+=t.size;
            }
        }
        if (usable && reads/window.count<best) {
          best=reads/window.count;
          start=int(base);
          selected=window.base;
        }
      }
      if (mix!=0.) break;
      base=end;
    }
    if (!selected) throw runtime_error("deci memory budget");
    int can_map=0;
    check(cudaDeviceGetAttribute(&can_map,cudaDevAttrCanMapHostMemory,Caspt2Device::current()));
    if (!can_map) throw runtime_error("deci host mapping unsupported");
    if (pinned().fetch_add(n)>limit-n) {
      pinned().fetch_sub(n);
      throw runtime_error("deci host mapping budget");
    }
    size=int(n);
    check(cudaHostAlloc(reinterpret_cast<void**>(&copy),n*sizeof(double),cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),copy,0));
    std::memcpy(copy,selected,n*sizeof(double));
  }
};

template<bool Weighted, int Terms,class Source>
__global__ void pack(const Tile* tiles, Source data, const double* eig, double* dst) {
  const Tile& tile=tiles[blockIdx.y];
  for (int pos=blockIdx.x*blockDim.x+threadIdx.x; pos<tile.size; pos+=gridDim.x*blockDim.x) {
    int idx=pos, out=tile.start;
    int src[Terms];
    double coeff[Terms];
    #pragma unroll
    for (int t=0;t<Terms;++t) {
      src[t]=tile.src[t].start;
      coeff[t]=tile.src[t].weight;
    }
    #pragma unroll
    for (int d=0;d<4;++d) {
      const int x=d==3 ? idx : idx%tile.extent[d];
      if (d!=3) idx/=tile.extent[d];
      out+=x*tile.stride[d];
      #pragma unroll
      for (int t=0;t<Terms;++t) {
        src[t]+=x*tile.src[t].stride[d];
        if (Weighted && tile.src[t].eig[d]!=0.)
          coeff[t]+=tile.src[t].eig[d]*eig[tile.orbital[d]+x];
      }
    }
    double value=coeff[0]*data[src[0]];
    if constexpr (Terms>=2) value+=coeff[1]*data[src[1]];
    if constexpr (Terms==3) value+=coeff[2]*data[src[2]];
    dst[out]=value;
  }
}

template<class Source>
void materialize(const Pack& p, const Tile* tiles, Source data, const double* eig,
                 double* dst, cudaStream_t stream) {
  const dim3 grid(std::min(256,1+(p.largest-1)/256),p.count);
  const Tile* first=tiles+p.start;
  if (p.weighted) {
    if (p.terms==1) pack<true,1><<<grid,256,0,stream>>>(first,data,eig,dst);
    else if (p.terms==2) pack<true,2><<<grid,256,0,stream>>>(first,data,eig,dst);
    else pack<true,3><<<grid,256,0,stream>>>(first,data,eig,dst);
  } else {
    if (p.terms==1) pack<false,1><<<grid,256,0,stream>>>(first,data,eig,dst);
    else if (p.terms==2) pack<false,2><<<grid,256,0,stream>>>(first,data,eig,dst);
    else pack<false,3><<<grid,256,0,stream>>>(first,data,eig,dst);
  }
  check(cudaGetLastError());
}

// The scalar traces have identical K tiles on the two sides. Fuse their
// gathers with the reduction instead of writing two full doubles panels.
bool direct_dot(const Product& p, const vector<Tile>& tiles) {
  if (p.transform || p.m!=1 || p.n!=1 || p.a.terms!=1 || p.b.terms!=1 ||
      p.a.count!=p.b.count || p.b.weighted) return false;
  for (int j=0;j<p.a.count;++j) {
    const auto& a=tiles[p.a.start+j];
    const auto& b=tiles[p.b.start+j];
    if (a.start!=b.start) return false;
    for (int d=0;d<4;++d)
      if (a.stride[d]!=b.stride[d] || a.extent[d]!=b.extent[d]) return false;
  }
  return true;
}

__device__ double block_sum(double sum) {
  __shared__ double partial[8];
  const int lane=threadIdx.x%32, warp=threadIdx.x/32;
  for (int i=16;i;i/=2) sum+=__shfl_down_sync(0xffffffff,sum,i);
  if (!lane) partial[warp]=sum;
  __syncthreads();
  sum=lane<8 ? partial[lane] : 0.;
  for (int i=16;i;i/=2) sum+=__shfl_down_sync(0xffffffff,sum,i);
  return sum;
}

template<class Source>
__global__ void dot_tiles(const Tile* left, const Tile* right, Source data, const double* eig,
                          double* partial) {
  const auto& tile=left[blockIdx.y];
  const auto& a=tile.src[0];
  const auto& b=right[blockIdx.y].src[0];
  double sum=0.;
  for (int pos=blockIdx.x*256+threadIdx.x;pos<tile.size;pos+=gridDim.x*256) {
    int i=a.start,j=b.start,idx=pos;
    double weight=a.weight;
    #pragma unroll
    for (int d=0;d<4;++d) {
      const int x=d==3 ? idx : idx%tile.extent[d];
      if (d!=3) idx/=tile.extent[d];
      i+=x*a.stride[d];
      j+=x*b.stride[d];
      if (a.eig[d]!=0.) weight+=a.eig[d]*eig[tile.orbital[d]+x];
    }
    sum+=(weight*data[i])*(b.weight*data[j]);
  }
  sum=block_sum(sum);
  if (!threadIdx.x) partial[blockIdx.x+gridDim.x*blockIdx.y]=sum;
}

__global__ void dot_reduce(int count,const double* partial,double* out,double alpha,bool add) {
  double sum=0.;
  for (int j=threadIdx.x;j<count;j+=256) sum+=partial[j];
  sum=block_sum(sum);
  if (!threadIdx.x) out[0]=(add ? out[0] : 0.)+alpha*sum;
}

// The compiler proves that these traces differ only in the alternating
// right permutation and the diagonal factor on the left. Preserve each
// original reduction tree and send the final scalars to dot_reduce in order.
template<int N>
__global__ void trace_tiles(TraceGroup group,const Tile* left,const Tile* first,const Tile* second,
                            const double* data,const double* eig,double* partial) {
  const auto& tile=left[blockIdx.y];
  const auto& a=tile.src[0];
  const auto& b=first[blockIdx.y].src[0];
  const auto& c=second[blockIdx.y].src[0];
  double sum[N]={};
  for (int pos=blockIdx.x*256+threadIdx.x;pos<tile.size;pos+=gridDim.x*256) {
    int i=a.start,j=b.start,k=c.start,idx=pos;
    double weight[N];
    #pragma unroll
    for (int t=0;t<N;++t) weight[t]=1.;
    #pragma unroll
    for (int d=0;d<4;++d) {
      const int x=d==3 ? idx : idx%tile.extent[d];
      if (d!=3) idx/=tile.extent[d];
      i+=x*a.stride[d];
      j+=x*b.stride[d];
      k+=x*c.stride[d];
      #pragma unroll
      for (int t=0;t<N;++t)
        if (group.axis[t]==d) weight[t]=eig[tile.orbital[d]+x];
    }
    const double l=data[i],r0=data[j],r1=data[k];
    #pragma unroll
    for (int t=0;t<N;++t) sum[t]+=(weight[t]*l)*(t%2 ? r1 : r0);
  }
  __shared__ double stripe[N][8];
  const int lane=threadIdx.x%32,warp=threadIdx.x/32;
  #pragma unroll
  for (int t=0;t<N;++t) {
    for (int d=16;d;d/=2) sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if (!lane) stripe[t][warp]=sum[t];
  }
  __syncthreads();
  if (warp<N) {
    double value=lane<8 ? stripe[warp][lane] : 0.;
    for (int d=16;d;d/=2) value+=__shfl_down_sync(0xffffffff,value,d);
    if (!lane) partial[blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*warp)]=value;
  }
}

int grid_width(const Pack& p) { return std::min(64,1+(p.largest-1)/256); }

// Long, narrow contractions cannot fill the device with a single output
// grid. Keep the summation order fixed and merge partials on the device.
struct Schedule {
  DeviceRates rates;
  int moduli=0;
  size_t spare=0;
  double bytes=0, flops=0, pack=0, native_us=0, candidate_us=0;
  size_t split=0, considered=0;
  std::unique_ptr<ozaki::Route> route;
};

__global__ void reduce(int mn, int count, const double* partial, double* out,double alpha,bool add) {
  const int i=threadIdx.x+blockIdx.x*blockDim.x;
  if (i>=mn) return;
  double sum=0.;
  for (int j=0;j<count;++j) sum+=partial[j*mn+i];
  out[i]=(add ? out[i] : 0.)+alpha*sum;
}

struct Layout {
  int extent[4]{}, stride[4]{};
};

Layout layout(const Product& p) {
  Layout l;
  if (!p.extent[0]) return l;
  int size=1;
  unsigned used=0;
  for (int d=0;d<4;++d) {
    const int axis=p.order[d];
    if (axis<0 || axis>=4 || (used&(1u<<axis)) || p.extent[d]<=0 || size>INT_MAX/p.extent[d])
      throw runtime_error("deci axis permutation");
    used|=1u<<axis;
    size*=p.extent[d];
    l.extent[d]=p.extent[d];
  }
  if (size!=p.m*p.n) throw runtime_error("deci output shape");
  for (int d=0;d<4;++d) {
    l.stride[d]=1;
    for (int i=0;i<4;++i)
      if (p.order[i]<p.order[d]) l.stride[d]*=p.extent[i];
  }
  return l;
}

// cuBLAS Ddot only assigns a scalar. Route its weighted or additive
// result through the same store as a permuted dense product.
bool routed(const Product& p) {
  return p.extent[0]!=0 || (p.m==1 && p.n==1 && (p.alpha!=1. || p.accumulate));
}

__global__ void store_product(int size,Layout l,double alpha,bool add,const double* src,double* dst) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=size) return;
  int j=i;
  if (l.extent[0]) {
    int a=i;
    j=0;
    #pragma unroll
    for (int d=0;d<4;++d) {
      const int x=d==3 ? a : a%l.extent[d];
      if (d!=3) a/=l.extent[d];
      j+=x*l.stride[d];
    }
  }
  dst[i]=(add ? dst[i] : 0.)+alpha*src[j];
}

void contract(cublasHandle_t h, const Product& p, const double* a, const double* b,
              double* tmp, double* target, cudaStream_t stream,Schedule& schedule) {
  const int m=p.m, n=p.n, k=p.k;
  const bool route=routed(p);
  auto plan=plan_product(schedule.rates,m,n,k,schedule.moduli,schedule.spare);
  const int width=plan.encoded_width ? plan.encoded_width : plan.width;
  const int count=k/width;
  schedule.flops+=2.*m*n*k;
  schedule.bytes+=8.*((double(m)+n)*k+double(m)*n*(1+int(p.accumulate)+
                            (count>1 ? 2*count : 0)+(route ? 2 : 0)));
  schedule.native_us+=plan.native_us;
  schedule.candidate_us+=plan.best_us;
  schedule.split+=count>1;
  const double alpha=route ? 1. : p.alpha;
  const double beta=!route && p.accumulate ? 1. : 0.;
  double* c=route ? tmp+(count>1 ? m*n*count : 0) : target;
  const double one=1., zero=0.;
  if (m==1 && n==1) {
    check(cublasSetPointerMode(h,CUBLAS_POINTER_MODE_DEVICE));
    check(cublasDdot(h,k,a,1,b,1,c));
    check(cublasSetPointerMode(h,CUBLAS_POINTER_MODE_HOST));
  } else if (m==1) {
    check(cublasDgemv(h,CUBLAS_OP_N,n,k,&alpha,b,n,a,1,&beta,c,1));
  } else {
    double* dst=count==1 ? c : tmp;
    if (plan.encoded_width) {
      // An entire K slab is contiguous in both packed operands. Screen
      // each slab independently. Only the first pair pays for the timing
      // and numerical comparison, all partials and the tail stay FP64.
      ++schedule.considered;
      if (!schedule.route) schedule.route.reset(new ozaki::Route(1,schedule.spare,schedule.moduli));
      for (int s=0;s<count;++s) {
        const double *x=a+s*m*width, *y=b+s*n*width;
        double* z=dst+s*m*n;
        const auto before=schedule.route->stats.ozaki_calls;
        schedule.route->gemm_with_native<true>(h,CUBLAS_OP_N,m,n,width,x,y,z,false,false,
            schedule.spare,[&] {
              check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_T,m,n,width,&one,x,m,y,n,&zero,z,m));
            });
        // Keep the completed FP64 slab on a rejection. Submit the whole
        // remaining run as one batch, including on an unsafe input range.
        if (schedule.route->stats.ozaki_calls==before && s+1<count) {
          check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,CUBLAS_OP_T,m,n,width,
              &one,x+m*width,m,m*width,y+n*width,n,n*width,&zero,z+m*n,m,m*n,count-s-1));
          break;
        }
      }
    } else {
      check(cublasDgemmStridedBatched(h,CUBLAS_OP_N,CUBLAS_OP_T,m,n,width,
          count==1 ? &alpha : &one,a,m,m*width,b,n,n*width,count==1 ? &beta : &zero,dst,m,m*n,count));
    }
    if (count>1) {
      reduce<<<1+(m*n-1)/256,256,0,stream>>>(m*n,count,tmp,c,alpha,beta!=0.);
      check(cudaGetLastError());
      const int base=count*width;
      if (k>base)
        check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_T,m,n,k-base,&alpha,
                          a+m*base,m,b+n*base,n,&one,c,m));
    }
  }
  if (route) {
    const Layout l=layout(p);
    store_product<<<1+(m*n-1)/256,256,0,stream>>>(m*n,l,p.alpha,p.accumulate!=0,c,target);
    check(cudaGetLastError());
  }
}

// Two panels share the ends of the arena, leaving the middle for split-K
// partials or an active-index transform. A following product can consume
// either panel from either side without another gather or any extra storage.
struct Panel {
  const Pack* view=nullptr;
  int size=0, transform=0, matrix=0;

  // The staging area is immutable after the initial mix, while the graph
  // may assign the same scratch address to a different temporary.
  bool reads_scratch(const vector<Tile>& tiles,size_t input_words) const {
    for (int i=0;i<view->count;++i) {
      const Tile& tile=tiles[view->start+i];
      for (int t=0;t<view->terms;++t) {
        const auto& src=tile.src[t];
        size_t last=src.start;
        if (last>=input_words) return true;
        for (int d=0;d<4;++d) {
          if (src.stride[d]<0) return true;
          last+=size_t(src.stride[d])*(tile.extent[d]-1);
          if (last>=input_words) return true;
        }
      }
    }
    return false;
  }

  bool matches(const Panel& rhs, const vector<Tile>& tiles) const {
    if (!view || !rhs.view || size!=rhs.size || transform!=rhs.transform ||
        (transform && matrix!=rhs.matrix)) return false;
    if (view->terms!=rhs.view->terms || view->weighted!=rhs.view->weighted ||
        view->count!=rhs.view->count) return false;
    if (view->start==rhs.view->start) return true;
    // Different generated steps can describe the same gather. Compare
    // logical fields, never padding bytes or unused terms.
    for (int i=0;i<view->count;++i) {
      const Tile& a=tiles[view->start+i];
      const Tile& b=tiles[rhs.view->start+i];
      if (a.start!=b.start || a.size!=b.size) return false;
      for (int j=0;j<4;++j)
        if (a.extent[j]!=b.extent[j] || a.stride[j]!=b.stride[j] ||
            (view->weighted && a.orbital[j]!=b.orbital[j])) return false;
      for (int t=0;t<view->terms;++t) {
        const auto& x=a.src[t];
        const auto& y=b.src[t];
        if (x.start!=y.start || x.weight!=y.weight) return false;
        for (int j=0;j<4;++j)
          if (x.stride[j]!=y.stride[j] || (view->weighted && x.eig[j]!=y.eig[j])) return false;
      }
    }
    return true;
  }
};

void transform_a(cublasHandle_t h, const Panel& p, const double* data, const double* src, double* dst) {
  const int r=std::abs(p.transform), cols=p.size/r;
  const double one=1.,zero=0.;
  const double* factor=data+p.matrix;
  if (p.transform>0)
    check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,r,cols,r,&one,factor,r,src,r,&zero,dst,r));
  else
    check(cublasDgemm(h,CUBLAS_OP_N,CUBLAS_OP_T,cols,r,r,&one,src,cols,factor,r,&zero,dst,cols));
}
}  // namespace

struct Batch::Pending {
  Schedule schedule;
  cudaStream_t stream{};
  Blas blas;
  Transfer transfer;
  Spill spill;
  void* arena=nullptr;
  size_t bytes=0;
  bool pooled=false;
  double* host_result=nullptr;

  void init() {
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cublasCreate(&blas.h));
    check(cublasSetStream(blas.h,stream));
  }

  void allocate(size_t n) {
#if CUDART_VERSION >= 11020
    int supported=0;
    check(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,Caspt2Device::current()));
    pooled=supported!=0;
    if (pooled) check(cudaMallocAsync(&arena,n,stream));
    else
#endif
      check(cudaMalloc(&arena,n));
    bytes=n;
    auto& traffic=device_traffic();
    traffic.live+=n;
    traffic.peak=std::max(traffic.peak,traffic.live);
  }

  // Order the release after the final read. Even on an exceptional path
  // input pages and descriptors must remain live until this stream drains.
  cudaError_t drain() noexcept {
    if (!stream) return cudaSuccess;
#if CUDART_VERSION >= 11020
    if (arena && pooled && cudaFreeAsync(arena,stream)==cudaSuccess) arena=nullptr;
#endif
    const cudaError_t status=cudaStreamSynchronize(stream);
    if (arena) { cudaFree(arena); arena=nullptr; }
    device_traffic().live-=bytes;
    bytes=0;
    return status;
  }

  ~Pending() {
    if (bytes) drain();
    if (blas.h) {
      cublasDestroy(blas.h);
      blas.h=nullptr;
    }
    if (stream) cudaStreamDestroy(stream);
  }
};

Batch::Batch()=default;
Batch::~Batch()=default;

void Batch::submit(const std::vector<double>& eig, std::size_t cap, double mix) {
  if (pending_) throw runtime_error("deci batch already submitted");
  if (products.empty()) return;
  // With an explicit shared cap, keep the original serialization across
  // state teams and release the lock before returning to the host queue.
  static std::mutex limited;
  std::unique_lock<std::mutex> guard(limited,std::defer_lock);
  if (cap) guard.lock();
  check(cudaSetDevice(Caspt2Device::current()));
  auto job=std::make_unique<Pending>();
  job->init();
  auto& schedule=job->schedule;
  schedule.rates=device_rates(Caspt2Device::current());
  const auto stream=job->stream;
  const auto h=job->blas.h;
  reused_words=upload_words=0;
  if (input_words>INT_MAX || scratch_words>INT_MAX-input_words)
    throw runtime_error("deci input and scratch size");
  size_t work=0;
  for (const auto& p : products) {
    const int dest=p.scratch_offset>=0 ? p.scratch_offset : p.offset;
    const size_t space=p.scratch_offset>=0 ? scratch_words : result.size();
    if (p.m<=0 || p.n<=0 || p.k<=0 || p.m>INT_MAX/p.k || p.n>INT_MAX/p.k || p.m>INT_MAX/p.n ||
        dest<0 || size_t(dest)+size_t(p.m)*p.n>space)
      throw runtime_error("deci product dimensions");
    for (const auto* pack : {&p.a,&p.b})
      if (pack->terms<1 || pack->terms>3 || pack->count<1 || pack->count>65535 ||
          pack->start<0 || size_t(pack->start)+pack->count>tiles.size())
        throw runtime_error("deci operand bounds");
    if (p.extent[0]) layout(p);
    if (direct_dot(p,tiles)) {
      work=std::max(work,size_t(grid_width(p.a))*p.a.count);
      continue;
    }
    const size_t mn=size_t(p.m)*p.n;
    // All generated alternatives use at most the original number of
    // partials. Reserve their union before binding the optional encoder.
    const int count=p.k/plan_product({},p.m,p.n,p.k,0,0).width;
    const size_t partial=count>1 ? mn*count : 0;
    if (partial>size_t(INT_MAX)) throw runtime_error("deci split too large");
    if (p.transform && (p.transform==INT_MIN || (p.m*p.k)%std::abs(p.transform) ||
        p.matrix<0 || size_t(p.matrix)+size_t(std::abs(p.transform))*std::abs(p.transform)>input_words))
      throw runtime_error("deci transform dimensions");
    const size_t tail=partial+(routed(p) ? mn : 0);
    work=std::max(work,(size_t(p.m)+p.n)*p.k+std::max(tail,p.transform ? size_t(p.m)*p.k : 0));
  }
  peak=(input_words+scratch_words+eig.size()+result.size()+work)*sizeof(double)+tiles.size()*sizeof(Tile);
  MemoryBudget budget;
  check(cudaMemGetInfo(&budget.free,&budget.total));
  // Two such batches cannot coexist even on an otherwise idle device.
  // Competing state teams must not both plan against the same free bytes.
  // Retain asynchronous submission for smaller graphs and recheck after
  // the previous large batch has drained and released its arena.
  if (!cap && peak>MemoryBudget{budget.total,budget.total}.available(.8)/2) {
    guard.lock();
    check(cudaMemGetInfo(&budget.free,&budget.total));
    std::printf("CASPT2_GPU_SERIAL products=%zu planned_bytes=%zu free_bytes=%zu\n",
                products.size(),peak,budget.free);
  }
  auto& spill=job->spill;
  const size_t available=budget.available(.8,cap);
  if (peak>available) {
    spill.plan(*this,peak-available,mix);
    peak-=size_t(spill.size)*sizeof(double);
  }
  job->transfer.init(input_words-spill.size,result.size());
  job->allocate(peak);
  auto* data=static_cast<double*>(job->arena);
  auto* scratch=data+(input_words-spill.size);
  const Split split{spill.mapped,data,spill.start,spill.size};
  auto* e=scratch+scratch_words;
  auto* out=e+eig.size();
  auto* workspace=out+result.size();
  auto* descriptors=reinterpret_cast<Tile*>(workspace+work);
  check(cudaMemcpyAsync(descriptors,tiles.data(),tiles.size()*sizeof(Tile),cudaMemcpyHostToDevice,stream));
  if (!eig.empty()) check(cudaMemcpyAsync(e,eig.data(),eig.size()*sizeof(double),cudaMemcpyHostToDevice,stream));
  device_traffic().h2d+=tiles.size()*sizeof(Tile)+eig.size()*sizeof(double);
  size_t logical=0;
  for (auto input : inputs) {
    if (input.count>input_words-logical) throw runtime_error("deci input bounds");
    const size_t skip=logical==size_t(spill.start) ? spill.size : 0;
    logical+=input.count;
    if (skip>input.count || input.count-skip>input_words-spill.size-upload_words)
      throw runtime_error("deci input span");
    input.base+=skip;
    input.count-=skip;
    if (input.count) job->transfer.copy(data+upload_words,input,stream);
    device_traffic().h2d+=input.count*sizeof(double);
    upload_words+=input.count;
  }
  if (upload_words!=input_words-spill.size) throw runtime_error("deci input size");
  if (mix!=0.) {
    if (inputs.size()<2 || inputs[0].count!=inputs[1].count || inputs[0].count>INT_MAX)
      throw runtime_error("density input shape");
    const int size=inputs[0].count;
    double* l=data+(size-spill.size);
    if (spill.size) check(cublasDaxpy(h,spill.size,&mix,spill.mapped,1,l,1));
    if (size>spill.size) check(cublasDaxpy(h,size-spill.size,&mix,data,1,l+spill.size,1));
  }
  auto consume=[&](size_t index) {
    if (!epilogue) return;
    if (!spill.size) epilogue(context,stream,data,scratch,out,index);
    else {
      const auto& g=*static_cast<const Graph*>(context);
      graph_step(context,stream,data,scratch,out,index,g.fock>=spill.start ? spill.size : 0);
    }
  };
  consume(size_t(-1));
  Panel prev[2]{};
  const Graph* graph=epilogue==graph_launch && !spill.size ? static_cast<const Graph*>(context) : nullptr;
#ifdef BAGEL_GEMMUL8
  if (graph && !cap) {
    schedule.moduli=graph->moduli;
    schedule.spare=std::min(available-peak,peak/8);
  }
#endif
  size_t next_group=0;
  for (size_t index=0;index<products.size();++index) {
    const auto& p=products[index];
    if (graph && next_group<graph->traces.size() && graph->traces[next_group].first==index) {
      const auto group=graph->traces[next_group++];
      const int n=group.count;
      if ((n!=2 && n!=4 && n!=6) || products.size()-index<size_t(n))
        throw runtime_error("deci trace count");
      const int count=grid_width(p.a)*p.a.count;
      // Only use existing scratch. A preceding or following graph may
      // have a much smaller high-water mark than all trace partials.
      if (work>=size_t(n)*count) {
        prev[0]=prev[1]=Panel{};
        const dim3 grid(grid_width(p.a),p.a.count);
        const Tile *a=descriptors+p.a.start, *b=descriptors+p.b.start,
                   *c=descriptors+products[index+1].b.start;
        if (n==6) trace_tiles<6><<<grid,256,0,stream>>>(group,a,b,c,data,e,workspace);
        else if (n==4) trace_tiles<4><<<grid,256,0,stream>>>(group,a,b,c,data,e,workspace);
        else trace_tiles<2><<<grid,256,0,stream>>>(group,a,b,c,data,e,workspace);
        check(cudaGetLastError());
        for (int j=0;j<n;++j) {
          const auto& op=products[index+j];
          double* dst=op.scratch_offset>=0 ? scratch+op.scratch_offset : out+op.offset;
          dot_reduce<<<1,256,0,stream>>>(count,workspace+j*count,dst,op.alpha,op.accumulate!=0);
          check(cudaGetLastError());
          consume(index+j);
        }
        index+=n-1;
        continue;
      }
    }
    double* target=p.scratch_offset>=0 ? scratch+p.scratch_offset : out+p.offset;
    if (direct_dot(p,tiles)) {
      prev[0]=prev[1]=Panel{};
      const dim3 grid(grid_width(p.a),p.a.count);
      if (spill.size) dot_tiles<<<grid,256,0,stream>>>(descriptors+p.a.start,descriptors+p.b.start,split,e,workspace);
      else dot_tiles<<<grid,256,0,stream>>>(descriptors+p.a.start,descriptors+p.b.start,data,e,workspace);
      check(cudaGetLastError());
      dot_reduce<<<1,256,0,stream>>>(grid.x*grid.y,workspace,target,p.alpha,p.accumulate!=0);
      check(cudaGetLastError());
      consume(index);
      continue;
    }
    Panel panel[2]={{&p.a,p.m*p.k,p.transform,p.matrix},{&p.b,p.n*p.k}};
    const bool aa=panel[0].matches(prev[0],tiles), bb=panel[1].matches(prev[1],tiles);
    const bool ab=panel[0].matches(prev[1],tiles), ba=panel[1].matches(prev[0],tiles);
    const bool swap=(size_t(ab)*panel[0].size+size_t(ba)*panel[1].size >
                     size_t(aa)*panel[0].size+size_t(bb)*panel[1].size);
    const bool reuse[2]={swap ? ab : aa,swap ? ba : bb};
    double* dst[2]={workspace,workspace+work-panel[!swap].size};
    double* tmp=workspace+panel[swap].size;
    for (int i=0;i<2;++i) {
      const Panel& src=panel[i];
      const int side=i^int(swap);
      if (reuse[i]) reused_words+=src.size;
      else {
        schedule.pack+=8.*src.size*(src.view->terms+1);
        double* to=src.transform ? tmp : dst[side];
        if (spill.size) materialize(*src.view,descriptors,split,e,to,stream);
        else materialize(*src.view,descriptors,data,e,to,stream);
        if (src.transform) {
          auto op=src;
          if (op.matrix>=spill.start) op.matrix-=spill.size;
          transform_a(h,op,data,tmp,dst[side]);
        }
      }
      prev[side]=src;
    }
    contract(h,p,dst[swap],dst[!swap],tmp,target,stream,schedule);
    consume(index);
    if (p.scratch_offset>=0)
      for (auto& saved : prev)
        if (saved.reads_scratch(tiles,input_words)) saved=Panel{};
  }
  if (schedule.route) peak+=schedule.route->bytes();
  if (graph && graph->profile) {
    const auto stats=schedule.route ? schedule.route->stats : ozaki::Stats{};
    std::printf("CASPT2_GPU_COST calibrated=%d products=%zu split=%zu flops=%.0f gemm_bytes=%.0f "
                "pack_bytes=%.0f upload=%zu download=%zu budget=%zu peak=%zu native_us=%.3f "
                "candidate_us=%.3f requested=%d candidates=%zu int8_calls=%zu probes=%zu "
                "rejected=%zu error=%.5g ratio=%.4g encoder_bytes=%zu\n",
                int(calibrated(schedule.rates)),products.size(),schedule.split,schedule.flops,
                schedule.bytes,schedule.pack,8*upload_words,8*result.size(),available,peak,
                schedule.native_us,schedule.candidate_us,schedule.moduli,schedule.considered,
                stats.ozaki_calls,stats.ozaki_probes,stats.ozaki_rejected,stats.ozaki_error,
                stats.ozaki_ratio,schedule.route ? schedule.route->bytes() : size_t(0));
  }
  // Pinned staging keeps submission asynchronous even for pageable output.
  // The copy runs after all input DMA in this stream, so the pages are free.
  job->host_result=job->transfer.pages && result.size()<=job->transfer.capacity ?
      job->transfer.pages : result.data();
  if (!result.empty())
    check(cudaMemcpyAsync(job->host_result,out,result.size()*sizeof(double),cudaMemcpyDeviceToHost,stream));
  device_traffic().d2h+=result.size()*sizeof(double);
  pending_=std::move(job);
  if (spill.size) std::printf("CASPT2_GPU_DECI_OFFLOAD mapped=%zu offset=%zu device=%zu input=%zu\n",
      size_t(spill.size)*8,size_t(spill.start)*8,peak,upload_words*8);
  if (guard.owns_lock()) finish();
}

void Batch::finish() {
  if (!pending_) return;
  auto job=std::move(pending_);
  check(job->drain());
  if (!result.empty() && job->host_result!=result.data())
    std::memcpy(result.data(),job->host_result,result.size()*sizeof(double));
  for (double x : result)
    if (!std::isfinite(x)) throw runtime_error("deci nonfinite product");
}

void Batch::run(const std::vector<double>& eig, std::size_t cap, double mix) {
  submit(eig,cap,mix);
  finish();
}
} } }

#include <src/smith/caspt2/generated_v2/deci_opaque.cuh>

namespace bagel { namespace gpu { namespace deci {

namespace {
void graph_step(void* ctx,void* queue,double* data,double* scratch,double* out,size_t index,int shift) {
    auto& graph=*static_cast<Graph*>(ctx);
    auto stream=static_cast<cudaStream_t>(queue);
    if (index==size_t(-1)) {
      graph.next=0;
      graph.relayed=0;
      check(cudaMemsetAsync(out,0,graph.offsets[5]*sizeof(double),stream));
      return;
    }
    while (graph.relayed<graph.relays.size() && graph.relays[graph.relayed].after==index) {
      const auto& r=graph.relays[graph.relayed++];
      Layout shape{};
      std::copy_n(r.extent,4,shape.extent);
      std::copy_n(r.stride,4,shape.stride);
      store_product<<<1+(r.size-1)/256,256,0,stream>>>(r.size,shape,r.scale,false,
          scratch+r.from,(r.output ? out : scratch)+r.to);
      check(cudaGetLastError());
    }
    while (graph.next<graph.projections.size() && graph.projections[graph.next].after==index) {
      const auto& job=graph.projections[graph.next++];
      double* dest[5];
      for (int i=0;i<5;++i) dest[i]=out+graph.offsets[i];
      accumulate_opaque(job.task,graph.active,scratch+job.offset,data+(graph.fock-shift),dest,stream);
    }
}
}  // namespace

void Graph::bind(Batch& batch) {
  next=0;
  batch.context=this;
  batch.epilogue=graph_launch;
}

} } }

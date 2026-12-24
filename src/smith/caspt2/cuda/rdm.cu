// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/rdm.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/pt2/cuda/csf_pairs.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>
#include <mutex>

namespace bagel { namespace gpu {
namespace {

// Adjoint the orbital pair and group D/F panels by their common prefix of B.
__global__ void pack_caspt2_rhs(int n, int bw, int panels, size_t rows, int k,
                                const double* in, const int* ids, double* out) {
  const int p=n*n, c=blockIdx.y%p, panel=blockIdx.y/p;
  const int c0=c/bw*bw, dc=min(bw,p-c0);
  const size_t src=size_t(ids ? ids[panel] : panel)*p+c%n*n+c/n;
  const int dst=c0*panels+panel*dc+c-c0;
  const int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row<k) out[size_t(k)*dst+row]=in[rows*src+row];
}

std::mutex gram_device;
Caspt2GramBatch* active_batch = nullptr; // non-owning, under gram_device

struct GramShape {
  int n, p, h, bw, panels, cols;
  size_t rows, singles, count, per_row;

  GramShape(int n, size_t nr, int width, size_t np, const CiCsr& ex, const vector<vector<double>>& grams)
    : n(n), bw(width), rows(nr), count(0) {
    if (n<1 || n>40 || !rows || rows>INT_MAX || bw<1 || bw>n*n || !np || np>65535u/(n*n))
      throw runtime_error("unsupported_dimensions");
    p=n*n;
    h=p*(p+1)/2;
    panels=int(np);
    cols=p*panels;
    singles=rows*p;
    per_row=sizeof(double)*(h+cols);
    if (!ex.offsets || !ex.columns || !ex.values || grams.size()!=size_t((p+bw-1)/bw))
      throw runtime_error("invalid_input");
    for (int c=0; c<p; c+=bw) {
      const int end=std::min(p,c+bw);
      const size_t len=size_t(end)*(end+1)/2*(end-c)*panels;
      if (grams[c/bw].size()!=len) throw runtime_error("invalid_gram_size");
      count+=len;
    }
  }

  size_t choose_tile(size_t budget, size_t fixed) const {
    if (fixed>=budget || (budget-fixed)/per_row<std::min(rows,size_t(p))) return 0;
    int dev,l2,sm;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,dev));
    check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev));
    const size_t target=std::max({size_t(p),size_t(sm)*32,size_t(l2)/(sizeof(double)*cols)});
    return std::min({rows,(budget-fixed)/per_row,(target+127)/128*128});
  }

  template<class Prepare>
  void accumulate(cublasHandle_t handle, size_t tile, double* packed, double* b, double* out,
                  vector<vector<double>>& grams, Prepare prepare) const {
    const double one=1.;
    for (size_t off=0; off<rows; off+=tile) {
      const int k=std::min(tile,rows-off);
      const double beta=off ? 1. : 0.;
      prepare(off,k);
      size_t pos=0;
      for (int c=0; c<p; c+=bw) {
        const int end=std::min(p,c+bw), m=end*(end+1)/2, width=(end-c)*panels;
        check(cublasDgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,width,k,&one,b,k,
                          packed+size_t(k)*c*panels,k,&beta,out+pos,m));
        pos+=size_t(m)*width;
      }
    }
    size_t pos=0;
    for (auto& gram:grams) {
      check(cudaMemcpy(gram.data(),out+pos,sizeof(double)*gram.size(),cudaMemcpyDeviceToHost));
      pos+=gram.size();
      device_traffic().d2h+=sizeof(double)*gram.size();
      for (double x:gram) if (!std::isfinite(x)) throw runtime_error("nonfinite");
    }
  }

  void contract(cublasHandle_t handle, size_t tile, CiCsr ops, const double* first_t,
                const double* input, const int* ids, double* packed, double* b, double* out,
                vector<vector<double>>& grams) const {
    accumulate(handle,tile,packed,b,out,grams,[&](size_t off,int k) {
      csf_pairs<true><<<csf_prefix_grid(k,p),dim3(32,8)>>>(n,rows,off,k,ops,first_t,b);
      check(cudaGetLastError());
      pack_caspt2_rhs<<<dim3(1+(k-1)/256,cols),256>>>(n,bw,panels,rows,k,input+off,ids,packed);
      check(cudaGetLastError());
    });
  }
};

// Shared storage may be initialized and destroyed by different state
// workers. Track its size in the batch, not in a thread-local live counter.
struct GramAllocation {
  double* p = nullptr;
  size_t bytes = 0;
  GramAllocation() = default;
  GramAllocation(const GramAllocation&) = delete;
  GramAllocation& operator=(const GramAllocation&) = delete;
  ~GramAllocation() { if (p) cudaFree(p); }
  void reserve(size_t n) {
    if (n<=bytes) return;
    if (p) {
      check(cudaFree(p));
      p=nullptr;
      bytes=0;
    }
    check(cudaMalloc(&p,n));
    bytes=n;
  }
};

void upload_gram(void* dst, const void* src, size_t bytes) {
  check(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice));
  device_traffic().h2d+=bytes;
}

// Keep only the transposed bra for random gathers. D/F columns on the
// right are read sequentially and can be packed one row tile at a time.
// When the excitation list is also too large, the tile must cover the
// *largest* slice over all orbital pairs, not the mean number of links.
Caspt2GramStats stream_gram(const GramShape& g, cublasHandle_t handle, size_t budget,
                            const GramCsf& csf, const vector<const double*>& rhs,
                            vector<vector<double>>& grams) {
  const auto& ex=csf.excitation;
  const size_t base=sizeof(double)*(g.singles+g.count);
  const size_t row_bytes=sizeof(uint64_t);
  const size_t edge_bytes=sizeof(uint32_t)+sizeof(double);
  const size_t h2d=device_traffic().h2d, d2h=device_traffic().d2h;
  if (base>=budget) throw runtime_error("budget");
  if (ex.offsets[0] || ex.offsets[g.singles]!=ex.nnz)
    throw runtime_error("invalid_csr");
  size_t entries=ex.nnz, ptrs=g.singles+1;
  size_t tile=entries<=budget/edge_bytes ?
      g.choose_tile(budget,base+row_bytes*ptrs+edge_bytes*entries) : 0;
  const bool sliced=!tile;
  if (sliced) {
    const size_t minimum=std::min(g.rows,size_t(g.p));
    tile=g.choose_tile(budget,base);
    while (tile) {
      ptrs=tile*g.p+1;
      entries=0;
      for (size_t off=0; off<g.rows; off+=tile) {
        const size_t k=std::min(tile,g.rows-off);
        size_t count=0;
        for (int c=0;c<g.p;++c) {
          const auto* a=ex.offsets+c*g.rows+off;
          count+=a[k]-a[0];
        }
        entries=std::max(entries,count);
      }
      const size_t need=base+tile*g.per_row+row_bytes*ptrs;
      if (need<=budget && entries<=(budget-need)/edge_bytes) break;
      tile=tile==minimum ? 0 : std::max(minimum,tile/2);
    }
    if (!tile) throw runtime_error("budget");
  }
  const size_t bytes=base+tile*g.per_row+row_bytes*ptrs+edge_bytes*entries;
  Buffer<> first_t, packed(g.cols*tile), b(g.h*tile), out(g.count), values(entries);
  Buffer<uint64_t> offsets(ptrs);
  Buffer<uint32_t> columns(entries);
  first_t.upload(csf.transposed,g.singles);
  if (!sliced) {
    offsets.upload(ex.offsets,ptrs);
    columns.upload(ex.columns,entries);
    values.upload(ex.values,entries);
  }
  vector<double> host(g.cols*tile), val(sliced ? entries : 0);
  vector<uint64_t> ptr(sliced ? ptrs : 0);
  vector<uint32_t> col(sliced ? entries : 0);
  g.accumulate(handle,tile,packed.p,b.p,out.p,grams,[&](size_t off,int k) {
    CiCsr ops{offsets.p,columns.p,values.p,entries};
    if (sliced) {
      size_t used=0;
      for (int c=0;c<g.p;++c) {
        const auto* a=ex.offsets+c*g.rows+off;
        const size_t num=a[k]-a[0];
        for (int i=0;i<k;++i) ptr[size_t(c)*k+i]=used+(a[i]-a[0]);
        if (num) {
          std::copy_n(ex.columns+a[0],num,col.data()+used);
          std::copy_n(ex.values+a[0],num,val.data()+used);
        }
        used+=num;
      }
      ptr[size_t(k)*g.p]=used;
      offsets.upload(ptr.data(),size_t(k)*g.p+1);
      if (used) {
        columns.upload(col.data(),used);
        values.upload(val.data(),used);
      }
      ops.nnz=used;
      csf_pairs<true,true><<<csf_prefix_grid(k,g.p),dim3(32,8)>>>(g.n,g.rows,off,k,ops,first_t.p,b.p);
    } else {
      csf_pairs<true><<<csf_prefix_grid(k,g.p),dim3(32,8)>>>(g.n,g.rows,off,k,ops,first_t.p,b.p);
    }
    check(cudaGetLastError());
    for (int c=0;c<g.p;++c) {
      const int c0=c/g.bw*g.bw, dc=std::min(g.bw,g.p-c0);
      const size_t src=g.rows*(c%g.n*g.n+c/g.n)+off;
      for (int j=0;j<g.panels;++j)
        std::copy_n(rhs[j]+src,k,host.data()+size_t(k)*(c0*g.panels+j*dc+c-c0));
    }
    packed.upload(host.data(),size_t(k)*g.cols);
  });
  return {tile,bytes,device_traffic().h2d-h2d,device_traffic().d2h-d2h,false,false,true,sliced};
}
} // namespace

struct Caspt2GramBatch::Storage {
  Blas blas;
  GramAllocation fixed, work;
  CiCsr ops{};
  double *df=nullptr, *first_t=nullptr;
  int device;
  size_t bytes() const { return fixed.bytes+work.bytes; }
};

Caspt2GramBatch::Caspt2GramBatch(const void* owner) : owner_(owner) {
  std::lock_guard<std::mutex> lock(gram_device);
  if (!active_batch) active_batch=this;
}

Caspt2GramBatch::~Caspt2GramBatch() {
  std::lock_guard<std::mutex> lock(gram_device);
  if (active_batch==this) active_batch=nullptr;
  if (storage_) {
    const int dev=storage_->device;
    int old=-1;
    cudaGetDevice(&old);
    if (old!=dev) cudaSetDevice(dev);
    storage_.reset();
    if (old>=0 && old!=dev) cudaSetDevice(old);
  }
}

Caspt2GramStats Caspt2GramBatch::run(const void* owner, int n, size_t rows, int bw, const CiCsr& ex,
                                    const double* df, int states, int bra, const vector<int>& panels,
                                    size_t limit, vector<vector<double>>& grams) {
  std::lock_guard<std::mutex> lock(gram_device);
  if (!active_batch || active_batch->owner_!=owner || states<=1) return {};
  const GramShape g(n,rows,bw,panels.size(),ex,grams);
  if (!df || bra<0 || bra>=states || states>INT_MAX/2) throw runtime_error("invalid_input");
  for (int i:panels) if (i<0 || i>=2*states) throw runtime_error("invalid_panel");
  auto& cache=active_batch->storage_;
  const int dev=Caspt2Device::current();
  check(cudaSetDevice(dev));
  if (cache && cache->device!=dev) return {};
  const size_t h2d=device_traffic().h2d, d2h=device_traffic().d2h;
  size_t available,total;
  check(cudaMemGetInfo(&available,&total));
  if (cache) available+=std::min(cache->bytes(),total-available);
  const size_t budget=MemoryBudget{available,total}.available(0.8,limit);
  const size_t offsets_bytes=sizeof(uint64_t)*(g.singles+1);
  const size_t columns_bytes=sizeof(uint32_t)*ex.nnz;
  const size_t values_bytes=sizeof(double)*ex.nnz;
  // Keep D/F and the transposed bra aligned, then store the CSR arrays.
  if (ex.nnz>budget/12 || g.singles>budget/sizeof(double)/(2*size_t(states)+1)) {
    cache.reset();
    return {};
  }
  const size_t input=2*size_t(states)*g.singles;
  const size_t fixed=sizeof(double)*(input+g.singles)+offsets_bytes+columns_bytes+values_bytes;
  const size_t extra=sizeof(double)*g.count+sizeof(int)*panels.size();
  const size_t tile=g.choose_tile(budget,fixed+extra);
  if (!tile || (cache && cache->bytes()>budget)) {
    cache.reset();
    return {};
  }
  const bool reused=bool(cache);
  try {
    if (!cache) {
      cache.reset(new Storage);
      cache->device=dev;
      check(cublasCreate(&cache->blas.h));
      cache->fixed.reserve(fixed);
      cache->df=cache->fixed.p;
      cache->first_t=cache->df+input;
      auto* values=cache->first_t+g.singles;
      auto* offsets=reinterpret_cast<uint64_t*>(values+ex.nnz);
      auto* columns=reinterpret_cast<uint32_t*>(offsets+g.singles+1);
      upload_gram(cache->df,df,input*sizeof(double));
      upload_gram(values,ex.values,values_bytes);
      upload_gram(offsets,ex.offsets,offsets_bytes);
      upload_gram(columns,ex.columns,columns_bytes);
      cache->ops={offsets,columns,values,ex.nnz};
    }
    cache->work.reserve(extra+tile*g.per_row);
    double* b=cache->work.p;
    double* packed=b+tile*g.h;
    double* out=packed+tile*g.cols;
    auto* ids=reinterpret_cast<int*>(out+g.count);
    upload_gram(ids,panels.data(),panels.size()*sizeof(int));
    const double one=1.,zero=0.;
    const double* d=cache->df+2*size_t(bra)*g.singles;
    check(cublasDgeam(cache->blas.h,CUBLAS_OP_T,CUBLAS_OP_T,g.p,int(rows),&one,d,int(rows),
                      &zero,d,int(rows),cache->first_t,g.p));
    g.contract(cache->blas.h,tile,cache->ops,cache->first_t,cache->df,ids,packed,b,out,grams);
  } catch (...) {
    cache.reset();
    throw;
  }
  return {tile,cache->bytes(),device_traffic().h2d-h2d,device_traffic().d2h-d2h,true,reused};
}

Caspt2GramStats caspt2_gram(int n, size_t rows, int bw, const GramCsf& csf,
                            const vector<const double*>& rhs, size_t limit,
                            vector<vector<double>>& grams) {
  const auto& ex=csf.excitation;
  const GramShape g(n,rows,bw,rhs.size(),ex,grams);
  if (!csf.transposed || std::find(rhs.begin(),rhs.end(),nullptr)!=rhs.end())
    throw runtime_error("invalid_input");
  std::lock_guard<std::mutex> lock(gram_device);
  check(cudaSetDevice(Caspt2Device::current()));
  const size_t h2d=device_traffic().h2d, d2h=device_traffic().d2h;
  Blas blas;
  check(cublasCreate(&blas.h));
  size_t available,total;
  check(cudaMemGetInfo(&available,&total));
  const size_t budget=MemoryBudget{available,total}.available(0.8,limit);
  if (ex.nnz>budget/(sizeof(uint32_t)+sizeof(double)))
    return stream_gram(g,blas.h,budget,csf,rhs,grams);
  const size_t fixed=sizeof(uint64_t)*(g.singles+1)+(sizeof(uint32_t)+sizeof(double))*ex.nnz
                    +sizeof(double)*(g.singles+rows*g.cols+g.count);
  const size_t tile=g.choose_tile(budget,fixed);
  if (!tile) return stream_gram(g,blas.h,budget,csf,rhs,grams);
  Buffer<uint64_t> offsets;
  Buffer<uint32_t> columns;
  Buffer<> values,first_t,input(rows*g.cols),packed(tile*g.cols),b(tile*g.h),out(g.count);
  offsets.upload(ex.offsets,g.singles+1);
  columns.upload(ex.columns,ex.nnz);
  values.upload(ex.values,ex.nnz);
  first_t.upload(csf.transposed,g.singles);
  for (int s=0; s<g.panels; ++s)
    upload_gram(input.p+s*g.singles,rhs[s],sizeof(double)*g.singles);
  const CiCsr ops{offsets.p,columns.p,values.p,values.count};
  g.contract(blas.h,tile,ops,first_t.p,input.p,nullptr,packed.p,b.p,out.p,grams);
  return {tile,fixed+tile*g.per_row,device_traffic().h2d-h2d,device_traffic().d2h-d2h};
}

} }

#include <src/smith/caspt2/cuda/table_free_rdm.cuh>

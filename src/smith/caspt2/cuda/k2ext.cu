// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/k2ext.h>
#include <src/pt2/nevpt2/cuda/ozaki.cuh>
#include <src/util/cuda/runtime.cuh>
#include <src/util/cuda/resources.h>
#include <climits>
#include <cmath>
#include <cstdio>

namespace bagel { namespace gpu {
namespace {

void syrk(cublasHandle_t h, int q, int p, const double* b, double* out, int ld) {
  const double one=1., zero=0.;
  check(cublasDsyrk(h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,p,q,&one,b,q,&zero,out,ld));
}

struct Trial {
  size_t scratch=0;
  int width=0, calls=0, reuse=0, checked=0, failed=0, absolute=0;
  double error=0., relative=0., native_ms=0., ozaki_ms=0.;
  const char* reason="unavailable";
};

#ifdef BAGEL_GEMMUL8
namespace probe = nevpt2_ozaki::detail;

// SYRK only defines the lower triangle. Complete its symmetric matrix
// before the full Frobenius comparison, including both copies of each pair.
__global__ void complete(int p, double* a, double* b) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y;
  if (i<j && j<p) {
    a[i+p*j]=a[j+p*i];
    b[i+p*j]=b[j+p*i];
  }
}

bool valid(Trial& t, size_t count, const double* ref, const double* candidate, double* work) {
  probe::compare<<<probe::blocks,probe::threads,0,cudaStreamPerThread>>>(count,ref,candidate,work);
  check(cudaGetLastError());
  double sums[3*probe::blocks];
  check(cudaMemcpy(sums,work,sizeof(sums),cudaMemcpyDeviceToHost));
  device_traffic().d2h+=sizeof(sums);
  double aa=0.,bb=0.,dd=0.;
  for (unsigned i=0; i<probe::blocks; ++i) {
    aa+=sums[3*i];
    bb+=sums[3*i+1];
    dd+=sums[3*i+2];
  }
  t.checked=1;
  const double scale=std::sqrt(std::max(aa,bb));
  t.error=std::sqrt(dd);
  t.relative=scale ? t.error/scale : 0.;
  t.failed=!std::isfinite(aa+bb+dd) || t.error>1.e-12*std::max(1.,scale);
  t.absolute=!t.failed && t.error>1.e-12*scale;
  return !t.failed;
}

// Auto times one full off-diagonal square against the corresponding
// DGEMM. Only identical shapes can reuse that decision. Check mode
// compares the entire resulting Gram with the original FP64 SYRK.
const char* try_ozaki(cublasHandle_t h,int q,int p,const double* b,double* gram,
                      int mode,int moduli,size_t budget,Trial& t) {
  const bool audit=mode==2;
  const int groups=std::max(4,(p+4095)/4096);
  const int width=(p/groups)/128*128;
  const bool tiled=width>=1024 && q>=512 && double(width)*width*q>=5.e8;
  if (!audit && !tiled) return "small";
  if (q>65536) return "dimensions"; // Bound each signed INT8 dot within INT32.
  int dev,major,minor;
  check(cudaGetDevice(&dev));
  check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev));
  check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev));
  if (10*major+minor<75) return "unsupported";

  const double one=1.,zero=0.;
  const int w=t.width=tiled ? width : p;
  auto product=[&](int i,int j,double* dst,int ld,void* work) {
    if (!tiled)
      return gemmul8::syrk<double>(h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,p,q,&one,b,q,
                                   &zero,dst,ld,moduli,true,work);
    return gemmul8::gemm<double>(h,CUBLAS_OP_T,CUBLAS_OP_N,w,w,q,&one,b+size_t(i)*q,q,
                                 b+size_t(j)*q,q,&zero,dst,ld,moduli,true,work,
                                 nullptr,nullptr,true,false,j!=0,false);
  };
  const double query=product(0,0,gram,p,nullptr).at(0);
  if (!(query>0. && query<1.e12)) return "workspace";
  const size_t work_bytes=std::max(probe::validation_bytes,(size_t(query)+255)&~size_t(255));
  const size_t count=audit ? size_t(p)*p : size_t(w)*w;
  const size_t need=work_bytes+count*sizeof(double);
  if (need>budget) return "budget";
  Buffer<unsigned char> work(need);
  t.scratch=need;
  double* tmp=reinterpret_cast<double*>(work.p+work_bytes);
  int* flag=reinterpret_cast<int*>(work.p);
  check(cudaMemsetAsync(flag,0,sizeof(int),cudaStreamPerThread));
  probe::screen<<<probe::blocks,probe::threads,0,cudaStreamPerThread>>>(size_t(p)*q,b,flag);
  check(cudaGetLastError());
  int bad;
  check(cudaMemcpy(&bad,flag,sizeof(int),cudaMemcpyDeviceToHost));
  device_traffic().d2h+=sizeof(int);
  if (bad) return "range";

  probe::Event start,mid,stop;
  start.record();
  if (!audit) {
    product(w,0,tmp,w,work.p);
    check(cudaGetLastError());
    mid.record();
    // The rest of gram is still empty, so use it as contiguous reference.
    check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,w,w,q,&one,b+size_t(w)*q,q,b,q,&zero,gram,w));
    stop.record();
    const bool pass=valid(t,count,gram,tmp,reinterpret_cast<double*>(work.p));
    t.ozaki_ms=mid.since(start);
    t.native_ms=stop.since(mid);
    if (!pass) return "verification";
    // Leave headroom for the panel copies and the smaller diagonal SYRKs.
    if (!(t.ozaki_ms>0. && 1.15*t.ozaki_ms<t.native_ms)) return "timing";
    check(cudaMemcpy2DAsync(gram+w,p*sizeof(double),tmp,w*sizeof(double),w*sizeof(double),w,
                            cudaMemcpyDeviceToDevice,cudaStreamPerThread));
    ++t.calls;
  }
  if (!tiled) {
    product(0,0,gram,p,work.p);
    ++t.calls;
  } else {
    const int full=p/w*w;
    for (int i=0;i<full;i+=w) {
      syrk(h,q,w,b+size_t(i)*q,gram+i+size_t(p)*i,p);
      // Within this row of tiles the left input is invariant. Its packed
      // representation survives successive GEMMul8 calls in the same work.
      for (int j=0;j<i;j+=w) {
        if (!audit && i==w) continue;
        product(i,j,gram+i+size_t(p)*j,p,work.p);
        check(cudaGetLastError());
        ++t.calls;
        t.reuse+=j!=0;
      }
    }
    if (full<p) {
      const double* tail=b+size_t(full)*q;
      check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,p-full,full,q,&one,tail,q,b,q,&zero,gram+full,p));
      syrk(h,q,p-full,tail,gram+full+size_t(p)*full,p);
    }
  }
  check(cudaGetLastError());
  if (audit) {
    mid.record();
    syrk(h,q,p,b,tmp,p);
    stop.record();
    complete<<<dim3((p+31)/32,(p+7)/8),dim3(32,8),0,cudaStreamPerThread>>>(p,tmp,gram);
    check(cudaGetLastError());
    const bool pass=valid(t,count,tmp,gram,reinterpret_cast<double*>(work.p));
    t.ozaki_ms=mid.since(start);
    t.native_ms=stop.since(mid);
    if (!pass) return "verification";
  }
  return nullptr;
}
#endif

// Each CTA owns a 32x32 tile and its transpose. Only diagonal subtiles
// need to reflect individual elements across the SYRK boundary.
__global__ void unpack(const double* gram, size_t p, const K2Tile* tiles, double* out, int* bad) {
  const K2Tile t=tiles[blockIdx.x];
  const int i=32*blockIdx.y, j=32*blockIdx.z;
  if (i>=t.m || j>=t.n || (t.row==t.col && i<j)) return;
  const bool diagonal=t.row==t.col && i==j;
  const int x=threadIdx.x, y=threadIdx.y;
  __shared__ double tile[32][33];
  for (int k=y;k<32;k+=8) {
    if (i+x>=t.m || j+k>=t.n) continue;
    const int r=t.row+i+x, c=t.col+j+k;
    const double v=gram[r>=c ? r+p*c : c+p*r];
    if (!isfinite(v)) atomicExch(bad,1);
    out[t.direct+i+x+size_t(t.m)*(j+k)]=v;
    tile[k][x]=v;
  }
  if (diagonal) return;
  __syncthreads();
  for (int k=y;k<32;k+=8)
    if (i+k<t.m && j+x<t.n)
      out[t.reverse+j+x+size_t(t.n)*(i+k)]=tile[x][k];
}

// The destination is a host SMITH tensor. In the memory-limited route
// compute only its lower blocks, copy them once, then form the reciprocal
// views in their final host locations. The CPU recovery path replaces the
// entire tensor if a product or a transfer fails.
void panel_gram(cublasHandle_t h, int q, int p, const double* factors,
                const vector<K2Tile>& tiles, double* output, size_t budget,
                size_t& bytes, bool resident, int side) {
  const size_t capacity=budget/sizeof(double), input=size_t(q)*p;
  // Reuse all host factors if there is room for a useful output panel.
  side=std::min(side,4096);
  const size_t minimum=std::min(side,128);
  const bool stream=!resident && capacity<input+minimum*minimum;
  auto words=[&](size_t width) {
    return width*width+(resident ? 0 : stream ? 2*width*q : input);
  };
  while (side && words(side)>capacity) side/=2;
  if (!side) throw runtime_error("budget");
  bytes=words(side)*sizeof(double);
  Buffer<> work(words(side));
  double* const panel=work.p;
  double* const saved=panel+size_t(side)*side;
  if (!resident && !stream) {
    check(cudaMemcpy(saved,factors,input*sizeof(double),cudaMemcpyHostToDevice));
    device_traffic().h2d+=input*sizeof(double);
  }
  auto columns=[&](int start,int n,double* tmp) {
    const size_t offset=size_t(start)*q;
    if (!stream) return (resident ? factors : saved)+offset;
    check(cudaMemcpyAsync(tmp,factors+offset,size_t(n)*q*sizeof(double),
                          cudaMemcpyHostToDevice,cudaStreamPerThread));
    device_traffic().h2d+=size_t(n)*q*sizeof(double);
    return static_cast<const double*>(tmp);
  };
  const double one=1.,zero=0.;
  size_t downloaded=0;
  for (const auto& t:tiles) {
    for (int j=0;j<t.n;) {
      const int n=std::min(side,t.n-j);
      const double* right=columns(t.col+j,n,saved);
      for (int i=t.row==t.col ? j : 0;i<t.m;) {
        const int m=std::min(side,t.m-i);
        const bool diagonal=t.row+i==t.col+j;
        if (diagonal) {
          syrk(h,q,m,right,panel,m);
        } else {
          const double* left=columns(t.row+i,m,stream ? saved+size_t(side)*q : saved);
          check(cublasDgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,q,&one,left,q,right,q,&zero,panel,m));
        }
        double* direct=output+t.direct+i+size_t(t.m)*j;
        double* reverse=output+t.reverse+j+size_t(t.n)*i;
        check(cudaMemcpy2DAsync(direct,size_t(t.m)*sizeof(double),panel,size_t(m)*sizeof(double),
                                size_t(m)*sizeof(double),n,cudaMemcpyDeviceToHost,cudaStreamPerThread));
        check(cudaStreamSynchronize(cudaStreamPerThread));
        downloaded+=size_t(m)*n;
        device_traffic().d2h+=size_t(m)*n*sizeof(double);
        // Diagonal panels alias their transpose. Never read the upper
        // triangle left undefined by SYRK.
        for (int y=0;y<n;y+=32)
          for (int x=diagonal ? y : 0;x<m;x+=32)
            for (int col=y;col<std::min(y+32,n);++col)
              for (int row=diagonal ? std::max(x,col) : x;row<std::min(x+32,m);++row) {
                const double value=direct[row+size_t(t.m)*col];
                if (!std::isfinite(value)) throw runtime_error("nonfinite");
                reverse[col+size_t(t.n)*row]=value;
              }
        i+=m;
      }
      j+=n;
    }
  }
  std::printf("CASPT2_GPU_K2EXT_PLAN layout=panels backend=fp64 side=%d stream=%d bytes=%zu "
              "budget=%zu d2h_bytes=%zu reason=budget_or_dimensions\n",
              side,int(stream),bytes,budget,downloaded*sizeof(double));
}

bool build_gram(int q, int p, const double* factors, const vector<K2Tile>& tiles,
                double* output, size_t limit, size_t& bytes, bool resident) {
  if (!factors || !output || q<=0 || p<=0 || tiles.empty() || tiles.size()>INT_MAX)
    throw runtime_error("unsupported_dimensions");
  const size_t count=size_t(p)*p, input=size_t(q)*p, io=resident ? count : std::max(count,input);
  int m=0,n=0;
  for (const auto& t:tiles) {
    if (t.m<=0 || t.n<=0 || t.col<0 || t.row<t.col || t.m>p-t.row || t.n>p-t.col ||
        (t.row==t.col ? t.m!=t.n : t.col+t.n>t.row) ||
        std::max(t.direct,t.reverse)>count-size_t(t.m)*t.n)
      throw runtime_error("tile_dimensions");
    m=std::max(m,t.m);
    n=std::max(n,t.n);
  }
  if (count>std::numeric_limits<size_t>::max()/sizeof(double) ||
      input>std::numeric_limits<size_t>::max()/sizeof(double)) throw runtime_error("unsupported_dimensions");
  check(cudaSetDevice(Caspt2Device::current()));
  Blas blas;
  check(cublasCreate(&blas.h));
  check(cublasSetStream(blas.h,cudaStreamPerThread));
  size_t free,total;
  check(cudaMemGetInfo(&free,&total));
  const size_t budget=MemoryBudget{free,total}.available(0.8,limit);
  const size_t overhead=tiles.size()*sizeof(K2Tile)+sizeof(int);
  if (count>INT_MAX || overhead>budget || count+io>(budget-overhead)/sizeof(double)) {
    panel_gram(blas.h,q,p,factors,tiles,output,budget,bytes,resident,std::max(m,n));
    return false;
  }
  bytes=(count+io)*sizeof(double)+overhead;

  // Reuse the input allocation for the final contiguous SMITH tensor.
  Buffer<> packed(io),gram(count);
  Buffer<K2Tile> blocks;
  Buffer<int> bad(1);
  blocks.upload(tiles);
  if (!resident) packed.upload(factors,input);
  const double* b=resident ? factors : packed.p;
  check(cudaMemsetAsync(bad.p,0,sizeof(int),cudaStreamPerThread));
  const int mode=Caspt2Device::ozaki();
  const int moduli=Caspt2Device::moduli();
  if (mode && (moduli<12 || moduli>20)) throw runtime_error("invalid_moduli");
  Trial trial;
  if (mode) {
#ifdef BAGEL_GEMMUL8
    try {
      trial.reason=try_ozaki(blas.h,q,p,b,gram.p,mode,moduli,budget-bytes,trial);
    } catch (const std::exception&) {
      cudaGetLastError();
      trial.reason="execution";
    }
#endif
    bytes+=trial.scratch;
    std::printf("CASPT2_GPU_OZAKI mode=%s backend=%s pairs=%d aux=%d width=%d calls=%d reuse=%d bytes=%zu "
                "checked=%d failed=%d abs_fallback=%d max_abs=%.12e max_rel=%.12e "
                "native_ms=%.6f ozaki_ms=%.6f reason=%s\n",
                mode==2 ? "check" : "auto",trial.reason ? "fp64" : "ozaki",p,q,trial.width,
                trial.calls,trial.reuse,trial.scratch,trial.checked,trial.failed,trial.absolute,
                trial.error,trial.relative,trial.native_ms,trial.ozaki_ms,trial.reason ? trial.reason : "none");
  }
  // Any rejected or incomplete candidate is overwritten in its entirety.
  if (trial.reason) syrk(blas.h,q,p,b,gram.p,p);
  unpack<<<dim3(tiles.size(),(m+31)/32,(n+31)/32),dim3(32,8),0,cudaStreamPerThread>>>(
      gram.p,p,blocks.p,packed.p,bad.p);
  check(cudaGetLastError());
  int invalid=0;
  bad.download(&invalid,1);
  if (invalid) throw runtime_error("nonfinite");
  packed.download(output,count);
  std::printf("CASPT2_GPU_K2EXT_PLAN layout=full backend=%s moduli=%d bytes=%zu budget=%zu "
              "d2h_bytes=%zu\n",trial.reason ? "fp64" : "ozaki",trial.reason ? 0 : moduli,
              bytes,budget,count*sizeof(double));
  return !trial.reason;
}
} // namespace

void k2ext_gram(int q, int p, const double* factors, const vector<K2Tile>& tiles,
                double* output, size_t limit, size_t& bytes) {
  build_gram(q,p,factors,tiles,output,limit,bytes,false);
}

void k2ext_gram_device(int q, int p, const double* factors, const vector<K2Tile>& tiles,
                       double* output, size_t limit, size_t& bytes) {
  build_gram(q,p,factors,tiles,output,limit,bytes,true);
}

void k2ext_gram_device(int q, int p, const double* factors, const vector<K2Tile>& tiles,
                       double* output, size_t limit, size_t& bytes, bool& used_ozaki) {
  used_ozaki=build_gram(q,p,factors,tiles,output,limit,bytes,true);
}

} }

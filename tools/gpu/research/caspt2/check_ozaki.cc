// SPDX-License-Identifier: GPL-3.0-or-later
// Complete SMITH tensors, with irregular tiles and a short last block.
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/k2ext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace bagel::gpu;
using Vector=std::vector<double>;
int checked=0, failed=0, absolute=0, accepted=0;
double max_abs=0., max_rel=0.;

void check(cudaError_t e) {
  if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void compare(const Vector& ref,const Vector& val) {
  double aa=0., bb=0., dd=0.;
  for (size_t i=0;i<ref.size();++i) {
    aa+=ref[i]*ref[i];
    bb+=val[i]*val[i];
    dd+=(ref[i]-val[i])*(ref[i]-val[i]);
  }
  ++checked;
  const double err=std::sqrt(dd), scale=std::sqrt(std::max(aa,bb));
  if (!std::isfinite(aa+bb+dd) || err>1.e-12*std::max(1.,scale)) ++failed;
  else if (err>1.e-12*scale) ++absolute;
  max_abs=std::max(max_abs,err);
  if (scale) max_rel=std::max(max_rel,err/scale);
}

void test(int q,int p,bool require) {
  const size_t count=size_t(p)*p;
  std::vector<K2Tile> tiles;
  size_t pos=0;
  const int block=std::min(211,p/2+5);
  for (int i=0;i<p;i+=block)
    for (int j=0;j<=i;j+=block) {
      const int m=std::min(block,p-i), n=std::min(block,p-j);
      tiles.push_back({i,j,m,n,pos,i==j ? pos : pos+m*n});
      pos+=m*n*(i==j ? 1 : 2);
    }
  if (pos!=count) throw std::runtime_error("bad test layout");
  std::mt19937 rng(8435);
  Vector b(size_t(q)*p), ref(count), out(count);
  for (auto& x:b) x=std::uniform_real_distribution<>(-.03,.03)(rng);
  std::fill_n(b.data(),q,0.); // Include one zero-norm column.
  struct Input {
    double* ptr=nullptr;
    ~Input() { cudaFree(ptr); }
  } dev;
  const size_t bytes=b.size()*sizeof(double);
  check(cudaMalloc(&dev.ptr,bytes));
  check(cudaMemcpy(dev.ptr,b.data(),bytes,cudaMemcpyHostToDevice));
  size_t host=0, base=0;
  k2ext_gram(q,p,b.data(),tiles,ref.data(),0,host);
  k2ext_gram_device(q,p,dev.ptr,tiles,out.data(),0,base);
  if (host!=base+(std::max(count,b.size())-count)*sizeof(double))
    throw std::runtime_error("wrong device input budget");
  compare(ref,out);
  if (p<256) {
    // Independently verify both orientations and all diagonal edge tiles.
    for (const auto& t:tiles)
      for (int j=0;j<t.n;++j)
        for (int i=0;i<t.m;++i) {
          double v=0.;
          for (int a=0;a<q;++a) v+=b[a+q*(t.row+i)]*b[a+q*(t.col+j)];
          out[t.direct+i+t.m*j]=v;
          out[t.reverse+j+t.n*i]=v;
        }
    compare(out,ref);
  }
  auto run=[&](int mode,size_t limit) {
    Caspt2Device selection(0,true,false,mode);
    size_t peak=0;
    bool used=false;
    k2ext_gram_device(q,p,dev.ptr,tiles,out.data(),limit,peak,used);
    if ((limit && peak>limit) || (used && peak<=base)) throw std::runtime_error("incorrect scratch accounting");
    compare(ref,out);
    accepted+=used;
    return used;
  };
  if (!run(2,0) && require) throw std::runtime_error("missing forced Ozaki result");
  if (run(1,0) && p<4096) throw std::runtime_error("small automatic probe");
  if (run(2,base)) throw std::runtime_error("did not fall back on workspace limit");
  // Force the native, sub-tile route with both borrowed and streamed B.
  const size_t cap=(2*size_t(q)+37)*37*sizeof(double);
  if (run(2,base-1) || run(0,cap)) throw std::runtime_error("panel route must use FP64");
  k2ext_gram(q,p,b.data(),tiles,out.data(),cap,host);
  if (host>cap) throw std::runtime_error("streamed panel exceeded budget");
  compare(ref,out);
  bool rejected=false;
  try { run(2,sizeof(double)-1); } catch (const std::runtime_error& e) { rejected=std::string(e.what())=="budget"; }
  if (!rejected) throw std::runtime_error("insufficient native budget accepted");
  // An under-range finite coefficient cannot be sent to the quantizer.
  if (p<256) {
    b[0]=0x1p-420;
    check(cudaMemcpy(dev.ptr,b.data(),sizeof(double),cudaMemcpyHostToDevice));
    k2ext_gram(q,p,b.data(),tiles,ref.data(),0,host);
    if (run(2,0)) throw std::runtime_error("exponent guard bypassed");
  }
  Vector copy(b.size());
  check(cudaMemcpy(copy.data(),dev.ptr,bytes,cudaMemcpyDeviceToHost));
  if (copy!=b) throw std::runtime_error("borrowed B was modified");
}
} // namespace

int main(int argc,char** argv) try {
  const bool require=argc==2 && std::string(argv[1])=="--require-ozaki";
  if (argc!=1 && !require) throw std::runtime_error("usage: check_ozaki [--require-ozaki]");
  check(cudaSetDevice(0));
  test(173,91,require);
  test(513,4113,require);
  std::printf("K2EXT_TEST checked=%d failed=%d abs_fallback=%d max_abs=%.12e max_rel=%.12e ozaki=%d\n",
              checked,failed,absolute,max_abs,max_rel,accepted);
  return failed!=0;
} catch (const std::exception& e) {
  std::fprintf(stderr,"K2EXT_TEST failure: %s\n",e.what());
  return 1;
}

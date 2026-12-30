// SPDX-License-Identifier: GPL-3.0-or-later
// Test both particle contractions with shared inputs, mixed row scales,
// guard words and invalid data. Time encoding and reconstruction too.
#include <src/cc/cuda/cc3_tensor.cuh>
#include <src/cc/cuda/cc3_gemm.cuh>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace bagel;
using namespace bagel::cc::cc3;
using gpu::check;

template<class F> double measure(F run) {
  cudaEvent_t start,stop;
  check(cudaEventCreate(&start));check(cudaEventCreate(&stop));
  run();
  check(cudaGetLastError());
  check(cudaEventRecord(start));
  constexpr int reps=4;
  for(int i=0;i<reps;++i) run();
  check(cudaGetLastError());
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  float ms;
  check(cudaEventElapsedTime(&ms,start,stop));
  check(cudaEventDestroy(start));check(cudaEventDestroy(stop));
  return ms/reps;
}

bool test(int o,int v,int op,int count,bool scaled) {
  int m=v,n=op==1 ? v*v : v,k=op==1 ? v : v*v;
  int ar=std::min(count,op==1 ? o*o : o),br=std::min(count,op==1 ? o : count);
  const int cs=count*m*n;
  gpu::Buffer<double> a(ar*m*k),b(br*n*k),c(cs),ref(cs);
  gpu::Buffer<double*> ptr(4*count);
  const auto words=tensor::words(v,count);
  // A one-word offset forces maximal alignment padding before the digit planes.
  gpu::Buffer<double> w(words+2);
  std::vector<double*> ids(4*count);
  for(int j=0;j<count;j++) {
    ids[j]=a.p+j%ar*m*k;
    ids[count+j]=b.p+j%br*n*k;
    ids[2*count+j]=ref.p+j*m*n;
    ids[3*count+j]=c.p+j*m*n;
  }
  ptr.upload(ids);
  std::mt19937_64 rng(13*o+v+op);
  std::uniform_real_distribution<double> value(-1.,1.);
  auto init=[&](gpu::Buffer<double>& buf) {
    std::vector<double> data(buf.count);
    for(size_t i=0;i<buf.count;++i) {
      int shift=scaled ? -(int(i/k)%50)*3 : 0;
      data[i]=std::ldexp(value(rng),shift);
    }
    std::fill_n(data.begin(),k,0.);
    data[k]=-1.;
    data[k+1]=std::nextafter(1.,0.);
    buf.upload(data);
  };
  init(a);init(b);
  auto reset=[&] {
    check(cudaMemset(ref.p,0x3f,cs*sizeof(double)));
    check(cudaMemset(c.p,0x3f,cs*sizeof(double)));
    check(cudaMemset(w.p,0x65,(words+2)*sizeof(double)));
  };
  auto fp64=[&] {
    device_detail::narrow<true,double>(m,n,k,1.,ptr.p,k,ptr.p+count,k,
                            op==4 ? 1. : 0.,ptr.p+2*count,count);
  };
  auto tc=[&] {
    tensor::product(m,n,k,ptr.p,ptr.p+count,ptr.p+3*count,count,op==4,w.p+1);
  };
  reset();
  double native=measure(fp64),proposed=measure(tc);
  reset();fp64();tc();check(cudaGetLastError());
  std::vector<double> x(cs),y(cs);
  ref.download(x.data(),cs);c.download(y.data(),cs);
  double delta=0.,norm=0.,maxerr=0.;
  for(int i=0;i<cs;++i) {
    const double d=x[i]-y[i];
    delta+=d*d;norm+=x[i]*x[i];maxerr=std::max(maxerr,std::abs(d));
  }
  double rel=std::sqrt(delta/std::max(1.,norm));
  bool ok=rel<=1.e-11 && maxerr<=1.e-11;
  long long left,right;
  check(cudaMemcpy(&left,w.p,8,cudaMemcpyDeviceToHost));
  check(cudaMemcpy(&right,w.p+words+1,8,cudaMemcpyDeviceToHost));
  ok=ok && left==0x6565656565656565LL && left==right;
  std::cout<<std::fixed<<std::setprecision(5)<<"o="<<o<<" v="<<v<<" op="<<op<<" count="<<count
           <<" scaled="<<scaled<<" fp64_ms="<<native<<" tensor_ms="<<proposed
           <<" speed_total="<<native/proposed<<std::scientific<<" max_abs="<<maxerr
           <<" rel_frob="<<rel<<" pass="<<ok<<std::endl;
  return ok;
}

bool errors() {
  const int m=8,n=m*m,k=m,count=1;
  gpu::Buffer<double> a(m*k),b(n*k),c(m*n),w(tensor::words(m,count));
  gpu::Buffer<double*> ptr(3);
  ptr.upload(std::vector<double*>{a.p,b.p,c.p});
  std::vector<double> xx(a.count,1.),yy(b.count,1.),zz(c.count);
  double bad[]={std::nan(""),std::numeric_limits<double>::infinity(),0x1p480,0x1p-482};
  for(int j=0;j<4;++j) {
    std::fill_n(xx.data()+j*k,k,bad[j]);
    std::fill_n(yy.data()+k*(j+9),k,bad[j]);
  }
  a.upload(xx);b.upload(yy);
  tensor::product(m,n,k,ptr.p,ptr.p+1,ptr.p+2,1,false,w.p);
  c.download(zz.data(),zz.size());
  for(int j=0;j<n;++j) for(int i=0;i<m;++i) {
    const bool invalid=i<4 || (j>=9 && j<13);
    if(invalid ? !std::isnan(zz[j*m+i]) : zz[j*m+i]!=double(k)) return false;
  }
  return true;
}

int main() {
  if(!tensor::available(70)) {
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr,tensor::detail::multiply));
    std::cout<<"Tensor route unavailable, ptx="<<attr.ptxVersion<<" binary="<<attr.binaryVersion<<std::endl;
    return 2;
  }
  bool pass=!tensor::available(127) && !tensor::available(1) && errors();
  std::cout<<"invalid_checks="<<pass<<std::endl;
  for(auto [o,v]:std::vector<std::pair<int,int>>{{13,59},{16,70},{19,71}})
    for(int op:{1,4})pass=test(o,v,op,std::min(288,20000000/(v*v*v)),false) && pass;
  for(int v:{2,7,16,17,31,32,33,63,126})
    for(int op:{1,4}) pass=test(3,v,op,v==126 ? 1:13,true) && pass;
  return pass ? 0 : 1;
}

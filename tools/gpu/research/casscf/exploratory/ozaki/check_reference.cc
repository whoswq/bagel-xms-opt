// SPDX-License-Identifier: GPL-3.0-or-later
// Check the symmetry assumed by probe.cu over the entire AO tensor.
// Separately calibrate the GPU dot algorithm against host binary128
// on a small deterministic subset. This is not the tensor comparison.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int n=778,q=2876;
std::vector<double> read_file(const std::string& path,size_t length) {
  std::vector<double> v(length);
  std::ifstream in(path,std::ios::binary);
  if(!in.read(reinterpret_cast<char*>(v.data()),length*sizeof(double)) || in.peek()!=EOF)
    throw std::runtime_error("Unexpected file size: "+path);
  return v;
}

int main(int argc,char** argv) try {
  if(argc!=2) throw std::runtime_error("usage: check_reference cluster_root");
  const std::string root=argv[1];
  auto b=read_file(root+"/rhf-step0-1220/gpuB",size_t(n)*n*q);
  auto v=read_file(root+"/metric-refine-1220/actual/device-factors.bin",q*(q+1));
  auto column=[&](int i,int j){return b.data()+(size_t(i)*n+j)*q;};
  for(int i=0;i<n;++i) for(int j=0;j<i;++j) {
    const auto x=column(i,j);
    if(!std::equal(x,x+q,column(j,i))) throw std::runtime_error("Asymmetric input");
  }
  std::printf("symmetric_pairs=%d auxiliary=%d\n",n*(n-1)/2,q);
  int count=0,mismatch=0,nonzero=0;
  double sum=0.,ref=0.;
  for(int i:{0,7,50,153,257,389,512,699,777}) for(int j:{i,std::max(0,i-1)}) {
    if(!i && count) continue;
    const auto x=column(i,j);
    for(int p=0;p<q;++p) {
      __float128 control=0;
      double hi=0.,lo=0.;
      for(int k=0;k<q;++k) {
        const double a=v[p+q*k],b=x[k];
        control+=__float128(a)*__float128(b);
        const double prod=a*b,t=hi+prod,z=t-hi;
        lo+=((hi-(t-z))+(prod-z))+std::fma(a,b,-prod);
        hi=t;
      }
      const double d=v[q*q+p],r=double(control)*d,s=(hi+lo)*d;
      if(!std::isfinite(r+s)) throw std::runtime_error("Nonfinite output");
      mismatch+=r!=s;
      nonzero+=r!=0.;
      sum+=(r-s)*(r-s);
      ref+=r*r;
      ++count;
    }
  }
  std::printf("sample_pairs=%d sample_elements=%d nonzero=%d mismatch=%d reference_norm=%.17g difference_norm=%.17g\n",
              count/q,count,nonzero,mismatch,std::sqrt(ref),std::sqrt(sum));
  return nonzero>0 && std::sqrt(sum)<=1.e-12*std::max(1.,std::sqrt(ref)) ? 0 : 1;
} catch(const std::exception& e) {
  std::fprintf(stderr,"%s\n",e.what());
  return 1;
}

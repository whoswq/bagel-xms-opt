// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/pt2/nevpt2/cuda/gram.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Vec = std::vector<double>;

void check(const char* name,const Vec& ref,const Vec& got) {
  double aa=0.,bb=0.,err=0.;
  for (size_t t=0;t<ref.size();++t) {
    const double diff=ref[t]-got[t];
    aa+=ref[t]*ref[t];
    bb+=got[t]*got[t];
    err+=diff*diff;
  }
  const double limit=1.e-12*std::max(1.,std::sqrt(std::max(aa,bb)));
  std::cout << ' ' << name << '=' << std::sqrt(err) << " limit=" << limit;
  if (!std::isfinite(err) || !(std::sqrt(err)<=limit)) throw std::runtime_error(name);
}

void test(int n,int rows,int tile,bool dual) {
  const int p=n*n, h=p*(p+1)/2, width=dual ? 2*p : p;
  Vec b(h*rows), s(p*rows), st(p*rows), v(p*p), vt(p*p), z(rows*width), slab(h*tile);
  Vec third(h*p), expected(h*width), gram3(h*p), gram(h*width);
  std::mt19937 rng(1196);
  std::uniform_real_distribution<double> random(-.1,.1);
  for (auto* data:{&s,&v}) for (double& x:*data) x=random(rng);
  for (int i=0;i<p;++i)
    for (int j=0;j<p;++j) vt[i+p*j]=v[j+p*i];
  // Enumerate packed columns independently of the kernel's offset formula.
  std::vector<int> index(p*p);
  for (int i=0,k=0;i<p;++i)
    for (int j=i;j<p;++j) index[i+p*j]=index[j+p*i]=k++;
  // Independently form B from irregular CSF rows, including empty rows,
  // correction-only elements and partial blocks in both warp directions.
  std::vector<uint64_t> offsets(1,0);
  std::vector<uint32_t> columns;
  Vec coefficients;
  for (int kl=0;kl<p;++kl)
    for (int r=0;r<rows;++r) {
      st[kl+r*p]=s[r+kl*rows];
      for (int j=0;j<(kl+r)%4;++j) {
        columns.push_back(rng()%rows);
        coefficients.push_back(random(rng));
      }
      for (int ij=0;ij<=kl;++ij) {
        double x=0.;
        for (size_t m=offsets.back();m<columns.size();++m)
          x+=coefficients[m]*s[columns[m]+rows*ij];
        if (ij%n==kl/n) x-=s[r+rows*(kl%n+n*(ij/n))];
        b[r+rows*index[ij+p*kl]]=x;
      }
      offsets.push_back(columns.size());
    }
  const bagel::gpu::GramCsf csf{{offsets.data(),columns.data(),coefficients.data(),columns.size()},st.data()};
  for (int c=0;c<n;++c)
    for (int a=0;a<n;++a)
      for (int f=0;f<n;++f)
        for (int e=0;e<n;++e)
          for (int d=0;d<n;++d) {
            const int m=index[d+n*f+p*(e+n*c)], w=d+n*(e+n*(f+n*a));
            for (int r=0;r<rows;++r) {
              z[r+rows*(a+n*c)]+=b[r+rows*m]*v[w];
              if (dual) z[r+rows*(a+n*c+p)]+=b[r+rows*m]*vt[w];
            }
          }
  for (int i=0;i<h;++i)
    for (int j=0;j<width;++j)
      for (int r=0;r<rows;++r) {
        expected[i+h*j]+=b[r+rows*i]*z[r+rows*j];
        if (j<p) third[j+p*i]+=b[r+rows*i]*s[r+rows*j];
      }
  int calls=0;
  auto produce=[&](size_t off,int k) {
    ++calls;
    for (int t=0;t<h;++t) std::copy_n(b.data()+off+t*rows,k,slab.data()+t*k);
    return slab.data();
  };
  auto run=[&](size_t budget){
    return bagel::gpu::nevpt2_gram(n,rows,tile,s.data(),v.data(),dual ? vt.data() : nullptr,
                                  produce,budget,gram3.data(),gram.data());
  };
  const size_t bytes=run(0);
  std::cout << "n=" << n << " rows=" << rows << " tile=" << tile << " bytes=" << bytes;
  check("third",third,gram3);
  check("fourth",expected,gram);
  std::cout << std::endl;
  // A smaller cap first shrinks the slab. The transpose still needs p
  // columns of B even with a single streamed row.
  const size_t fixed=sizeof(double)*(h*(p+width)+p*width);
  const size_t row=sizeof(double)*(h+p+width+n*p);
  const size_t minimum=fixed+row+sizeof(double)*(p-1)*h;
  if (bytes>minimum) {
    const size_t used=run(bytes-1);
    if (used>=bytes || used<minimum) throw std::runtime_error("incorrect shrunken Gram slab");
    check("third",third,gram3);
    check("fourth",expected,gram);
    std::cout << std::endl;
  }
  bool refused=false;
  try { run(minimum-1); } catch (const std::runtime_error&) { refused=true; }
  if (!refused) throw std::runtime_error("memory cap not enforced");
  if (n>=3) {
    const size_t sparse=sizeof(uint64_t)*offsets.size()+sizeof(double)*st.size()+
                        (sizeof(uint32_t)+sizeof(double))*columns.size();
    for (bool resident:{false,true}) {
      calls=0;
      bagel::gpu::GramStats stats{};
      const size_t limit=fixed+(resident ? sparse+row*(p+3) : row*p);
      const size_t used=bagel::gpu::nevpt2_gram(n,rows,p,s.data(),v.data(),dual ? vt.data() : nullptr,
                                                 produce,limit,gram3.data(),gram.data(),&csf,&stats);
      const size_t upload=sizeof(double)*p*width+(resident ? sparse : sizeof(double)*rows*(h+p));
      if (used>limit || stats.device_csf!=resident || (calls==0)!=resident ||
          stats.h2d!=upload || stats.d2h!=sizeof(double)*h*(p+width) || stats.tile>=size_t(rows))
        throw std::runtime_error("incorrect CSF dispatch or traffic");
      std::cout << "csf=" << resident << " rows=" << rows << " tile=" << stats.tile << " bytes=" << used;
      check("third",third,gram3);
      check("fourth",expected,gram);
      std::cout << std::endl;
    }
  }
  if (n==6) {
    // Force a trial on two full slabs and an uneven tail, then leave no
    // space for the trial and require native DGEMM throughout.
    for (size_t limit:{size_t(0),bytes}) {
      bagel::gpu::GramStats stats{};
      const size_t used=bagel::gpu::nevpt2_gram(n,rows,tile,s.data(),v.data(),vt.data(),produce,
                                                 limit,gram3.data(),gram.data(),nullptr,&stats,2);
      const auto& g=stats.gemm;
      if ((limit && (used>limit || g.ozaki_calls)) || g.ozaki_calls+g.fp64_calls!=size_t((rows+tile-1)/tile))
        throw std::runtime_error("incorrect Gram GEMM dispatch or memory limit");
      std::cout << "ozaki=" << g.ozaki_calls << " native=" << g.fp64_calls
                << " probes=" << g.ozaki_probes << " rejected=" << g.ozaki_rejected;
      check("third",third,gram3);
      check("fourth",expected,gram);
      std::cout << std::endl;
    }
  }
  s[0]=std::numeric_limits<double>::quiet_NaN();
  try { run(0); } catch (const std::runtime_error&) { return; }
  throw std::runtime_error("invalid Gram not rejected");
}
}

int main() {
  test(1,1,1,false);
  test(3,71,16,true);
  test(5,121,64,false);
  test(6,673,320,true);
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the resident A1 panels and check both Schur boundaries independently.
#include <src/smith/caspt2/cuda/residual.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace bagel::gpu;
using Vector = std::vector<double>;
int checked=0, failed=0, fallback=0, rejected=0, no_extension=0;
double max_abs=0., max_relative=0.;

void test(int c, int a, int v, int width, double scale=1.) {
  const a1::Dimensions d{c,a,v,2,3,5,6,7,8,9,-.37,.13,.04};
  const int rank[]={d.rxx,d.rx,d.rh,d.rhh,d.rxh,d.rxxh,d.rxhh};
  const int count[]={d.rxx*v*v,d.rx*v*c*v,d.rh*c*v*c,d.rhh*c*c,d.rxh*c*v,d.rxxh*v,d.rxhh*c};
  const size_t rows=std::accumulate(count,count+7,size_t(0));
  std::mt19937 rng(2004+c);
  std::uniform_real_distribution<double> random(-.15,.15);
  std::deque<Vector> factors;
  size_t elements=0;
  auto make=[&](size_t n) {
    elements+=n;
    auto& x=factors.emplace_back(n);
    for (auto& t:x) t=random(rng);
    return &x;
  };
  auto ec=make(c), ev=make(v);
  for (int i=0;i<c;++i) (*ec)[i]=-1.1+.017*i+.01*(*ec)[i];
  for (int i=0;i<v;++i) (*ev)[i]= .30+.011*i+.01*(*ev)[i];
  a1::Host host{
    ec,ev,make(c*a),make(c*v),make(a*v),make(c*d.rx),make(v*d.rh),make(d.rxh),
    make(a*d.rx*d.rxx),make(a*d.rx*d.rxx),make(a*d.rh*d.rhh),make(a*d.rh*d.rhh),
    make(2*a*d.rx*d.rxh),make(2*a*d.rh*d.rxh),
    make(a*a*d.rxx),make(a*a*d.rhh),make(2*a*a*d.rxh),make(a*a*a*d.rxxh),make(a*a*a*d.rxhh),
    make(a*d.rxxh),make(d.rx*d.rxxh),make(a*d.rxhh),make(d.rh*d.rxhh),{}};
  for (int s=0;s<7;++s) host.phi[s]=make(rank[s]);
  Vector grad(rows);
  for (auto& t:grad) t=random(rng);

  // Lay out unequal RMA tiles in a different order from the global (i,a,j,b).
  const int cv=c*v;
  std::vector<a1::AibjTile> tiles;
  std::vector<int> physical(cv*cv);
  auto pos=[&](int i,int a,int j,int b) { return i+c*a+cv*(j+c*b); };
  int cursor=0;
  for (int i0=0;i0<c;i0+=5)
    for (int a0=0;a0<v;a0+=13)
      for (int j0=0;j0<c;j0+=5)
        for (int b0=0;b0<v;b0+=13) {
          const int ni=std::min(5,c-i0), na=std::min(13,v-a0);
          const int nj=std::min(5,c-j0), nb=std::min(13,v-b0);
          tiles.push_back({cursor,pos(i0,a0,j0,b0),ni,na,nj,nb});
          for (int b=b0;b<b0+nb;++b)
            for (int j=j0;j<j0+nj;++j)
              for (int a=a0;a<a0+na;++a)
                for (int i=i0;i<i0+ni;++i)
                  physical[pos(i,a,j,b)]=cursor++;
        }
  Vector source(cv*cv), amplitude(rows);
  for (auto& t:source) t=random(rng);
  for (auto& t:amplitude) t=random(rng);
  Caspt2Space space(rows,3,0);
  const size_t fixed=space.bytes()+sizeof(double)*(elements+3*rows);
  auto run=[&](int panel) {
    // Two reciprocal panels for the tiled pass. Both paths leave enough
    // room for the pair and triple contractions in all cases below.
    const size_t edge=c*panel;
    const size_t limit=fixed+sizeof(double)*(2*c*v+(panel==v ? 1 : 2)*edge*edge);
    a1::Residual op(d,host,rows,limit,space,false);
    if (op.panel_width()!=panel || op.bytes()+space.bytes()>limit)
      throw std::runtime_error("unexpected panel width or allocation");
    if (panel==v) {
      if (op.prepare_schur(tiles,source.data()) || op.bytes()+space.bytes()>limit)
        throw std::logic_error("accepted Schur extension without extra budget");
      ++no_extension;
    }
    Vector sigma(rows,std::numeric_limits<double>::quiet_NaN());
    space.append(0,rows,sigma.data(),sigma.data());
    const double norm=op.start(grad.data(),0.);
    if (!(norm>0.) || !std::isfinite(norm)) throw std::runtime_error("invalid initial norm");
    if (panel!=v) op.begin_iterations(14);
    op.apply(1./norm);
    const auto stats=op.product_stats();
    if (stats.ozaki_calls || stats.fp64_calls!=(panel==v ? 0u : 4u) || op.bytes()+space.bytes()>limit)
      throw std::runtime_error("unexpected triple product selection or allocation");
    op.read_incoming(nullptr,sigma.data());
    return sigma;
  };
  const auto full=run(v), tiled=run(width);
  auto compare=[&](const char* name, const Vector& ref, const Vector& got, int s=-1) {
    const size_t first=s<0 ? 0 : std::accumulate(count,count+s,0);
    const size_t end=s<0 ? ref.size() : first+count[s];
    double aa=0.,bb=0.,dd=0.;
    for (size_t i=first;i<end;++i) {
      const double x=ref[i],y=got[i];
      aa+=x*x;
      bb+=y*y;
      dd+=(x-y)*(x-y);
    }
    const double err=std::sqrt(dd), scale=std::sqrt(std::max(aa,bb));
    ++checked;
    if (!std::isfinite(aa+bb+dd) || err>1.e-12*std::max(1.,scale)) {
      ++failed;
      std::cerr << name << " nc=" << c << " nv=" << v << " width=" << width
                << " sector=" << s << " error=" << err << " scale=" << scale << '\n';
    } else if (err>1.e-12*scale) ++fallback;
    max_abs=std::max(max_abs,err);
    if (scale) max_relative=std::max(max_relative,err/scale);
  };
  for (int s=0;s<7;++s) compare("panels",full,tiled,s);
  try {
    a1::Residual no_scratch(d,host,rows,fixed,space,false);
    throw std::logic_error("accepted zero scratch budget");
  } catch (const std::runtime_error& e) {
    if (std::string(e.what())!="budget") throw;
    ++rejected;
  }

  a1::Residual op(d,host,rows,0,space,false);
  const auto saved=source;
  if (!op.prepare_schur(tiles,source.data(),scale)) throw std::runtime_error("Schur extension rejected");
  const double norm=op.start(grad.data(),0.);
  if (!(norm>0.) || !std::isfinite(norm)) throw std::runtime_error("invalid Schur norm");
  Vector rhs(rows), recovered(cv*cv), sigma(rows);
  op.read_gradient(rhs.data());
  space.append(0,rows,amplitude.data(),full.data());
  op.finish(recovered.data());
  if (source!=saved) throw std::runtime_error("modified shared external source");
  space.read(0,rows,nullptr,sigma.data(),nullptr);

  // Scalar reference. Accumulate the inverse metric into both mixed
  // permutations immediately, independently of the GEMMs and GPU exchange.
  int off[8]={};
  std::partial_sum(count,count+7,off+1);
  auto arbi=[&](int r,int a,int j,int b) { return off[1]+r+d.rx*(a+v*(j+c*b)); };
  auto airj=[&](int r,int i,int a,int j) { return off[2]+r+d.rh*(i+c*(a+v*j)); };
  auto airs=[&](int r,int i,int a) { return off[4]+r+d.rxh*(i+c*a); };
  auto dx=[&](int s,int r,int k,double e) { return (e-d.e0+(*host.phi[s])[r])*amplitude[k]; };
  auto forward=[&](int i,int a,int j,int b) {
    const double gap=(*ev)[a]-(*ec)[j];
    double u=0.;
    for (int r=0;r<d.rx;++r)
      u-=(*host.M_cx_arbi)[i+c*r]*dx(1,r,arbi(r,a,j,b),gap+(*ev)[b]);
    for (int r=0;r<d.rh;++r)
      u+=(*host.M_xa_airj)[b+v*r]*dx(2,r,airj(r,i,a,j),gap-(*ec)[i]);
    for (int r=0;r<d.rxh;++r)
      u+=(*host.F_ca)[i+c*a]*(*host.v_airs_aibj)[r]*dx(4,r,airs(r,j,b),(*ev)[b]-(*ec)[j]);
    return u;
  };
  Vector expected=grad, bd(cv*cv);
  auto mixed=[&](int k,int swap,double value) {
    expected[k]+=2.*value/3.;
    expected[swap]+=value/3.;
  };
  for (int b=0;b<v;++b)
    for (int j=0;j<c;++j)
      for (int a=0;a<v;++a)
        for (int i=0;i<c;++i) {
          const int k=physical[pos(i,a,j,b)], exchange=physical[pos(i,b,j,a)];
          const double D=(*ev)[a]+(*ev)[b]-(*ec)[i]-(*ec)[j], den=D*(D+d.e0loc)+d.shift2;
          const double h=-D*scale*(4.*source[k]-2.*source[exchange])/den;
          for (int r=0;r<d.rx;++r)
            mixed(arbi(r,a,j,b),arbi(r,b,j,a),-h*(*host.M_cx_arbi)[i+c*r]);
          for (int r=0;r<d.rh;++r)
            mixed(airj(r,i,a,j),airj(r,j,a,i),h*(*host.M_xa_airj)[b+v*r]);
          for (int r=0;r<d.rxh;++r)
            expected[airs(r,i,a)]+=h*(*host.F_ca)[j+c*b]*(*host.v_airs_aibj)[r];
          bd[k]=-(scale*source[k]+.25*(forward(i,a,j,b)+forward(j,b,i,a)))/den;
        }
  for (int s=0;s<7;++s) compare("rhs",expected,rhs,s);
  compare("aibj",bd,recovered);
  for (size_t k=0;k<rows;++k) expected[k]+=full[k];
  compare("sigma",expected,sigma);
}
} // namespace

int main() {
  test(7,3,43,22);
  test(11,4,53,18);
  test(17,4,67,17);
  test(29,4,43,7); // one virtual orbital in the last panel
  test(7,3,43,22,-.037);
  test(11,4,53,18,0.);
  std::cout << "checked=" << checked << " failed=" << failed << " abs_fallback=" << fallback
            << " max_abs=" << max_abs << " max_relative=" << max_relative
            << " budget_rejected=" << rejected << " extension_rejected=" << no_extension << std::endl;
  return failed!=0;
}

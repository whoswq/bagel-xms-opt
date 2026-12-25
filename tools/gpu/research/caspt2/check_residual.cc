// SPDX-License-Identifier: GPL-3.0-or-later
// Compare the resident A1 panels and check both Schur boundaries independently.
#include <src/smith/caspt2/cuda/residual.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/util/cuda/device_rates.h>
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

void test_lambda_source() {
  // Each input tile stores an external index first, whereas the output
  // splits the leading active rows. Both lists run in reverse RMA order.
  a1::SourcePlan plan;
  std::array<Vector,7> matrix;
  std::mt19937 rng(917);
  std::uniform_real_distribution<double> random(-.4,.4);
  const int rows[]={9,3,3,9,18,27,27}, x[]={7,7,5,5,5,7,5}, y[]={7,5,7,5,7,1,1};
  Vector raw,ref;
  for (int s=0;s<7;++s) {
    const bool mixed=(s==1 || s==2);
    const int m=rows[s], u=x[s], v=y[s], w=mixed ? u : 1, n=u*v*w;
    auto& mat=matrix[s];
    mat.resize(m*m);
    for (double& a:mat) a=random(rng);
    plan.sectors[s]={m,n,u,v,mat.data()};
    const int base=int(raw.size());
    for (int z=w-1;z>=0;--z) {
      plan.input.push_back({int(raw.size()),base+m*u*v*z,{u,v,m,1},{m,m*u,1,0}});
      for (int j=0;j<m*u*v;++j) raw.push_back(random(rng));
    }
    auto value=[&](int j,int a,int b,int z) {
      return raw[base+a+u*(b+v*(j+m*(w-1-z)))];
    };
    for (int end=m;end;) {
      const int first=std::max(0,end-4);
      plan.output.push_back({int(ref.size()),base+first,{end-first,u,v,w},{1,m,m*u,m*u*v}});
      for (int z=0;z<w;++z)
        for (int b=0;b<v;++b)
          for (int a=0;a<u;++a)
            for (int i=first;i<end;++i) {
              double sum=0.;
              for (int j=0;j<m;++j) {
                const double t=value(j,a,b,z);
                sum+=mat[i+m*j]*(mixed ? (2.*t+value(j,z,b,a))/3. : t);
              }
              ref.push_back((s==0 || s==3) ? sum*std::sqrt(.5) : sum);
            }
      end=first;
    }
  }
  a1::LambdaSource result(plan,raw.data(),raw.size(),0);
  Vector got(ref.size());
  for (size_t i=0;i<got.size();i+=73)
    result.read(i,std::min<size_t>(73,got.size()-i),got.data()+i);
  for (size_t i=0;i<ref.size();++i)
    if (!(std::abs(got[i]-ref[i])<=1.e-12*std::max(1.,std::abs(ref[i]))))
      throw std::runtime_error("lambda source mismatch");
  auto reject=[&](size_t limit,const char* reason) {
    try {
      a1::LambdaSource bad(plan,raw.data(),raw.size(),limit);
      throw std::logic_error("accepted invalid lambda source");
    } catch (const std::runtime_error& e) {
      if (std::string(e.what())!=reason) throw;
    }
  };
  reject(result.bytes()-1,"budget");
  plan.input.front().base=int(raw.size());
  reject(0,"lambda_layout");
  plan.input.front().base=0;
  raw[0]=std::numeric_limits<double>::quiet_NaN();
  reject(0,"nonfinite");
  std::cout << "lambda source checked: seven sectors, split rows, budget, bounds, nonfinite\n";
}

enum class SchurCase { ordinary, joint, fallback };

// No correlated closed orbital. Use independent ranks and nonsymmetric
// factors to catch both virtual and active pair permutations in the adjoint.
void test_two_sectors(int a,int v,int s,int t) {
  const a1::Dimensions d{0,a,v,0,0,s,0,0,t,0,-.4,0.,.04};
  const int aa=a*a, split=s*v*v, rows=split+t*v;
  std::mt19937 rng(1813+v);
  std::uniform_real_distribution<double> random(-.15,.15);
  auto make=[&](int n) {
    Vector x(n);
    for (double& z:x) z=random(rng);
    return x;
  };
  const auto e=make(v),f=make(a*v),y=make(aa*s),z=make(aa*a*t);
  const auto p=make(s),q=make(t),rhs=make(rows);
  a1::Host host{};
  host.eig_v=&e;
  host.F_xa=&f;
  host.Y_xx=&y;
  host.Z_xxh=&z;
  host.phi[0]=&p;
  host.phi[5]=&q;
  Caspt2Space space(rows,3,0);
  a1::Residual op(d,host,rows,0,space,false);
  if (op.panel_width() || op.flat_exchange() || op.joint_forward())
    throw std::runtime_error("unexpected closed-sector plan");
  try {
    a1::Residual small(d,host,rows,op.bytes()+space.bytes()-1,space,false);
    throw std::logic_error("two-sector budget overflow");
  } catch (const std::runtime_error& ex) {
    if (std::string(ex.what())!="budget") throw;
    ++rejected;
  }
  const double norm=op.start(rhs.data(),0.);
  if (!(norm>0.) || !std::isfinite(norm)) throw std::runtime_error("invalid initial norm");
  op.begin_iterations(14);
  op.apply(1./norm);
  Vector x(rows),sigma(rows),dx(rows),ref(rows);
  op.read_incoming(x.data(),sigma.data());
  for (int i=0;i<rows;++i) {
    const double den=i<split ? e[i/s/v]+e[i/s%v]-d.e0+p[i%s] :
                               e[(i-split)/t]-d.e0+q[(i-split)%t];
    const double diag=den*den+d.shift2;
    if (!(std::abs(x[i]+rhs[i]/diag/norm)<1.e-12)) throw std::runtime_error("initial vector");
    dx[i]=den*x[i];
    ref[i]=diag*x[i];
  }
  for (int b=0;b<v;++b)
    for (int l=0;l<v;++l)
      for (int u=0;u<s;++u)
        for (int w=0;w<t;++w) {
          const int bl=u+s*(b+v*l), lb=u+s*(l+v*b), tr=split+w+t*b;
          for (int k=0;k<a;++k)
            for (int j=0;j<a;++j)
              for (int i=0;i<a;++i) {
                const double h=std::sqrt(.5)*z[w+t*(i+a*(j+a*k))]*f[k+a*l];
                const double direct=h*y[u+s*(i+a*j)], exchange=h*y[u+s*(j+a*i)];
                ref[tr]+=2.*direct*dx[bl];
                ref[bl]+=direct*dx[tr];
                ref[lb]+=exchange*dx[tr];
              }
        }
  op.apply(1./norm);
  Vector again(rows);
  op.read_incoming(nullptr,again.data());
  for (int i=0;i<rows;++i)
    if (!(std::abs(sigma[i]-ref[i])<1.e-12) || again[i]!=sigma[i])
      throw std::runtime_error("two-sector residual mismatch");
  ++checked;
  std::cout << "ARBS/ARST rows=" << rows << " checked against scalar action\n";
}

void test(int c, int a, int v, int width, double scale=1., int rx=2, int rh=3,
          SchurCase route=SchurCase::ordinary) {
  const a1::Dimensions d{c,a,v,rx,rh,5,6,7,8,9,-.37,.13,.04};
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
  // Reverse the first outer-axis blocks and discard an interior row.
  // The compact vector skips this row on upload. On download even the
  // discarded entries must be overwritten, including the short final tile.
  if (rx==2 && c==7 && scale==1.) {
    a1::Residual op(d,host,rows,0,space,false);
    a1::Layout layout;
    std::array<Vector,7> windows;
    std::array<const double*,7> inputs;
    std::array<std::vector<int>,7> ref;
    int offset=0;
    const int outer[]={v,v,c,c,c,v,c}, middle[]={v,c,v,c,v,1,1};
    for (int s=0;s<7;++s) {
      const int r=rank[s], x=outer[s], y=middle[s], z=count[s]/(r*x*y);
      auto& p=layout[s];
      for (int end=x;end>0;) {
        const int n=std::min(6,end);
        end-=n;
        const int base=offset+r*end, pos=int(ref[s].size());
        p.tiles.push_back({pos,base,r+1,1,n,y,z});
        p.tiles.push_back({pos+1,-1,r+1,1,n,y,z});
        p.tiles.push_back({pos+2,base+1,r+1,r-1,n,y,z});
        for (int k=0;k<z;++k)
          for (int j=0;j<y;++j)
            for (int i=end;i<end+n;++i) {
              const int first=offset+r*(i+x*(j+y*k));
              ref[s].push_back(first);
              ref[s].push_back(-1);
              for (int t=1;t<r;++t) ref[s].push_back(first+t);
            }
      }
      offset+=count[s];
      p.words=ref[s].size();
      for (int k : ref[s]) windows[s].push_back(k<0 ? 17. : grad[k]);
      inputs[s]=windows[s].data();
    }
    auto invalid=layout;
    invalid[0].tiles.front().compact=count[0];
    try {
      op.start_tiled(invalid,inputs,0.);
      throw std::logic_error("accepted out-of-sector RMA tile");
    } catch (const std::runtime_error& e) {
      if (std::string(e.what())!="resident_layout") throw;
    }
    op.start_tiled(layout,inputs,0.);
    Vector packed(rows);
    op.read_gradient(packed.data());
    if (packed!=grad) throw std::runtime_error("RMA upload mismatch");
    space.append(0,rows,amplitude.data(),grad.data());
    for (int s=0;s<7;++s) {
      for (bool image : {false,true}) {
        Vector out(layout[s].words,std::numeric_limits<double>::quiet_NaN());
        op.read_tiled(s,layout[s],out.data(),image);
        for (size_t i=0;i<out.size();++i) {
          const int k=ref[s][i];
          if (out[i]!=(k<0 ? 0. : image ? grad[k] : amplitude[k]))
            throw std::runtime_error("RMA download mismatch");
        }
      }
    }
    std::cout << "RMA layout checked: seven sectors, both directions\n";
  }
  auto run=[&](int panel, bool expect_flat=false, bool expect_joint=false) {
    // Two reciprocal panels for the tiled pass. Both paths leave enough
    // room for the pair and triple contractions in all cases below.
    const size_t edge=c*panel;
    const size_t limit=fixed+sizeof(double)*(2*c*v+(panel==v ? 1 : 2)*edge*edge);
    a1::Residual op(d,host,rows,limit,space,false);
    if (op.flat_exchange()!=expect_flat) throw std::runtime_error("unexpected AIRS exchange layout");
    if (op.joint_forward()!=expect_joint) throw std::runtime_error("unexpected Schur product selection");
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
    if ((c==7 && scale==1.) || expect_joint) {
      // Leave the previous action in the accumulator. Every first panel,
      // including a reciprocal AIRJ panel, must overwrite its own slice.
      Vector again(rows);
      op.apply(1./norm);
      op.read_incoming(nullptr,again.data());
      if (sigma!=again) throw std::runtime_error("stale Schur action");
    }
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
  if (rx==10) {
    // Use synthetic device rates for deterministic policy coverage. The
    // tiled workspace holds the old panels, but not the flat exchange.
    const int device=Caspt2Device::current();
    const DeviceRates saved=device_rates(device), narrow{80,800.,400.,0.,1.};
    device_rates(device,&narrow);
    const auto flat=run(v,true,true), limited=run(width,false,true);
    const DeviceRates fast{80,800.,8000.,0.,1.};
    device_rates(device,&fast);
    const auto unflattened=run(v);
    device_rates(device,&saved);
    for (int s=0;s<7;++s) {
      compare("flat",full,flat,s);
      compare("limited",tiled,limited,s);
      compare("fast",full,unflattened,s);
    }
  }
  // A zero launch estimate disables the separate AIRS flattening rule.
  // Thus the only change from full/tiled is the Schur implementation.
  const int device=Caspt2Device::current();
  const DeviceRates previous=device_rates(device), rates{80,800.,1200.,0.,0.};
  const bool use_joint=route==SchurCase::joint;
  if (route!=SchurCase::ordinary) {
    device_rates(device,&rates);
    const auto joint=run(v,false,use_joint), tail=run(width,false,use_joint);
    device_rates(device,&previous);
    for (int s=0;s<7;++s) {
      compare("joint",full,joint,s);
      compare("joint_tail",tiled,tail,s);
    }
    if (!use_joint) return;
  }
  try {
    a1::Residual no_scratch(d,host,rows,fixed,space,false);
    throw std::logic_error("accepted zero scratch budget");
  } catch (const std::runtime_error& e) {
    if (std::string(e.what())!="budget") throw;
    ++rejected;
  }

  // Exercise the fused projections in the independent scalar RHS and
  // full recovery checks too, including the scaled external source.
  if (use_joint) device_rates(device,&rates);
  a1::Residual op(d,host,rows,0,space,false);
  if (use_joint) device_rates(device,&previous);
  if (op.joint_forward()!=use_joint) throw std::logic_error("Schur boundary route");
  const auto saved=source;
  if (!op.prepare_schur(tiles,source.data(),scale)) throw std::runtime_error("Schur extension rejected");
  const double norm=op.start(grad.data(),0.);
  if (!(norm>0.) || !std::isfinite(norm)) throw std::runtime_error("invalid Schur norm");
  Vector rhs(rows), recovered(cv*cv), sigma(rows), image(rows);
  op.read_gradient(rhs.data());
  op.apply(1./norm);
  op.read_incoming(nullptr,image.data());
  space.append(0,rows,amplitude.data(),full.data());
  op.finish(recovered.data());
  if (source!=saved) throw std::runtime_error("modified shared external source");
  space.read(0,rows,nullptr,sigma.data(),nullptr);

  if (c==7 || c==11) {
    // Fit only the iterative panels and metadata. Fill a second pair
    // between the two boundaries so recovery must reload the source.
    for (int panel : {v,width}) {
      const size_t edge=c*panel;
      Caspt2Space scratch(rows,8,0);
      const size_t limit=fixed-space.bytes()+scratch.bytes()+sizeof(double)*
          (2*cv+(panel==v ? 1 : 2)*edge*edge+1)+tiles.size()*sizeof(a1::AibjTile);
      a1::Residual trial(d,host,rows,limit,scratch,false);
      if (trial.panel_width()!=panel || trial.prepare_schur(tiles,source.data(),scale) ||
          !trial.borrow_schur(tiles,source.data(),scale) || trial.bytes()+scratch.bytes()>limit)
        throw std::logic_error("unexpected Schur scratch selection");
      const bool summary=trial.prepare_summary();
      if (summary!=(scale==1.)) throw std::logic_error("unexpected lambda summary selection");
      if (!(trial.start(grad.data(),0.)>0.)) throw std::runtime_error("invalid borrowed Schur norm");
      Vector temp(rows), result(cv*cv);
      trial.read_gradient(temp.data());
      compare("borrow_rhs",rhs,temp);
      trial.apply(1./norm);
      trial.read_incoming(nullptr,temp.data());
      compare("borrow_apply",image,temp);
      scratch.append(0,rows,amplitude.data(),full.data());
      scratch.project(1);
      if (scratch.boundary_workspace(1)) throw std::logic_error("borrowed a live basis");
      scratch.append(0,rows,full.data(),amplitude.data());
      scratch.project(2);
      trial.finish(result.data());
      compare("borrow_aibj",recovered,result);
      if (summary) {
        const auto& values=trial.summary();
        Vector ref(8);
        int first=0;
        for (int s=0;s<7;++s) {
          const int r=rank[s], outer=s==1 ? v : c, middle=s==1 ? c : v;
          for (int k=0;k<count[s];++k) {
            const int p=k/r, idx=first+k;
            const double e[]={(*ev)[p/v%v]+(*ev)[p%v],(*ev)[p/(v*c)%v]-(*ec)[p/v%c]+(*ev)[p%v],
                -(*ec)[p/(c*v)%c]+(*ev)[p/c%v]-(*ec)[p%c],-(*ec)[p/c%c]-(*ec)[p%c],
                (*ev)[p/c%v]-(*ec)[p%c],(*ev)[p%v],-(*ec)[p%c]};
            double x=amplitude[idx];
            if (s==1 || s==2) {
              const int l=p%outer, m=p/outer%middle, n=p/(middle*outer);
              x=2.*x-amplitude[first+k%r+r*(n+outer*(m+middle*l))];
            }
            ref[s]+=x*(e[s]-d.e0+(*host.phi[s])[k%r])*(grad[idx]+sigma[idx]);
          }
          first+=count[s];
        }
        for (int b=0;b<v;++b)
          for (int j=0;j<c;++j)
            for (int a=0;a<v;++a)
              for (int i=0;i<c;++i) {
                const int k=physical[pos(i,a,j,b)], l=physical[pos(i,b,j,a)];
                const double den=(*ev)[b]-(*ec)[j]+(*ev)[a]-(*ec)[i];
                ref[7]+=(8.*recovered[k]-4.*recovered[l])*den*source[k];
              }
        for (int s=0;s<8;++s)
          compare("lambda_summary",Vector{ref[s]},Vector{values[s]});
      }
      if (c==7) {
        // Independent scalar back transformation, including non-square
        // retained metrics. Transpose the two external pairs on output.
        a1::SourcePlan plan;
        a1::Residual::RetainedY factors;
        Vector ref;
        const int sizes[]={a*a,a,a,a*a,2*a*a,a*a*a,a*a*a};
        int offset=0;
        for (int s=0;s<7;++s) {
          const int r=rank[s], m=sizes[s], cols=count[s]/r, start=int(ref.size());
          const auto& y=*(factors[s]=make(m*r));
          plan.sectors[s]={m,cols,1,1,nullptr};
          plan.input.push_back({start,start,{cols,m,1,1},{m,1,0,0}});
          for (int j=0;j<m;++j)
            for (int k=0;k<cols;++k) {
              const double e[]={(*ev)[k/v%v]-d.e0+(*ev)[k%v],
                (*ev)[k/(v*c)%v]-d.e0-(*ec)[k/v%c]+(*ev)[k%v],
                -(*ec)[k/(c*v)%c]-d.e0+(*ev)[k/c%v]-(*ec)[k%c],
                -(*ec)[k/c%c]-d.e0-(*ec)[k%c],(*ev)[k/c%v]-d.e0-(*ec)[k%c],
                (*ev)[k%v]-d.e0,-(*ec)[k%c]-d.e0};
              double sum=0.;
              for (int i=0;i<r;++i)
                sum+=y[i+r*j]*(amplitude[offset+i+r*k]*(e[s]+(*host.phi[s])[i]));
              ref.push_back((s==0 || s==3) ? std::sqrt(.5)*sum : sum);
            }
          offset+=count[s];
        }
        const int start=int(ref.size());
        plan.input.push_back({start,start,{cv,cv,1,1},{cv,1,0,0}});
        for (int ij=0;ij<cv;++ij)
          for (int kl=0;kl<cv;++kl) {
            const double den=(*ev)[kl/c]-(*ec)[kl%c]+(*ev)[ij/c]-(*ec)[ij%c];
            ref.push_back(den*recovered[physical[ij+cv*kl]]);
          }
        Vector got(ref.size());
        if (!trial.can_expand() || trial.redundant(plan,factors,got.data(),got.size()-1) ||
            !trial.redundant(plan,factors,got.data(),got.size()) || trial.can_expand())
          throw std::logic_error("unexpected final expansion eligibility");
        compare("lambda_final",ref,got);
        scratch.read(0,rows,temp.data(),nullptr,nullptr);
        compare("lambda_solution",amplitude,temp);
      }
      scratch.read(0,rows,nullptr,temp.data(),nullptr);
      compare("borrow_sigma",sigma,temp);
      if (source!=saved) throw std::runtime_error("modified borrowed source");
    }
    Caspt2Space short_basis(rows,2,0);
    a1::Residual short_trial(d,host,rows,0,short_basis,false);
    if (short_trial.borrow_schur(tiles,source.data(),scale))
      throw std::logic_error("exceeded Schur scratch capacity");
  }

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
  test_lambda_source();
  test_two_sectors(3,17,5,11);
  test_two_sectors(4,23,1,1);
  test(7,3,43,22);
  test(11,4,53,18);
  test(17,4,67,17);
  test(29,4,43,7); // one virtual orbital in the last panel
  test(7,3,43,22,-.037);
  test(11,4,53,18,0.);
  test(23,10,69,35,1.,10);
  test(37,4,39,20,1.,2,3,SchurCase::joint);
  // 16+16+15 combines the tiled projection and the cuBLAS short tail
  // in a single AIRJ accumulation. Both retained ranks may be one.
  test(16,3,47,16,-.031,1,1,SchurCase::joint);
  test(33,12,53,27,1.,9,12,SchurCase::joint);
  test(64,16,32,16,1.,16,16,SchurCase::joint);
  test(15,4,32,16,1.,2,3,SchurCase::fallback);
  test(17,4,31,16,1.,2,3,SchurCase::fallback);
  test(65,4,32,16,1.,2,3,SchurCase::fallback);
  test(64,17,38,19,1.,17,2,SchurCase::fallback);
  test(64,17,38,19,1.,2,17,SchurCase::fallback);
  std::cout << "checked=" << checked << " failed=" << failed << " abs_fallback=" << fallback
            << " max_abs=" << max_abs << " max_relative=" << max_relative
            << " budget_rejected=" << rejected << " extension_rejected=" << no_extension << std::endl;
  return failed!=0;
}

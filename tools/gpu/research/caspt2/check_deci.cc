// SPDX-License-Identifier: GPL-3.0-or-later
// Check fused V2 packing and narrow products against independent host
// expressions. Unequal extents exercise swaps, split K and a tail.
#include <src/smith/caspt2/cuda/deci.h>
#include <src/smith/caspt2/cuda/deci_graph.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace bagel::gpu::deci;

namespace {
Pack panel(Batch& batch,int rows,int cols,int start,bool weighted) {
  Tile tile{};
  tile.size=rows*cols;
  tile.extent[0]=rows;
  tile.extent[1]=cols;
  tile.extent[2]=tile.extent[3]=1;
  tile.stride[0]=1;
  tile.stride[1]=rows;
  auto& a=tile.src[0];
  a.start=start;
  a.weight=1.;
  a.stride[0]=1;
  a.stride[1]=rows;
  if (weighted) {
    auto& b=tile.src[1];
    b.start=start;
    b.weight=-.5;
    b.stride[0]=cols;
    b.stride[1]=1;
    a.eig[1]=.5;
    b.eig[0]=1.;
  }
  batch.tiles.push_back(tile);
  return {int(batch.tiles.size()-1),1,tile.size,weighted ? 2 : 1,weighted};
}

void check(int m,int n,int k,double mix,bool dot=false) {
  const int size=std::max(m,n)*k;
  std::vector<double> t(size),l(size),eig(std::max(m,k));
  for (int i=0;i<size;++i) {
    t[i]=std::sin(.133*i)/32.;
    l[i]=std::cos(1.25*i)/16.;
  }
  for (size_t i=0;i<eig.size();++i) eig[i]=std::sin(.17*i);
  Batch batch;
  batch.inputs={{t.data(),t.size()},{l.data(),l.size()}};
  batch.input_words=t.size()+l.size();
  batch.products.push_back({m,n,k,0,panel(batch,m,k,0,true),panel(batch,n,k,size,false)});
  if (dot) batch.products[0].a.terms=1;
  batch.result.resize(m*n);
  bool refused=false;
  try { batch.run(eig,1,mix); }
  catch (const std::runtime_error&) { refused=true; }
  if (!refused) throw std::runtime_error("ignored workspace cap");
  batch.run(eig,0,mix);
  double error=0.;
  for (int j=0;j<n;++j) for (int i=0;i<m;++i) {
    long double expected=0.;
    for (int p=0;p<k;++p) {
      const double a=(1.+.5*eig[p])*t[i+m*p]+(dot ? 0. : (-.5+eig[i])*t[p+k*i]);
      const double b=l[j+n*p]+mix*t[j+n*p];
      expected+=a*b;
    }
    error=std::max(error,std::abs(batch.result[i+m*j]-double(expected)));
  }
  std::cout << "deci m=" << m << " n=" << n << " k=" << k << " max_abs=" << error << '\n';
  if (!(error<=1.e-12)) throw std::runtime_error("deci mismatch");
  const auto reference=batch.result;
  // A non-tile-aligned budget forces a private mapped slice. Compare the
  // complete result and verify that the caller's input arrays stay intact.
  const size_t spill=std::max<size_t>(1,t.size()/3);
  const size_t cap=batch.peak-spill*sizeof(double);
  const auto t0=t,l0=l;
  batch.run(eig,cap,mix);
  if (batch.peak>cap || batch.upload_words+spill!=batch.input_words || t!=t0 || l!=l0)
    throw std::runtime_error("deci host mapping budget or alias");
  for (size_t i=0;i<reference.size();++i)
    if (!(std::abs(reference[i]-batch.result[i])<=1.e-12)) throw std::runtime_error("deci host mapping");
  batch.products[0].alpha=2.;
  auto next=batch.products[0];
  next.alpha=-3.;
  next.accumulate=1;
  batch.products.push_back(next);
  batch.run(eig,0,mix);
  for (size_t i=0;i<reference.size();++i)
    if (!(std::abs(reference[i]+batch.result[i])<=1.e-12)) throw std::runtime_error("deci accumulation");
}

void permutation() {
  std::vector<double> a(30),b(20);
  for (int i=0;i<30;++i) a[i]=i-10;
  for (int j=0;j<20;++j) b[j]=j+2;
  Batch batch;
  batch.inputs={{a.data(),30},{b.data(),20}};
  batch.input_words=50;
  batch.result.resize(24);
  auto left=panel(batch,6,5,0,false);
  auto& tile=batch.tiles[left.start];
  tile.src[1]=tile.src[2]=tile.src[0];
  tile.src[1].weight=-2.;
  tile.src[2].weight=3.;
  left.terms=3;
  Product p{6,4,5,0,left,panel(batch,4,5,30,false),0,0,-1,0,-1.,{3,0,2,1},{2,3,2,2}};
  batch.products.push_back(p);
  p.alpha=3.;
  p.accumulate=1;
  batch.products.push_back(p);
  std::vector<size_t> calls;
  batch.context=&calls;
  batch.epilogue=[](void* ctx,void* stream,double* data,double* scratch,double* out,size_t index) {
    if (!stream || !out || scratch!=data+50) throw std::runtime_error("deci callback arguments");
    static_cast<std::vector<size_t>*>(ctx)->push_back(index);
  };
  batch.run({},0);
  if (calls!=std::vector<size_t>{size_t(-1),0,1}) throw std::runtime_error("deci callback order");
  for (int w=0;w<2;++w) for (int z=0;z<2;++z)
    for (int y=0;y<3;++y) for (int x=0;x<2;++x) {
      double expect=0.;
      for (int k=0;k<5;++k) expect+=4.*a[y+3*w+6*k]*b[z+2*x+4*k];
      if (batch.result[x+2*y+6*z+12*w]!=expect) throw std::runtime_error("deci permutation");
    }
  batch.products[0].order[1]=1;
  bool refused=false;
  try { batch.run({},0); } catch (const std::runtime_error&) { refused=true; }
  if (!refused) throw std::runtime_error("deci invalid axis permutation");
  std::cout << "deci permutation/three-term/callback passed\n";
}

void traces() {
  // Unequal extents, a final partial warp, an exchanged right operand,
  // two independent destinations and both weighted and unweighted terms.
  const int m=113,k=167,size=m*k;
  std::vector<double> a(size),b(size),eig(k);
  for (int i=0;i<size;++i) { a[i]=std::sin(.1*i); b[i]=std::cos(.17*i); }
  for (int i=0;i<k;++i) eig[i]=std::cos(.13*i);
  for (int n : {2,4,6}) {
    Batch batch;
    batch.inputs={{a.data(),a.size()},{b.data(),b.size()}};
    batch.input_words=2*size;
    batch.result.resize(4);
    Graph graph{};
    graph.offsets[5]=4;
    TraceGroup group{0,n,{0,0,1,0,-1,-1}};
    for (int i=0;i<n;++i) {
      const auto left=panel(batch,m,k,0,false),right=panel(batch,m,k,size,false);
      auto& term=batch.tiles[left.start].src[0];
      if (group.axis[i]>=0) {
        term.weight=0.;
        term.eig[group.axis[i]]=1.;
      }
      if (i%2==0) {
        auto& swapped=batch.tiles[right.start].src[0];
        swapped.stride[0]=k;
        swapped.stride[1]=1;
      }
      batch.products.push_back({1,1,size,i%2,left,right});
      batch.products.back().accumulate=i>=2;
      batch.products.back().alpha=i-2.5;
    }
    // Supply normal panel scratch for the grouped partials.
    batch.products.push_back({1,2,k,2,panel(batch,1,k,0,false),panel(batch,2,k,size,false)});
    graph.bind(batch);
    batch.run(eig,0);
    const auto reference=batch.result;
    graph.traces.push_back(group);
    batch.run(eig,0);
    if (batch.result!=reference) throw std::runtime_error("grouped derivative traces");
    batch.run(eig,batch.peak-32);
    if (batch.result!=reference) throw std::runtime_error("mapped derivative traces");
  }
  std::cout << "deci grouped traces matched individual reductions\n";
}

void shared_product() {
  // Relay one contraction twice. The density is a scaled transpose,
  // the other consumer reads a signed copy after overwriting the source.
  std::vector<double> left={1.,3.,-2.,4.}, right={2.,-1.,3.,5.,6.,-3.};
  Batch b;
  b.inputs={{left.data(),left.size()},{right.data(),right.size()}};
  b.input_words=10;
  b.scratch_words=12;
  b.result.resize(12);
  const auto a=panel(b,2,2,0,false),d=panel(b,3,2,4,false);
  // Select the first two columns of the saved 2x3 intermediate.
  b.products={{2,3,2,-1,a,d,0,0,0},{2,3,2,-1,a,d,0,0,0},
              {2,3,2,6,panel(b,2,2,16,false),d}};
  b.products[1].alpha=2.;
  Graph graph{};
  graph.offsets[5]=12;
  graph.relays.push_back({0,0,0,6,-.5,true,{3,2,1,1},{2,1,6,6}});
  graph.relays.push_back({0,0,6,6,-3.,false});
  graph.bind(b);
  for (int mapped=0;mapped<2;++mapped) {
    b.run({},mapped ? b.peak-sizeof(double) : 0);
    if (graph.relayed!=2) throw std::runtime_error("deci shared consumer count");
    auto element=[&](int i,int j){return left[i]*right[j]+left[i+2]*right[j+3];};
    for (int i=0;i<2;++i) for (int j=0;j<3;++j) {
      const double second=element(i,0)*right[j]+element(i,1)*right[j+3];
      if (b.result[j+3*i]!=-.5*element(i,j) || b.result[6+i+2*j]!=-3.*second)
        throw std::runtime_error("deci shared density or shift");
    }
  }
  std::cout<<"deci shared product and overwrite passed\n";
}

void mapped_graph() {
  const std::vector<double> t={1.,2.,3.},l={4.,5.,6.},f={2.,-1.,3.,2.};
  Batch b;
  b.inputs={{t.data(),3},{l.data(),3},{f.data(),4}};
  b.input_words=10;
  b.scratch_words=1;
  b.result.resize(4);
  b.products.push_back({1,1,3,-1,panel(b,1,3,0,false),panel(b,1,3,3,false),0,0,0});
  Graph graph{};
  graph.active=2;
  graph.fock=6;
  for (int i=2;i<=5;++i) graph.offsets[i]=4;
  graph.projections.push_back({0,450,0}); // Fock times the dot product
  graph.bind(b);
  b.run({},0,.5);
  b.run({},b.peak-2*sizeof(double),.5);
  if (graph.next!=1 || b.upload_words!=8) throw std::runtime_error("deci mapped graph routing");
  for (int i=0;i<4;++i)
    if (b.result[i]!=39.*f[i]) throw std::runtime_error("deci mapped graph result");
  std::cout << "deci mapped graph/mix/Fock passed\n";
}

void chain() {
  // Two different active-axis transforms write the same device slot.
  // Its first consumer and the reversed product can share both operands.
  const std::vector<double> a={1.,-2.,3.,4.,7.,-3.};
  const std::vector<double> b={1.,-2.,1.,0.,1.,2.,3.,0.,2.};
  const std::vector<double> h={2.,-1.,3.,2.};
  Batch batch;
  batch.inputs={{a.data(),6},{b.data(),9},{h.data(),4}};
  batch.input_words=19;
  batch.scratch_words=6;
  batch.result.resize(18);
  const auto left=panel(batch,2,3,0,false),right=panel(batch,3,3,6,false);
  const auto tmp=panel(batch,2,3,19,false);
  batch.products={
    {2,3,3,-1,left,right,2,15,0},
    {2,3,3,0,tmp,right},
    {3,2,3,6,right,panel(batch,2,3,19,false)},
    {2,3,3,-1,left,right,-3,6,0},
    {2,3,3,12,tmp,right}
  };
  const std::vector<double> eig;
  batch.submit(eig,0);
  bool refused=false;
  try { batch.submit(eig,0); } catch (const std::runtime_error&) { refused=true; }
  if (!refused) throw std::runtime_error("deci duplicate submission");
  batch.finish();
  if (batch.reused_words<15) throw std::runtime_error("deci missed reversed reuse");
  const auto result=batch.result;
  batch.run(eig,batch.peak-3*sizeof(double));
  if (batch.result!=result || batch.upload_words!=16) throw std::runtime_error("deci mapped scratch");
  for (int j=0;j<3;++j) for (int i=0;i<2;++i) {
    double u=0.,v=0.;
    for (int k=0;k<3;++k) for (int l=0;l<3;++l) {
      const double w=b[l+3*k]*b[j+3*l];
      for (int r=0;r<2;++r) u+=h[i+2*r]*a[r+2*k]*w;
      for (int r=0;r<3;++r) v+=b[k+3*r]*a[i+2*r]*w;
    }
    if (batch.result[i+2*j]!=u || batch.result[6+j+3*i]!=u || batch.result[12+i+2*j]!=v)
      throw std::runtime_error("deci device intermediate mismatch");
  }
  batch.scratch_words=5;
  refused=false;
  try { batch.run(eig,0); } catch (const std::runtime_error&) { refused=true; }
  if (!refused) throw std::runtime_error("deci missing scratch bound");
  batch.scratch_words=6;
  batch.submit(eig,0); // abandoned queue drains before its input windows expire
  std::cout << "deci transform/scratch/async/reuse passed\n";
}
}
int main() {
  check(1,1,4711,0.);
  check(1,1,31811,.25,true);
  check(1,55,173,.3);
  check(13,7,63,-.4);
  check(17,19,4267,0.);
  check(9,6,8192,.7);
  chain();
  permutation();
  traces();
  shared_product();
  mapped_graph();
}

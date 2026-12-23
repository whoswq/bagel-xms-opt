// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/deci.h>
#include <src/smith/caspt2/generated_v2/deci_plan.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/tensor.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <functional>
#include <map>

namespace bagel { namespace SMITH { namespace MSCASPT2 { namespace fast_dd {

struct DensityJoin {
  using Links=std::map<int,v2_gen::deci_device::Share>;
  std::function<bool(gpu::deci::Batch&,double,const Links&)> run;
};

// The airj and risj contractions use the same T and L windows as aibj.
// Keep the small factors alive until every product in the batch completes.
struct ActiveDensity {
  using Vec = std::vector<double>;
  const Vec &i181, &i240, &g65, &r2, &g62t, &g62l;
  const Vec &i22, &i37, &wt, &wl, &g16;
  const Vec &g37, &g51, &g56, &g57, &g9, &g6t, &g28, &g6l;
  const Vec &g32, &g35, &uld, &ule1, &ule2, &g29, &g7, &vld1, &vld2, &vle;
  Vec &i94, &i103, &i43;
  Vec &xv, &vx, &xc, &cx, &i252, &i285;
};

// Direct and exchanged panels of the external doubles share one pair of
// local windows. Each axis order lists the source indices of [free,K].
inline bool density_pairs(const Tensor_<double>& t, const Tensor_<double>& l, double alpha,
    const IndexRange& c, const IndexRange& x, const IndexRange& v,
    const std::vector<double>& mt, const std::vector<double>& ml, double& s208,
    std::vector<double>& vv, std::vector<double>& cc, std::vector<double>& cv, std::vector<double>& vc,
    std::vector<double>& i79, std::vector<double>& i190, std::vector<double>& i222, std::vector<double>& i246,
    const ActiveDensity* active, size_t* device_products, const DensityJoin* joined=nullptr) {
  using namespace gpu::deci;
  const auto& cfg=smith_opt::active_config();
  const int C=c.size(), V=v.size(), A=x.size();
  const size_t pairs=size_t(C)*V, words=t.storage_window().localsize();
  // A combined submit also amortizes the two main transfers over the
  // derivative graph. Keep the original floor for stand-alone density.
  const size_t min_pairs=active && joined ? 512 : 1024;
  if (!cfg.gpu_subspace || !gpu::Caspt2Device::residual() || !t.same_storage_layout(l) ||
      pairs<min_pairs || pairs>46340 || words>(INT_MAX-2*pairs)/2) return false;
  // The combined path uploads O(A^3*(C+V)+A^4) factors and is useful
  // when the virtual dimension dominates. Check all flat int offsets.
  if (C<=0 || V<=0 || A<=0 || A>46340/V || A>46340/C) return false;
  if (active) {
    const size_t cols=2ull*A*A;
    if (A>V/4 || cols+1>INT_MAX/cols || pairs>INT_MAX/(cols+1)) return false;
  }
  try {
    Batch batch;
    batch.inputs={{t.storage_window().local_data(),words},{l.storage_window().local_data(),words}};
    batch.input_words=2*words;
    const int L=words;
    auto panel=[&](int base, std::array<const IndexRange*,4> axes, std::array<int,4> order, bool spin) {
      Pack p{int(batch.tiles.size()),0,0,spin ? 2 : 1,false};
      const auto& w=t.storage_window();
      for (const auto& b0 : *axes[0]) for (const auto& b1 : *axes[1])
        for (const auto& b2 : *axes[2]) for (const auto& b3 : *axes[3]) {
          if (p.count==65535) throw std::overflow_error("density tiles");
          const Index block[]={b0,b1,b2,b3};
          Tile tile{};
          int leading=1;
          tile.size=1;
          for (int d=0;d<4;++d) {
            const int i=order[d];
            tile.extent[d]=block[i].size();
            tile.size*=tile.extent[d];
            tile.stride[d]=leading;
            tile.start+=leading*(block[i].offset()-axes[i]->front().offset());
            leading*=axes[i]->size();
          }
          for (int s=0;s<p.terms;++s) {
            // arbi exchanges closed indices (0,2), all other spin
            // combinations exchange the virtual pair (1,3).
            const bool swap_c=s && axes[1]!=axes[3];
            const Index& i=swap_c ? b2 : b0;
            const Index& j=swap_c ? b0 : b2;
            const Index& a=s && !swap_c ? b3 : b1;
            const Index& b=s && !swap_c ? b1 : b3;
            size_t owner,off,count;
            std::tie(owner,off,count)=w.locate(generate_hash_key(i,a,j,b));
            if (owner || count!=size_t(tile.size) || off+count>words) throw std::logic_error("density layout");
            auto& src=tile.src[s];
            src.start=base+off;
            src.weight=spin ? (s ? -1. : 2.) : 1.;
            const size_t stride[]={1,i.size(),i.size()*a.size(),i.size()*a.size()*j.size()};
            for (int d=0;d<4;++d) {
              const int axis=order[d];
              const bool exchange=s && (axis%2==(swap_c ? 0 : 1));
              src.stride[d]=stride[exchange ? axis^2 : axis];
            }
          }
          ++p.count;
          p.largest=std::max(p.largest,tile.size);
          batch.tiles.push_back(tile);
        }
      return p;
    };
    auto vector_pack=[&](int start) {
      Tile tile{};
      tile.extent[0]=tile.size=pairs;
      tile.extent[1]=tile.extent[2]=tile.extent[3]=1;
      tile.stride[0]=tile.src[0].stride[0]=1;
      tile.src[0].start=start;
      tile.src[0].weight=1.;
      batch.tiles.push_back(tile);
      return Pack{int(batch.tiles.size()-1),1,int(pairs),1,false};
    };
    auto add=[&](int m,int n,int k,Pack left,Pack right) {
      if (m>INT_MAX/n || batch.result.size()>size_t(INT_MAX-m*n))
        throw std::overflow_error("density product");
      const int off=batch.result.size();
      batch.products.push_back({m,n,k,off,left,right});
      batch.result.resize(off+m*n);
      return off;
    };
    const std::array<const IndexRange*,4> doubles={&c,&v,&c,&v};
    auto ext_v=[&](int base,bool spin) { return panel(base,doubles,{3,0,1,2},spin); };
    auto ext_c=[&](int base,bool spin) { return panel(base,doubles,{2,0,1,3},spin); };
    const Pack lv=ext_v(L,true), lc=ext_c(L,true);
    // The generator proves equivalence using the same orbital spaces,
    // spin exchange and axis order as these independent fallback products.
    namespace generated=v2_gen::deci_device::pairs;
    DensityJoin::Links links;
    auto amplitude=[&](const generated::Panel& p) {
      const IndexRange* spaces[]={&c,&x,&v};
      return panel(p.lambda ? L : 0,
          {spaces[p.space[0]],spaces[p.space[1]],spaces[p.space[2]],spaces[p.space[3]]},
          {p.order[0],p.order[1],p.order[2],p.order[3]},p.spin);
    };
    auto pair_product=[&](const generated::Recipe& r) {
      const int dims[]={C,A,V};
      int m=1,n=1,k=1;
      for (int i=0;i<4;++i) {
        if (i<r.free) {
          m*=dims[r.a.space[r.a.order[i]]];
          n*=dims[r.b.space[r.b.order[i]]];
        } else k*=dims[r.a.space[r.a.order[i]]];
      }
      if (joined && r.share.source>=0) links.emplace(batch.products.size(),r.share);
      const int offset=add(m,n,k,amplitude(r.a),amplitude(r.b));
      batch.products.back().alpha=r.alpha;
      return offset;
    };
    const int dv=add(V,V,C*V*C,ext_v(0,false),lv);
    const int a79=pair_product(generated::a79);
    const int a190=pair_product(generated::a190);
    const int dc=add(C,C,C*V*V,lc,ext_c(0,false));
    const int a246=pair_product(generated::a246);
    const int a222=pair_product(generated::a222);
    int dcv=0, dvc=0;
    if (!active) {
      batch.inputs.push_back({mt.data(),pairs});
      batch.inputs.push_back({ml.data(),pairs});
      batch.input_words+=2*pairs;
      dcv=add(1,C*V,C*V,vector_pack(2*L),panel(L,doubles,{2,3,0,1},true));
      dvc=add(1,V*C,C*V,vector_pack(2*L+pairs),panel(0,doubles,{3,2,0,1},true));
    }

    std::vector<std::pair<std::vector<double>*,int>> extra;
    std::array<std::vector<double>,4> factors;
    std::vector<double> gt, gl, g4;
    if (active) {
      const auto& d=*active;
      auto factor_product=[&](std::vector<double>& dst,const generated::Recipe& r) {
        const int offset=pair_product(r);
        if (size_t(offset)+dst.size()!=batch.result.size()) throw std::logic_error("density factor shape");
        extra.push_back({&dst,offset});
      };
      const int A2=A*A, A3=A2*A;
      auto append=[&](const std::vector<double>& a) {
        if (a.size()>INT_MAX-batch.input_words) throw std::overflow_error("density window");
        const int base=batch.input_words;
        batch.inputs.push_back({a.data(),a.size()});
        batch.input_words+=a.size();
        return base;
      };
      // Dense factors are already contiguous. Describe their permutations
      // as single tiles instead of constructing a host copy per contraction.
      using Shape=std::array<int,4>;
      auto view=[&](int start, Shape shape, Shape strides) {
        Tile tile{};
        tile.size=1;
        tile.src[0].start=start;
        tile.src[0].weight=1.;
        for (int j=0;j<4;++j) {
          tile.extent[j]=shape[j];
          tile.stride[j]=tile.size;
          tile.size*=shape[j];
          tile.src[0].stride[j]=strides[j];
        }
        batch.tiles.push_back(tile);
        return Pack{int(batch.tiles.size()-1),1,tile.size,1,false};
      };
      auto dense=[&](const std::vector<double>& a, Shape shape, Shape strides) {
        Pack p=view(append(a),shape,strides);
        if (size_t(p.largest)!=a.size()) throw std::logic_error("density factor");
        return p;
      };
      auto accumulate=[&](std::vector<double>& dst, int m,int n,int k, Pack left,Pack right,
                          double scale=1., int transform=0,int matrix=0,bool transpose=false) {
        if (size_t(m)*n!=dst.size()) throw std::logic_error("density target");
        // Accumulate all independent writers before one final download.
        const auto prev=std::find_if(extra.begin(),extra.end(),[&](const auto& x){ return x.first==&dst; });
        if (prev==extra.end()) {
          const int offset=add(m,n,k,left,right);
          extra.push_back({&dst,offset});
        } else {
          batch.products.push_back({m,n,k,prev->second,left,right});
          batch.products.back().accumulate=1;
        }
        Product& op=batch.products.back();
        op.alpha=scale;
        op.transform=transform;
        op.matrix=matrix;
        if (transpose) {
          op.extent[0]=n; op.extent[1]=m; op.extent[2]=op.extent[3]=1;
          op.order[0]=1; op.order[1]=0;
        }
      };
      auto airj=[&](int base, std::array<int,4> order, bool spin=false) {
        return panel(base,{&x,&v,&c,&v},order,spin);
      };
      auto risj=[&](int base, std::array<int,4> order) {
        return panel(base,{&x,&v,&x,&v},order,false);
      };

      const std::array<const IndexRange*,4> arbi_axes={&c,&v,&c,&x};
      auto arbi=[&](int base,Shape order,bool spin=false) { return panel(base,arbi_axes,order,spin); };
      const int g16=append(d.g16);
      // Pass 4A and diagonal terms of 4B. Exchange now swaps closed indices.
      auto ac=[&](const std::vector<double>& a) { return dense(a,{A,C,1,1},{1,A,0,0}); };
      accumulate(cv,1,C*V,A*C,ac(d.i22),arbi(L,{0,1,3,2},true));
      accumulate(vc,1,V*C,A*C,ac(d.i37),arbi(0,{1,0,3,2},true));
      accumulate(d.xv,A,V,A*C*C,dense(d.wt,{A,A,C,C},{1,A,A2,A2*C}),arbi(L,{1,3,0,2}));
      accumulate(d.vx,V,A,A*C*C,arbi(0,{1,3,0,2}),dense(d.wl,{A,A,C,C},{A,1,A2,A2*C}));
      factor_product(d.i43,generated::i43);
      accumulate(vv,V,V,A*C*C,arbi(0,{1,0,2,3}),arbi(L,{1,0,2,3},true),1.,-A,g16);
      for (Shape order : {Shape{2,0,1,3},Shape{0,2,1,3}})
        accumulate(cc,C,C,A*C*V,arbi(0,order),arbi(L,order,true),-1.,-A,g16,true);

      // Pass 3A. K=(a,i,p) for T[p,a,i,b], so a G65 factor on p can
      // operate directly on the last axis of the packed matrix.
      const int g65=append(d.g65);
      auto av=[&](const std::vector<double>& a) { return dense(a,{A,V,1,1},{1,A,0,0}); };
      accumulate(cv,1,C*V,A*V,av(d.i181),airj(L,{2,3,0,1},true));
      accumulate(vc,1,V*C,A*V,av(d.i240),airj(0,{3,2,0,1},true));
      const int k=A*V*C;
      factor_product(d.i252,generated::i252);
      accumulate(vv,V,V,k,airj(0,{3,1,2,0}),airj(L,{3,1,2,0},true),1.,-A,g65);
      accumulate(vv,V,V,k,airj(0,{1,3,2,0}),airj(L,{1,3,2,0},true),1.,-A,g65);

      // Pass 3B. Place the free active index first in the two pair
      // transforms. This folds the GTr/GLr -> GTp/GLp transposes into G.
      gt.resize(d.r2.size());
      gl.resize(d.r2.size());
      g4.resize(d.r2.size());
      for (int j=0;j<A;++j) for (int i=0;i<A;++i)
        for (int y=0;y<A;++y) for (int p=0;p<A;++p) {
          const int col=A2*(i+A*j);
          const double r=d.r2[p+A*(i+A*(y+A*j))];
          gt[y+A*p+col]=-2.*r;
          gl[y+A*p+col]=-2.*d.r2[i+A*(p+A*(j+A*y))];
          g4[p+A*y+col]=4.*r;
        }
      const Pack tr=risj(0,{0,2,1,3}), lr=risj(L,{0,2,1,3});
      accumulate(cc,C,C,A*V*V,airj(0,{2,1,3,0}),airj(L,{2,1,3,0},true),-1.,-A,g65,true);
      accumulate(d.cx,A,C,A*V*V,tr,airj(L,{2,0,1,3}),1.,A2,append(gt),true);
      accumulate(d.xc,A,C,A*V*V,lr,airj(0,{2,0,1,3}),1.,A2,append(gl));

      // Pass 5. Only the A^4 intermediate returns for the R3 contraction.
      accumulate(d.xv,A,V,A2*V,dense(d.g62t,{A,A,A,V},{A2,1,A,A3}),risj(L,{3,0,2,1}),2.);
      accumulate(d.vx,V,A,A2*V,risj(0,{3,0,2,1}),dense(d.g62l,{A,A,A,V},{A,1,A2,A3}),2.);
      factor_product(d.i285,generated::i285);
      accumulate(vv,V,V,A2*V,risj(0,{3,1,0,2}),risj(L,{3,1,0,2}),1.,-A2,append(g4));

      // Pass 1C. Each matrix is read in the original SMITH layout.
      const std::array<const IndexRange*,4> ai={&x,&v,&c,&x}, ab={&c,&v,&x,&x};
      auto ia=[&](int base,Shape axes) { return panel(base,ai,axes,false); };
      auto ib=[&](int base,Shape axes) { return panel(base,ab,axes,false); };
      auto g=[&](const std::vector<double>& data,int width,Shape strides) {
        return dense(data,{A,A,A,width},strides);
      };
      const Pack li=ia(L,{0,3,2,1}), ti=ia(0,{0,3,2,1});
      const Pack lb=ib(L,{2,3,0,1}), tb=ib(0,{2,3,0,1});
      factor_product(d.i94,generated::i94);
      accumulate(d.i103,A2,A2,C*V,lb,ti,-1.);
      accumulate(d.i103,A2,A2,C*V,lb,tb,2.);
      accumulate(d.i103,A2,A2,C*V,li,tb,-1.);
      const Pack lic=ia(L,{2,0,3,1}), lbc=ib(L,{0,2,3,1});
      const Pack liv=ia(L,{1,0,3,2}), lbv=ib(L,{1,2,3,0});
      accumulate(d.xc,A,C,A2*V,g(d.g37,V,{A2,1,A,A3}),ia(0,{2,0,3,1}));
      accumulate(d.xc,A,C,A2*V,g(d.g51,V,{1,A2,A,A3}),ib(0,{0,2,3,1}),-1.);
      accumulate(d.cx,C,A,A2*V,lic,g(d.g56,V,{A,1,A2,A3}));
      accumulate(d.cx,C,A,A2*V,lbc,g(d.g57,V,{A2,1,A,A3}),-1.);
      accumulate(d.xv,A,V,A2*C,g(d.g9,C,{A,1,A2,A3}),liv,-1.);
      accumulate(d.xv,A,V,A2*C,g(d.g6t,C,{A2,1,A,A3}),lbv);
      accumulate(d.vx,V,A,A2*C,ia(0,{1,0,3,2}),g(d.g28,C,{A,A2,1,A3}),-1.);
      accumulate(d.vx,V,A,A2*C,ib(0,{1,2,3,0}),g(d.g6l,C,{1,A2,A,A3}));

      // For each (i,a), multiply the stacked [airs;arbs] amplitudes by
      // a 2x2 block matrix. Direct and exchange channels share that read.
      // The last row of U is the contraction with G65 required by Pass 2.
      const int rows=2*A2+1;
      for (auto& f : factors) f.resize(size_t(2*A2)*rows);
      for (int j=0;j<A2;++j) {
        const int jt=j/A+(j%A)*A;
        auto fill=[&](int q, int i, double a,double b,double c,double e) {
          double* col=factors[q].data()+j*rows+i;
          col[0]=a;
          col[rows*A2]=b;
          col[A2]=c;
          col[A2+rows*A2]=e;
        };
        for (int i=0;i<A2;++i) {
          const int t=i+j*A2;
          fill(0,i,-d.g35[t],2.*d.g35[t],d.g32[t],-d.g35[t]);
          fill(1,i,-d.uld[t],2.*d.uld[t],d.ule1[t],-d.ule2[t]);
          fill(2,i,d.g29[t],-d.g7[t],-d.g7[t],2.*d.g7[t]);
          fill(3,i,d.vld1[t],-d.vld2[t],-d.vle[t],2.*d.vle[t]);
        }
        for (int q=0;q<2;++q) {
          const double g=d.g65[q ? j : jt];
          factors[q][2*A2+j*rows]=-g;
          factors[q][2*A2+(j+A2)*rows]=2.*g;
        }
      }
      std::array<Pack,4> matrices;
      for (int q=0;q<4;++q) matrices[q]=dense(factors[q],{rows,2*A2,1,1},{1,rows,0,0});
      batch.scratch_words=size_t(rows)*pairs;
      if (batch.scratch_words>INT_MAX-batch.input_words) throw std::overflow_error("density scratch");
      auto stacked=[&](int base) {
        Pack p=ia(base,{2,1,0,3});
        Pack b=ib(base,{0,1,2,3});
        for (int t=0;t<b.count;++t) batch.tiles[b.start+t].start+=A2*C*V;
        p.count+=b.count;
        p.largest=std::max(p.largest,b.largest);
        return p;
      };
      const Pack stack_t=stacked(0), stack_l=stacked(L);
      // Consume each intermediate completely before overwriting this slot.
      auto produce=[&](int q) {
        batch.products.push_back({rows,C*V,2*A2,0,matrices[q],q%2 ? stack_l : stack_t});
        batch.products.back().scratch_offset=0;
      };
      auto u=[&](int offset,Shape shape,Shape strides) {
        return view(batch.input_words+offset,shape,strides);
      };
      auto uv=[&](bool exchange,bool swap=false) {
        return u(exchange ? A2 : 0,{A,C,V,A},{swap ? 1 : A,rows,rows*C,swap ? A : 1});
      };
      auto trace=[&]() { return u(2*A2,{C,V,1,1},{rows,rows*C,0,0}); };
      produce(0);
      accumulate(cv,1,C*V,C*V,trace(),panel(L,doubles,{2,3,0,1},true),2.);
      accumulate(cc,C,C,A2*V,lic,u(A2,{C,A,A,V},{rows,1,A,rows*C}),-1.);
      accumulate(cc,C,C,A2*V,lbc,u(0,{C,A,A,V},{rows,1,A,rows*C}),-1.);
      accumulate(vv,V,V,A2*C,u(A2,{V,A,A,C},{rows*C,1,A,rows}),liv);
      accumulate(vv,V,V,A2*C,u(0,{V,A,A,C},{rows*C,1,A,rows}),lbv);
      accumulate(d.xv,A,V,k,uv(false),airj(L,{1,2,3,0}));
      accumulate(d.xv,A,V,k,uv(true),airj(L,{3,2,1,0}));
      produce(1);
      accumulate(vc,1,V*C,C*V,trace(),panel(0,doubles,{3,2,0,1},true),2.);
      accumulate(d.vx,V,A,k,airj(0,{1,2,3,0}),uv(false,true));
      accumulate(d.vx,V,A,k,airj(0,{3,2,1,0}),uv(true));
      produce(2);
      accumulate(d.cx,C,A,k,arbi(L,{0,2,1,3}),uv(false));
      accumulate(d.cx,C,A,k,arbi(L,{2,0,1,3}),uv(true));
      produce(3);
      accumulate(d.xc,A,C,k,uv(false,true),arbi(0,{0,2,1,3}));
      accumulate(d.xc,A,C,k,uv(true),arbi(0,{2,0,1,3}));
    }
    if (!joined || !joined->run || !joined->run(batch,alpha,links))
      batch.run({},smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib),alpha);

    auto merge=[&](std::vector<double>& dst, int offset, double scale) {
      for (size_t i=0;i<dst.size();++i) dst[i]+=scale*batch.result[offset+i];
    };
    merge(vv,dv,8.);
    merge(cc,dc,-8.);
    if (!active) {
      merge(cv,dcv,2.);
      merge(vc,dvc,2.);
    }
    merge(i79,a79,2.);
    merge(i190,a190,2.);
    merge(i246,a246,-2.);
    merge(i222,a222,-2.);
    for (int i=0;i<V;++i) s208+=4.*batch.result[dv+(V+1)*i];
    for (const auto& part : extra) merge(*part.first,part.second,1.);
    if (device_products) *device_products=batch.products.size();
    if (cfg.caspt2_iter_profile)
      std::printf("CASPT2_GPU_DENSITY products=%zu bytes=%zu input=%zu output=%zu scratch=%zu reuse=%zu\n",
          batch.products.size(),batch.peak,batch.input_words*8,batch.result.size()*8,
          batch.scratch_words*8,batch.reused_words*8);
    return true;
  } catch (const std::exception& e) {
    if (cfg.caspt2_iter_profile) std::printf("CASPT2_GPU_DENSITY products=0 fallback=%s\n",e.what());
    return false;
  }
}
} } } }

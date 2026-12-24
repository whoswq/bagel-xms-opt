// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/smith_v2_runtime.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/deci_graph.h>
#include <src/smith/caspt2/generated_v2/deci_plan.h>
#include <climits>
#include <cstdio>

namespace bagel { namespace SMITH { namespace v2_rt {

// Bind the generated device graph to the current index ranges. The
// independent external reductions also serve as a smaller fallback.
class DeciSchedule {
  using Batch = gpu::deci::Batch;
  using Product = gpu::deci::Product;
  using Pack = gpu::deci::Pack;
  using Tile = gpu::deci::Tile;

  struct Entry {
    int target, offset, spaces[2];
    double alpha;
    bool scalar;
  };
  Batch batch_;
  std::map<int,Entry> results_;
  std::map<int,int> bases_;
  std::map<int,std::pair<size_t,const GemmSpec*>> sources_;
  std::vector<double> active_fock_;
  size_t saved_words_=0;
  double saved_flops_=0.;

  // The generator compares full tensor expressions. Only sizes and
  // addresses depend on this invocation's tiling. Read the result before
  // its scratch slot is overwritten by the next contraction.
  void relay(const ExecState& st,gpu::deci::Graph& graph,
             const v2_gen::deci_device::Share& share,const Product& dst,int offset,bool output) {
    const auto& item=sources_.at(share.source);
    const auto& src=batch_.products.at(item.first);
    const auto& g=*item.second;
    const int size=dst.m*dst.n;
    if (src.scratch_offset<0 || src.m*src.n!=size || src.k!=dst.k || offset<0)
      throw std::logic_error("deci shared product shape");
    gpu::deci::Relay r{item.first,src.scratch_offset,offset,size,
                       share.scale*(share.energy ? st.e0 : 1.),output};
    bool identity=true;
    for (int i=0;i<g.out_rank;++i) identity&=share.axis[i]==i;
    if (!identity) {
      if (g.out_rank>4) throw std::logic_error("deci shared permutation");
      for (int i=0;i<4;++i) {
        const int axis=i<g.out_rank ? share.axis[i] : g.out_rank;
        r.extent[i]=i<g.out_rank ? st.pindex[g.out_spaces[axis]]->size() : 1;
        r.stride[i]=length(st,axis,g.out_spaces);
      }
    }
    graph.relays.push_back(r);
    saved_words_+=(size_t(dst.m)+dst.n)*dst.k;
    saved_flops_+=2.*dst.m*dst.n*dst.k;
  }

  static int length(const ExecState& st, int rank, const int* spaces, const int* axes=nullptr) {
    int value=1;
    for (int d=0;d<rank;++d) {
      const int n=st.pindex[spaces[axes ? axes[d] : d]]->size();
      if (n<=0 || n>INT_MAX/value) throw std::overflow_error("deci dimensions");
      value*=n;
    }
    return value;
  }

  int input(const ExecState& st, int slot) {
    auto it=bases_.find(slot);
    if (it!=bases_.end()) return it->second;
    const size_t count=st.slots[slot]->storage_window().localsize();
    if (!st.slot_bases[slot] || count>INT_MAX-batch_.input_words)
      throw std::overflow_error("deci input");
    const int base=batch_.input_words;
    batch_.inputs.push_back({st.slot_bases[slot],count});
    batch_.input_words+=count;
    bases_[slot]=base;
    return base;
  }

  static bool supports(const ExecState& st, const OperandViewDesc& op) {
    auto external=[&](int slot) {
      return slot>=st.table.first_ext && slot<st.table.first_temp && st.slots[slot] && st.slot_bases[slot];
    };
    if (op.rank!=2 && op.rank!=4) return false;
    if (!op.is_linear_comb) return external(op.direct_slot);
    if (op.n_terms<1 || op.n_terms>2) return false;
    for (int i=0;i<op.n_terms;++i) {
      const auto& term=op.terms[i];
      if (!external(term.tensor_slot) || !guard_active(term.guard,st.diagonal,st.has_weight)) return false;
      for (int j=0;j<term.weight.n_terms;++j) {
        const auto& w=term.weight.terms[j];
        if (w.n_atoms>1 || (w.n_atoms==1 && w.atoms[0].kind!=1)) return false;
      }
    }
    return true;
  }

  // Fold routing, permutation, linear combinations and affine diagonal
  // Fock factors into one gather for each matrix. Both matrices store
  // the contracted indices last, independent of the old BLAS transpose.
  Pack pack(const ExecState& st, const OperandViewDesc& op, const int* axes,
            int nfree, const int* free_axes, int nk, const int* k_order, int eig_axis=-1) {
    const int rank=op.rank;
    if (nfree+nk!=rank) throw std::logic_error("deci rank");
    int order[4]{}, spaces[4]{};
    int stride[4]{};
    int size=1;
    for (int d=0;d<rank;++d) {
      const int tag=d<nfree ? free_axes[d] : -1-k_order[d-nfree];
      const int i=std::find(axes,axes+rank,tag)-axes;
      if (i==rank) throw std::logic_error("deci axis");
      order[d]=i;
      spaces[d]=op.spaces[i];
      stride[d]=size;
      const int extent=st.pindex[spaces[d]]->size();
      if (extent<1 || size>INT_MAX/extent) throw std::overflow_error("deci operand");
      size*=extent;
    }

    Pack p{int(batch_.tiles.size()),0,0,op.is_linear_comb ? op.n_terms : 1,false};
    std::vector<std::array<Index,4>> blocks;
    enumerate_tiles<4>(st.pindex,rank,spaces,blocks);
    if (blocks.empty() || blocks.size()>65535) throw std::overflow_error("deci tiles");
    p.count=blocks.size();
    for (const auto& block : blocks) {
      Tile tile{};
      tile.size=1;
      for (int d=0;d<4;++d) {
        tile.extent[d]=1;
        if (d>=rank) continue;
        const auto& range=*st.pindex[spaces[d]];
        const size_t offset=block[d].offset()-range.front().offset();
        if (offset>size_t(range.size()) || block[d].size()>range.size()-offset ||
            block[d].offset()+block[d].size()>st.eig->size()) throw std::logic_error("deci range");
        tile.orbital[d]=block[d].offset();
        tile.extent[d]=block[d].size();
        tile.stride[d]=stride[d];
        tile.start+=offset*stride[d];
        tile.size*=tile.extent[d];
      }
      p.largest=std::max(p.largest,tile.size);
      for (int t=0;t<p.terms;++t) {
        auto& src=tile.src[t];
        const auto* term=op.is_linear_comb ? op.terms+t : nullptr;
        const int slot=term ? term->tensor_slot : op.direct_slot;
        Index index[4];
        int perm[4]{};
        for (int d=0;d<rank;++d) {
          perm[d]=term ? term->perm[order[d]] : order[d];
          index[perm[d]]=block[d];
        }
        if (slot>=st.table.first_temp) {
          const auto& span=live_.at(slot);
          if (span.size!=size) throw std::logic_error("deci temporary layout");
          src.start=int(batch_.input_words)+span.offset;
          int step=1;
          for (int i=0;i<rank;++i) {
            const int d=std::find(perm,perm+rank,i)-perm;
            if (d==rank) throw std::logic_error("deci temporary permutation");
            src.stride[d]=step;
            src.start+=(tile.orbital[d]-st.pindex[spaces[d]]->front().offset())*step;
            step*=st.pindex[spaces[d]]->size();
          }
        } else {
          const int base=input(st,slot);
          const auto& storage=st.slots[slot]->storage_window();
          size_t owner,off,count;
          std::tie(owner,off,count)=storage.locate(hash_key_n(index,rank));
          if (owner || count!=size_t(tile.size) || off+count>storage.localsize())
            throw std::logic_error("deci layout");
          src.start=base+off;
          int s[4]={1};
          for (int d=1;d<rank;++d) s[d]=s[d-1]*index[d-1].size();
          for (int d=0;d<rank;++d) src.stride[d]=s[perm[d]];
        }
        if (!term) {
          if (eig_axis<0) src.weight=1.;
          else {
            src.eig[eig_axis]=1.;
            p.weighted=true;
          }
        } else {
          for (int j=0;j<term->weight.n_terms;++j) {
            const auto& w=term->weight.terms[j];
            if (!w.n_atoms) src.weight+=w.coeff;
            else if (w.atoms[0].kind==0) src.weight+=w.coeff*st.e0;
            else {
              const int d=std::find(order,order+rank,w.atoms[0].id)-order;
              if (d==rank) throw std::logic_error("deci eigenvalue");
              src.eig[d]+=w.coeff;
              p.weighted=true;
            }
          }
        }
      }
      batch_.tiles.push_back(tile);
    }
    return p;
  }

  void plan(const ExecState& st, int i) {
    const auto& step=st.table.steps[i];
    Product p{};
    Entry entry{};
    if (step.kind==2) {
      const auto& g=st.table.gemms[step.sub_idx];
      if (g.out_rank!=2 || !g.c_direct || g.nM+g.nN!=2 || g.n_keigs ||
          !guard_active(g.guard,st.diagonal,st.has_weight) || !supports(st,g.opA) ||
          !supports(st,g.opB) || weight_has_eig(g.outer_weight)) return;
      for (int d=0;d<2;++d)
        if ((d<g.nM ? g.m_axes[d] : g.n_axes[d-g.nM])!=d) return;
      p.m=length(st,g.nM,g.out_spaces);
      p.n=length(st,g.nN,g.out_spaces+g.nM);
      p.k=length(st,g.k_rank,g.k_spaces);
      if (double(p.k)*std::max(p.m,p.n)<65536 || p.m>INT_MAX/p.n) return;
      entry={g.target_slot,0,{g.out_spaces[0],g.out_spaces[1]},
             eval_weight_scalar(g.outer_weight,st.e0,st.scalar_vals.data()),false};
      p.a=pack(st,g.opA,g.opA_axes,g.nM,g.m_axes,g.nK,g.k_order);
      p.b=pack(st,g.opB,g.opB_axes,g.nN,g.n_axes,g.nK,g.k_order);
    } else if (step.kind==4) {
      const auto& d=st.table.ddots[step.sub_idx];
      if (d.is_unary_trace || d.k_rank!=4 || d.n_keigs>1 || d.opA.is_linear_comb ||
          d.opB.is_linear_comb || !guard_active(d.guard,st.diagonal,st.has_weight) ||
          !supports(st,d.opA) || !supports(st,d.opB) || weight_has_eig(d.outer_weight)) return;
      entry={d.target_slot,0,{},eval_weight_scalar(d.outer_weight,st.e0,st.scalar_vals.data()),true};
      p=dot(st,d);
    } else return;
    if (batch_.result.size()>INT_MAX-size_t(p.m)*p.n) throw std::overflow_error("deci output");
    p.offset=entry.offset=batch_.result.size();
    batch_.result.resize(batch_.result.size()+size_t(p.m)*p.n);
    batch_.products.push_back(p);
    results_.emplace(i,entry);
  }

  // Dense scratch spans replace SMITH tensors. The generator emits the
  // final reader of each slot, including consumers in the opaque kernels.
  struct Span {
    int offset, size, end, linear;
  };
  std::map<int,Span> live_;
  size_t allocated_=0;

  int reserve(int pos, const v2_gen::deci_device::Op& op, int size) {
    if (op.add) {
      const auto& span=live_.at(op.target);
      if (span.size!=size) throw std::logic_error("deci accumulation layout");
      return span.offset;
    }
    std::vector<std::pair<int,int>> ranges;
    for (auto it=live_.begin();it!=live_.end();) {
      const auto& span=it->second;
      if (span.end<pos) it=live_.erase(it);
      else {
        ranges.emplace_back(span.offset,span.size);
        ++it;
      }
    }
    std::sort(ranges.begin(),ranges.end());
    int off=0;
    for (const auto& r:ranges) {
      if (size<=r.first-off) break;
      off=r.first+r.second;
    }
    if (size_t(off)+size>INT_MAX-batch_.input_words || op.last_use<=pos)
      throw std::overflow_error("deci scratch");
    batch_.scratch_words=std::max(batch_.scratch_words,size_t(off)+size);
    live_.emplace(op.target,Span{off,size,op.last_use,op.linear});
    allocated_+=size;
    return off;
  }

  // A linear update to a temporary has no independent storage. Fold it
  // directly into each consumer's gather, after the dense scratch term.
  Pack operand(const ExecState& st, const OperandViewDesc& op, const int* axes,
               int nf, const int* free, const GemmSpec& g, bool left) {
    int eig=-1;
    if (left && g.n_keigs) eig=nf+g.k_eigs[0].k_idx;
    if (!op.is_linear_comb && op.direct_slot>=st.table.first_temp) {
      const auto& span=live_.at(op.direct_slot);
      if (span.linear>=0) {
        const auto& update=st.table.linears[span.linear];
        if (eig>=0 || update.out_rank!=op.rank || update.n_terms>2)
          throw std::logic_error("deci gather");
        OperandViewDesc view=op;
        view.is_linear_comb=true;
        const int packed=span.size ? 1 : 0;
        view.n_terms=packed+update.n_terms;
        if (packed) {
          auto& first=view.terms[0];
          first.tensor_slot=op.direct_slot;
          first.rank=op.rank;
          for (int x=0;x<op.rank;++x) first.perm[x]=x;
          first.weight.n_terms=1;
          first.weight.terms[0].n_atoms=0;
          first.weight.terms[0].coeff=1.;
        }
        std::copy_n(update.terms,update.n_terms,view.terms+packed);
        return pack(st,view,axes,nf,free,g.nK,g.k_order);
      }
    }
    return pack(st,op,axes,nf,free,g.nK,g.k_order,eig);
  }

  Product dot(const ExecState& st, const DdotSpec& d) {
    Product p{};
    p.m=p.n=1;
    p.k=length(st,4,d.k_spaces);
    int a[4],b[4],k[4]={0,1,2,3};
    for (int j=0;j<4;++j) {
      a[d.opA_perm_to_k[j]]=-1-j;
      b[d.opB_perm_to_k[j]]=-1-j;
    }
    p.a=pack(st,d.opA,a,0,nullptr,4,k,d.n_keigs ? d.k_eigs[0].k_idx : -1);
    p.b=pack(st,d.opB,b,0,nullptr,4,k);
    return p;
  }

  void build(const ExecState& st, gpu::deci::Graph& graph, bool flat=false, size_t tail=0) {
    namespace plan=v2_gen::deci_device::deci;
    const auto& t=st.table;
    if (t.num_steps!=plan::steps || t.num_slots!=plan::slots || t.num_outputs!=5)
      throw std::logic_error("deci schedule mismatch");
    // Fix external addresses before assigning any scratch offsets.
    for (int i=t.first_ext;i<t.first_temp;++i) input(st,i);
    const auto& active=*st.pindex[1];
    if (!active.nblock() || (!flat && active.nblock()!=1))
      throw std::logic_error("deci active layout");
    graph.active=active.size();
    const auto& config=smith_opt::active_config();
    graph.moduli=!config.ozaki ? 0 : (config.iteration_moduli==14 ? 14 : config.ozaki_moduli);
    graph.profile=config.caspt2_iter_profile;
    const int n=graph.active;
    if (n<1 || n>35) throw std::overflow_error("deci active extent");
    // The generated projections see a single dense active space. The
    // gathers for T, L, and all intermediate tensors already address
    // global coordinates. Only the active Fock block needs assembling.
    const auto& storage=st.slots[plan::fock]->storage_window();
    const auto origin=active.front().offset();
    if (active.nblock()>1) {
      size_t next=origin;
      for (const auto& x:active) {
        if (x.offset()!=next || !x.size() || x.size()>size_t(n)-(next-origin))
          throw std::logic_error("deci active range");
        next+=x.size();
      }
      if (next-origin!=size_t(n) || batch_.input_words>size_t(INT_MAX-n*n))
        throw std::overflow_error("deci dense Fock");
      active_fock_.resize(n*n);
      graph.fock=int(batch_.input_words);
      batch_.inputs.push_back({active_fock_.data(),active_fock_.size()});
      batch_.input_words+=active_fock_.size();
    }
    for (const auto& j:active) for (const auto& i:active) {
      size_t owner,off,count;
      std::tie(owner,off,count)=storage.locate(generate_hash_key(i,j));
      if (owner || count!=i.size()*j.size() || off>storage.localsize() || count>storage.localsize()-off)
        throw std::logic_error("deci active Fock");
      if (active.nblock()==1) graph.fock=bases_.at(plan::fock)+off;
      else for (size_t k=0;k<j.size();++k)
        std::copy_n(st.slot_bases[plan::fock]+off+k*i.size(),i.size(),
                    active_fock_.data()+(i.offset()-origin)+n*(j.offset()-origin+k));
    }
    const int ranks[]={0,2,4,6,6};
    size_t words=0;
    for (int i=0;i<5;++i) {
      graph.offsets[i]=words;
      size_t expected=1;
      for (int k=0;k<ranks[i];++k) expected*=n;
      if ((!flat && (!st.slot_bases[i] || st.slots[i]->storage_window().localsize()!=expected)) ||
          expected>INT_MAX-words)
        throw std::logic_error("deci output layout");
      words+=expected;
    }
    graph.offsets[5]=words;
    // The density tail is known before binding the joint graph. Reserve
    // both outputs together to avoid growing the CI buffer geometrically.
    if (tail>INT_MAX-words) throw std::overflow_error("deci density output");
    if (tail) batch_.result.reserve(words+tail);
    batch_.result.resize(words);
    append(st,graph,plan::ops,false);
    if (batch_.products.empty()) throw std::logic_error("deci empty graph");
    graph.bind(batch_);
  }

  template<size_t N>
  void append(const ExecState& st, gpu::deci::Graph& graph,
              const v2_gen::deci_device::Op (&ops)[N], bool add_scalar) {
    namespace plan=v2_gen::deci_device;
    const auto& t=st.table;
    // A frozen core can leave the correlated closed range empty. A
    // zero-length sum has no product, but an appended linear update
    // may still survive. Propagate zeros through the actual dataflow.
    const bool empty_closed=st.pindex[0]->size()==0;
    auto closed=[](int rank,const int* spaces) {
      return std::find(spaces,spaces+rank,0)!=spaces+rank;
    };
    auto zero=[&](const OperandViewDesc& view) {
      return !view.is_linear_comb && view.direct_slot>=t.first_temp && !live_.count(view.direct_slot);
    };
    int pos=-1;
    for (auto op:ops) {
      ++pos;
      if (op.kind==plan::project) {
        const auto& q=t.opaques[op.index];
        if (empty_closed && !live_.count(q.input_slots[0])) continue;
        const auto& span=live_.at(q.input_slots[0]);
        graph.projections.push_back({batch_.products.size()-1,q.orig_tid,span.offset});
        continue;
      }
      Product p{};
      if (op.kind==plan::dot) {
        const auto& d=t.ddots[op.index];
        if (empty_closed && closed(d.k_rank,d.k_spaces)) continue;
        if (op.traces) {
          if (op.traces<2 || op.traces>6 || op.traces%2 || size_t(pos+op.traces)>N)
            throw std::logic_error("deci trace group");
          gpu::deci::TraceGroup group{batch_.products.size(),op.traces,{}};
          for (int i=0;i<op.traces;++i) {
            const auto& trace=t.ddots[ops[pos+i].index];
            group.axis[i]=trace.n_keigs ? trace.k_eigs[0].k_idx : -1;
          }
          graph.traces.push_back(group);
        }
        p=dot(st,d);
        p.alpha=eval_weight_scalar(d.outer_weight,st.e0,st.scalar_vals.data());
      } else {
        const auto& g=t.gemms[op.index];
        if (empty_closed) {
          if (closed(g.out_rank,g.out_spaces)) continue;
          if (closed(g.k_rank,g.k_spaces) || zero(g.opA) || zero(g.opB)) {
            if (op.linear>=0) live_.emplace(op.target,Span{0,0,op.last_use,op.linear});
            continue;
          }
          const auto prev=live_.find(op.target);
          op.add=prev!=live_.end() && prev->second.size;
          if (!op.add && prev!=live_.end()) live_.erase(prev);
        }
        p.m=length(st,g.nM,g.out_spaces,g.m_axes);
        p.n=length(st,g.nN,g.out_spaces,g.n_axes);
        p.k=length(st,g.k_rank,g.k_spaces);
        if (p.m>INT_MAX/p.n) throw std::overflow_error("deci product");
        if (!add_scalar) sources_.emplace(op.index,std::make_pair(batch_.products.size(),&g));
        if (add_scalar && op.share.source>=0 && sources_.count(op.share.source)) {
          // Preserve projection order. A copy made in the main graph
          // must survive all intervening scratch writes.
          const int size=p.m*p.n;
          const size_t off=batch_.scratch_words;
          if (off+size>INT_MAX-batch_.input_words) throw std::overflow_error("deci shared scratch");
          relay(st,graph,op.share,p,int(off),false);
          live_.emplace(op.target,Span{int(off),size,op.last_use,-1});
          batch_.scratch_words+=size;
          allocated_+=size;
          continue;
        }
        p.a=operand(st,g.opA,g.opA_axes,g.nM,g.m_axes,g,true);
        p.b=operand(st,g.opB,g.opB_axes,g.nN,g.n_axes,g,false);
        if (!g.c_direct) {
          if (g.out_rank>4) throw std::logic_error("deci output rank");
          for (int j=0;j<4;++j) {
            p.extent[j]=j<g.out_rank ? st.pindex[g.out_spaces[j]]->size() : 1;
            p.order[j]=j<g.out_rank ? g.c_unpack_perm[j] : j;
          }
        }
        p.alpha=eval_weight_scalar(g.outer_weight,st.e0,st.scalar_vals.data());
      }
      p.accumulate=op.add || (add_scalar && op.target==0);
      if (op.target) p.scratch_offset=reserve(pos,op,p.m*p.n);
      batch_.products.push_back(p);
    }
  }

  bool execute_graph(ExecState& st) {
    const auto& cfg=smith_opt::active_config();
    gpu::deci::Graph graph{};
    try {
      build(st,graph);
      batch_.run(*st.eig,smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib));
      if (graph.next!=graph.projections.size()) throw std::logic_error("deci graph incomplete");
    } catch (const std::exception& e) {
      if (cfg.caspt2_iter_profile) std::printf("CASPT2_GPU_GRAPH products=0 fallback=%s\n",e.what());
      return false;
    }
    if (cfg.caspt2_iter_profile)
      std::printf("CASPT2_GPU_DECI products=%zu tiles=%zu bytes=%zu input=%zu output=%zu graph=1 projections=%zu scratch=%zu logical=%zu reused=%zu\n",
            batch_.products.size(),batch_.tiles.size(),batch_.peak,batch_.input_words*8,batch_.result.size()*8,
            graph.next,batch_.scratch_words*8,allocated_*8,batch_.reused_words*8);
    // Commit only after the entire graph has succeeded. Verification keeps
    // the independent, unfused host answer for subsequent queues.
    if (cfg.gpu_verify) {
      for (int i=0;i<st.table.num_steps;++i) execute_step_ref(st,st.table.steps[i]);
      for (int i=0;i<5;++i) {
        double err=0.,scale=0.;
        for (size_t j=graph.offsets[i];j<graph.offsets[i+1];++j) {
          const double ref=st.slot_bases[i][j-graph.offsets[i]];
          err=std::hypot(err,batch_.result[j]-ref);
          scale=std::hypot(scale,ref);
        }
        std::printf("CASPT2_GPU_DECI_CHECK density=%d error=%.6e scale=%.6e failed=%d\n",
            i,err,scale,int(!(err<=1.e-12*std::max(1.,scale))));
      }
    } else {
      st.add_rank0_delta(0,batch_.result[0]);
      for (int i=1;i<5;++i)
        std::copy(batch_.result.begin()+graph.offsets[i],batch_.result.begin()+graph.offsets[i+1],
                  const_cast<double*>(st.slot_bases[i]));
    }
    return true;
  }

 public:
  // Evaluate the density products and the CI derivative of the same
  // state together. T and L + w T enter both with identical layouts.
  // Compose into a private batch so a rejected placement leaves the
  // original density batch valid and the CI result absent.
  bool join(const ExecState& st, const ExecState& shift, Batch& density, double mix,
            std::array<std::vector<double>,5>& result,const std::map<int,v2_gen::deci_device::Share>& links) {
    const auto& cfg=smith_opt::active_config();
    gpu::deci::Graph graph{};
    try {
      if (density.inputs.size()<2 || density.epilogue) return false;
      batch_.inputs=density.inputs;
      batch_.input_words=density.input_words;
      for (int i=st.table.first_ext;i<st.table.first_temp;++i) {
        const std::string name=st.table.tensor_names[i];
        if (name=="f1") continue;
        const int j=name=="t2" ? 0 : 1;
        if ((j && name!="l2") || density.inputs[j].base!=st.slot_bases[i] ||
            density.inputs[j].count!=st.slots[i]->storage_window().localsize()) return false;
        bases_[i]=j ? int(density.inputs[0].count) : 0;
      }
      build(st,graph,true,density.result.size());
      if (shift.e0!=0.) {
        // The energy-weighted graph uses the same mixed amplitudes. Its
        // temporaries start fresh, its scalar adds to the existing den0ci.
        namespace next=v2_gen::deci_device::deci2;
        const auto& t=shift.table;
        if (t.num_steps!=next::steps || t.num_slots!=next::slots || t.num_outputs!=5) return false;
        live_.clear();
        bases_.clear();
        for (int i=t.first_ext;i<t.first_temp;++i) {
          const std::string name=t.tensor_names[i];
          const int j=name=="t2" ? 0 : 1;
          if ((j && name!="l2") || density.inputs[j].base!=shift.slot_bases[i]) return false;
          bases_[i]=j ? int(density.inputs[0].count) : 0;
        }
        append(shift,graph,next::ops,true);
      }
      const int products=batch_.products.size();
      const size_t shifted=batch_.input_words-density.input_words;
      batch_.scratch_words=std::max(batch_.scratch_words,density.scratch_words);
      if (batch_.input_words+batch_.scratch_words>INT_MAX ||
          batch_.result.size()+density.result.size()>INT_MAX) return false;
      const int tiles=batch_.tiles.size(), offset=batch_.result.size();
      batch_.tiles.insert(batch_.tiles.end(),density.tiles.begin(),density.tiles.end());
      // Rebase device-only operands after appending the Fock matrix.
      for (size_t i=tiles;i<batch_.tiles.size();++i)
        for (auto& src:batch_.tiles[i].src)
          if (size_t(src.start)>=density.input_words) src.start+=shifted;
      int forwarded=0;
      for (int i=0;i<int(density.products.size());++i) {
        auto p=density.products[i];
        const auto link=links.find(i);
        if (link!=links.end() && sources_.count(link->second.source)) {
          if (p.accumulate || p.scratch_offset>=0 || p.transform || p.extent[0])
            throw std::logic_error("deci shared density target");
          relay(st,graph,link->second,p,offset+p.offset,true);
          ++forwarded;
          continue;
        }
        p.a.start+=tiles;
        p.b.start+=tiles;
        if (p.scratch_offset<0) p.offset+=offset;
        batch_.products.push_back(p);
      }
      std::stable_sort(graph.relays.begin(),graph.relays.end(),
                       [](const auto& a,const auto& b){return a.after<b.after;});
      batch_.result.resize(offset+density.result.size());
      batch_.run(*st.eig,smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib),mix);
      if (graph.next!=graph.projections.size() || graph.relayed!=graph.relays.size())
        throw std::logic_error("deci graph incomplete");
      std::array<std::vector<double>,5> saved;
      for (int i=0;i<5;++i)
        saved[i].assign(batch_.result.begin()+graph.offsets[i],batch_.result.begin()+graph.offsets[i+1]);
      std::copy(batch_.result.begin()+offset,batch_.result.end(),density.result.begin());
      result.swap(saved);
      density.peak=batch_.peak;
      density.reused_words=batch_.reused_words;
      if (cfg.caspt2_iter_profile)
        std::printf("CASPT2_GPU_DECI products=%d tiles=%d bytes=%zu input=%zu output=%zu graph=1 joined=%d projections=%zu scratch=%zu logical=%zu shared=%zu relays=%zu density_relays=%d panel_saved=%zu flops_saved=%.0f\n",
            products,tiles,batch_.peak,(density.products.empty() ? batch_.input_words : shifted)*8,
            size_t(offset)*8,int(!density.products.empty()),graph.next,batch_.scratch_words*8,
            allocated_*8,density.products.empty() ? size_t(0) : (density.inputs[0].count+density.inputs[1].count)*8,graph.relayed,
            forwarded,saved_words_*8,saved_flops_);
      return true;
    } catch (const std::exception& e) {
      if (cfg.caspt2_iter_profile) std::printf("CASPT2_GPU_GRAPH joined=0 fallback=%s\n",e.what());
      return false;
    }
  }

  bool prepare(ExecState& st) {
    if (!st.eig || !st.diagonal || st.has_weight) return false;
    if (st.reset && st.pindex[1]->nblock()==1) {
      DeciSchedule full;
      if (full.execute_graph(st)) return true;
    }
    prepare_external(st);
    return false;
  }

  void prepare_external(const ExecState& st) {
    const auto& cfg=smith_opt::active_config();
    try {
      const size_t pairs=size_t(st.pindex[0]->size())*st.pindex[2]->size();
      if (pairs<512) return;
      for (int i=0;i<st.table.num_steps;++i) plan(st,i);
      if (results_.empty()) return;
      batch_.run(*st.eig,smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib));
      if (cfg.caspt2_iter_profile)
        std::printf("CASPT2_GPU_DECI products=%zu tiles=%zu bytes=%zu input=%zu output=%zu\n",
            results_.size(),batch_.tiles.size(),batch_.peak,batch_.input_words*8,batch_.result.size()*8);
    } catch (const std::exception& e) {
      results_.clear();
      if (cfg.caspt2_iter_profile) std::printf("CASPT2_GPU_DECI products=0 fallback=%s\n",e.what());
    }
  }

  bool apply(ExecState& st, int i) const {
    auto it=results_.find(i);
    if (it==results_.end()) return false;
    const Entry& entry=it->second;
    const double* value=batch_.result.data()+entry.offset;
    // Check mode keeps the independently evaluated host result in the
    // graph and compares all blocks, including any incoming accumulation.
    const bool verify=smith_opt::active_config().gpu_verify;
    std::vector<double> expected;
    if (entry.scalar) {
      if (verify) expected.push_back(st.scalar_vals[entry.target]+entry.alpha*value[0]);
      else st.add_rank0_delta(entry.target,entry.alpha*value[0]);
    } else {
      const auto& x=*st.pindex[entry.spaces[0]];
      const auto& y=*st.pindex[entry.spaces[1]];
      double* base=const_cast<double*>(st.slot_bases[entry.target]);
      if (verify) {
        expected.assign(base,base+st.slots[entry.target]->storage_window().localsize());
        base=expected.data();
      }
      for (const auto& j : y) for (const auto& k : x) {
        const Index blk[]={k,j};
        double* dst=locate_block_mut(st.slots[entry.target].get(),base,2,blk);
        for (size_t b=0;b<j.size();++b)
          for (size_t a=0;a<k.size();++a)
            dst[a+k.size()*b]+=entry.alpha*value[k.offset()-x.front().offset()+a+
                x.size()*(j.offset()-y.front().offset()+b)];
      }
    }
    if (verify) {
      execute_step_ref(st,st.table.steps[i]);
      const double* reference=st.slot_bases[entry.target];
      double err=0., scale=0.;
      for (size_t j=0;j<expected.size();++j) {
        err=std::hypot(err,expected[j]-reference[j]);
        scale=std::hypot(scale,reference[j]);
      }
      const bool failed=!(err<=1.e-12*std::max(1.,scale));
      std::printf("CASPT2_GPU_DECI_CHECK step=%d error=%.6e scale=%.6e failed=%d\n",i,err,scale,int(failed));
    }
    return true;
  }
};

} } }

// SPDX-License-Identifier: GPL-3.0-or-later
// Second lowering pass over the generated, typed V2 plan. Use the same
// descriptors as the host interpreter, without parsing C++ initializer text.
#define SMITH_V2_MOCK_TENSOR
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deciq.h>
#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_deci2q.h>
#include <iostream>
#include <numeric>
#include <iomanip>

namespace {
using namespace bagel::SMITH::v2_rt;
using namespace std;

void require(bool ok) {
  if (!ok) throw logic_error("unsupported SMITH derivative graph");
}

// A monomial in two amplitude tensors. Number the free indices in output
// order. The K indices are dummy variables, renumbered independently for
// every monomial, so moving a spin exchange between operands is legal.
using Axes=array<int,4>;
struct Factor {
  bool lambda;
  Axes index;
  double scale;
};
struct Expression {
  vector<int> out, k;
  vector<Factor> a,b;
  double scale=1.;
  int energy=0;

  using Key=array<int,8>;
  using Terms=map<Key,double>;
  Terms canonical(const vector<int>& axes) const {
    Terms result;
    for (const auto& x:a) for (const auto& y:b) {
      if (x.lambda==y.lambda) return {};
      Key key;
      map<int,int> sums;
      for (const Factor* term:{x.lambda ? &y : &x,x.lambda ? &x : &y})
        for (int i=0;i<4;++i) {
          const int id=term->index[i];
          // Include the orbital space even if two extents happen to agree.
          key[4*term->lambda+i]=id>=0 ? 16*out.at(id)+axes.at(id)
              : 16*k.at(-1-id)+8+sums.emplace(id,int(sums.size())).first->second;
        }
      result[key]+=scale*x.scale*y.scale;
    }
    return result;
  }

  bool product(const PlanTable& t,const GemmSpec& g) {
    if (g.n_keigs || g.opA.rank!=4 || g.opB.rank!=4) return false;
    out.assign(g.out_spaces,g.out_spaces+g.out_rank);
    k.assign(g.k_spaces,g.k_spaces+g.k_rank);
    auto coefficient=[&](const WeightExpr& w,double& value) {
      const auto& item=w.terms[0];
      if (w.n_terms!=1 || (item.n_atoms && (item.n_atoms!=1 || item.atoms[0].kind!=0))) return false;
      energy+=item.n_atoms;
      value=item.coeff;
      return value!=0.;
    };
    auto factors=[&](const OperandViewDesc& op,const int* labels,vector<Factor>& terms) {
      if (op.is_linear_comb && op.n_terms!=2) return false;
      for (int j=0;j<(op.is_linear_comb ? op.n_terms : 1);++j) {
        const auto* term=op.is_linear_comb ? op.terms+j : nullptr;
        const int slot=term ? term->tensor_slot : op.direct_slot;
        if (slot<t.first_ext || slot>=t.first_temp) return false;
        const string name=t.tensor_names[slot];
        if (name!="t2" && name!="l2") return false;
        Factor f{name=="l2",{},1.};
        for (int d=0;d<4;++d) f.index.at(term ? term->perm[d] : d)=labels[d];
        // A common E0 factor belongs to every summand, not merely one.
        const int before=energy;
        if (term && !coefficient(term->weight,f.scale)) return false;
        if (term && j+1<op.n_terms) {
          if (term->weight.terms[0].n_atoms!=op.terms[j+1].weight.terms[0].n_atoms) return false;
          energy=before;
        }
        terms.push_back(f);
      }
      return true;
    };
    return coefficient(g.outer_weight,scale) && factors(g.opA,g.opA_axes,a) &&
           factors(g.opB,g.opB_axes,b) && energy<=1;
  }
};

// Both the original density gather and the common-product proof use
// these descriptors. The unjoined fallback remains a direct product.
struct Panel {
  Axes space, order;
  bool lambda,spin;
};
struct Pair {
  const char* name;
  Panel a,b;
  int free;
  double scale;
  Expression expression() const {
    Expression e;
    e.scale=scale;
    auto lower=[&](const Panel& p,vector<Factor>& terms) {
      Factor x{p.lambda,{},p.spin ? 2. : 1.};
      for (int i=0;i<4;++i) {
        const int axis=p.order[i];
        x.index[axis]=i<free ? int(e.out.size()) : free-i-1;
        if (i<free) e.out.push_back(p.space[axis]);
        else if (&p==&a) e.k.push_back(p.space[axis]);
        else require(e.k[i-free]==p.space[axis]);
      }
      terms.push_back(x);
      if (p.spin) {
        const int axis=p.space[1]!=p.space[3] ? 0 : 1;
        require(p.space[axis]==p.space[axis+2]);
        swap(x.index[axis],x.index[axis+2]);
        x.scale=-1.;
        terms.push_back(x);
      }
    };
    lower(a,e.a);
    lower(b,e.b);
    return e;
  }
};

struct Common {
  map<int,Expression> sources;

  void match(ostream& os,const Expression& e) const {
    vector<int> order(e.out.size());
    iota(order.begin(),order.end(),0);
    for (const auto& item:sources) {
      const auto& ref=item.second;
      if (ref.out.size()!=e.out.size()) continue;
      const auto expected=ref.canonical(order);
      if (expected.empty()) continue;
      do {
        bool valid=true;
        for (size_t i=0;i<order.size();++i)
          valid&=e.out[i]==ref.out[order[i]];
        if (!valid) continue;
        const auto candidate=e.canonical(order);
        if (candidate.size()!=expected.size()) continue;
        const double ratio=candidate.begin()->second/expected.begin()->second;
        if (!isfinite(ratio) || !ratio) continue;
        auto scaled=expected;
        for (auto& t:scaled) t.second*=ratio;
        if (scaled!=candidate) continue;
        os<<"{"<<item.first<<","<<ratio<<","<<e.energy<<",{";
        for (int axis:order) os<<axis<<",";
        os<<"}}";
        return;
      } while (next_permutation(order.begin(),order.end()));
    }
    os<<"{}";
  }

  void density(ostream& os) const {
    const Axes cv={0,2,0,2},cx={0,2,0,1},xv={1,2,0,2},xx={1,2,1,2},xi={1,2,0,1};
    const Axes v={3,0,1,2}, c={2,0,1,3}, x={0,2,3,1}, r={3,0,2,1},
               p={0,1,2,3},q={0,2,1,3},s={0,3,2,1};
    const Pair pairs[]={
      {"a79",{cv,v,true,true},{cx,v,false,false},1,1.},
      {"a190",{cx,v,true,false},{cv,v,false,true},1,1.},
      {"a246",{cv,c,true,true},{xv,x,false,false},1,1.},
      {"a222",{xv,x,true,false},{cv,c,false,true},1,1.},
      {"i43",{cx,r,true,true},{cx,r,false,false},1,1.},
      {"i252",{xv,p,true,true},{xv,p,false,false},1,1.},
      {"i285",{xx,q,true,false},{xx,q,false,false},2,2.},
      {"i94",{xi,s,true,false},{xi,s,false,false},2,1.},
    };
    os<<"namespace pairs {\n"
         "struct Panel { int space[4], order[4]; bool lambda,spin; };\n"
         "struct Recipe { Panel a,b; int free; double alpha; Share share; };\n";
    for (const auto& pair:pairs) {
      os<<"static constexpr Recipe "<<pair.name<<"={";
      for (const auto* p:{&pair.a,&pair.b}) {
        os<<"{{";
        for (int i:p->space) os<<i<<",";
        os<<"},{";
        for (int i:p->order) os<<i<<",";
        os<<"},"<<p->lambda<<","<<p->spin<<"},";
      }
      os<<pair.free<<","<<pair.scale<<",";
      match(os,pair.expression());
      os<<"};\n";
    }
    os<<"}\n";
  }
};

// Lower streaming subgraphs from their full, algebraically equivalent V2
// steps. Keep write order within each tensor. Replay producers on first
// demand, so parallel branches do not all have to be live at once.
struct Compiler {
  const PlanTable t;
  struct Node {
    StepRef step;
    int output;
    vector<int> inputs;
  };
  vector<Node> nodes;
  map<int,vector<int>> writers;
  vector<int> order;
  set<int> visiting, done;
  map<int,int> last, linear;
  int fock=-1;
  bool shift() const { return string(t.queue_name)=="mscaspt2_deci2q"; }

  bool supported(const WeightExpr& expr, bool outer) const {
    for (int i=0;i<expr.n_terms;++i) {
      const auto& w=expr.terms[i];
      if (w.n_atoms && !(w.n_atoms==1 && (shift() ? w.atoms[0].kind==0 :
                                           (!outer && w.atoms[0].kind==1)))) return false;
    }
    return expr.n_terms>0;
  }

  void parse(StepRef s) {
    const int j=s.sub_idx;
    if (s.kind==0 || s.kind==1) return;
    if (s.kind==7) {
      const auto& chain=t.streams[j];
      for (int i=0;i<chain.fb_count;++i) parse(t.fallback_steps[chain.fb_start+i]);
      return;
    }
    Node n{s,-1,{}};
    auto read=[&](int slot) {
      require(slot>=t.first_ext && slot<t.num_slots);
      if (slot>=t.first_temp) {
        require(writers.count(slot));
        n.inputs.push_back(slot);
      }
    };
    auto term=[&](const LinearTermSpec& a) {
      require(guard_active(a.guard,true,false) && a.tensor_slot<t.first_temp);
      read(a.tensor_slot);
      require(supported(a.weight,false));
    };
    auto operand=[&](const OperandViewDesc& v) {
      require(v.rank==2 || v.rank==4);
      if (!v.is_linear_comb) read(v.direct_slot);
      else {
        require(v.n_terms>0 && v.n_terms<=2);
        for (int i=0;i<v.n_terms;++i) term(v.terms[i]);
      }
    };
    auto product=[&](const auto& g) {
      require(guard_active(g.guard,true,false) && g.n_keigs<=1 &&
              supported(g.outer_weight,true));
      operand(g.opA);
      operand(g.opB);
      n.output=g.target_slot;
    };
    switch (s.kind) {
      case 2: {
        const auto& g=t.gemms[j];
        product(g);
        require(g.out_rank==g.nM+g.nN && g.k_rank==g.nK &&
                (g.out_rank==2 || g.out_rank==4 || (g.out_rank==6 && g.c_direct)) &&
                (!g.n_keigs || !g.opA.is_linear_comb));
        break;
      }
      case 3: {
        const auto& l=t.linears[j];
        n.output=l.target_slot;
        require(l.n_terms>0 && l.n_terms<=2 && writers.count(n.output) && !linear.count(n.output));
        for (int i=0;i<l.n_terms;++i) term(l.terms[i]);
        linear[n.output]=j;
        return; // Gather these terms in the next product's operand pack.
      }
      case 4: {
        const auto& d=t.ddots[j];
        product(d);
        require(!d.is_unary_trace && d.k_rank==4 && !d.opA.is_linear_comb && !d.opB.is_linear_comb);
        break;
      }
      case 6: {
        const auto& o=t.opaques[j];
        require(guard_active(o.guard,true,false) && (o.n_inputs==1 || o.n_inputs==2) &&
                o.input_slots[0]>=t.first_temp && !linear.count(o.input_slots[0]));
        read(o.input_slots[0]);
        if (o.n_inputs==2) {
          fock=o.input_slots[1];
          require(fock>=t.first_ext && fock<t.first_temp && string(t.tensor_names[fock])=="f1");
        }
        break;
      }
      default: require(false);
    }
    if (n.output>=0) {
      require(n.output==0 || (n.output>=t.first_temp && n.output<t.num_slots));
      require(!linear.count(n.output));
      writers[n.output].push_back(int(nodes.size()));
    }
    nodes.push_back(n);
  }

  void emit(int i) {
    if (done.count(i)) return;
    require(visiting.insert(i).second);
    for (int slot:nodes[i].inputs)
      for (int producer:writers.at(slot)) {
        require(producer<i); // No partial sums may escape before the last write.
        emit(producer);
      }
    for (int slot:nodes[i].inputs) last[slot]=int(order.size());
    visiting.erase(i);
    done.insert(i);
    order.push_back(i);
  }

  // Consecutive scalar traces can share one left and two alternating
  // right gathers. The diagonal weight and the final scalar destination
  // are independent. Stop at any other consumer or layout change.
  int trace_group(size_t start) const {
    auto trace=[&](size_t i) -> const DdotSpec* {
      if (i>=order.size()) return nullptr;
      const auto& node=nodes[order[i]];
      if (node.step.kind!=4 || !node.inputs.empty()) return nullptr;
      return &t.ddots[node.step.sub_idx];
    };
    const auto* first=trace(start);
    if (!first) return 0;
    int n=0;
    // Bound the number of simultaneous FP64 accumulators per thread.
    for (;n<6;++n) {
      const auto* d=trace(start+n);
      if (!d || d->opA.direct_slot!=first->opA.direct_slot || d->opB.direct_slot!=first->opB.direct_slot ||
          !equal(d->k_spaces,d->k_spaces+4,first->k_spaces) ||
          !equal(d->opA_perm_to_k,d->opA_perm_to_k+4,first->opA_perm_to_k) ||
          !equal(d->opB_perm_to_k,d->opB_perm_to_k+4,trace(start+n%2)->opB_perm_to_k)) break;
      if (d->n_keigs) require(d->k_eigs[0].k_idx>=0 && d->k_eigs[0].k_idx<4);
    }
    return n-n%2;
  }

  void run(ostream& os,Common& common) {
    require(t.num_outputs==5 && t.diag_fock);
    for (int i=0;i<t.num_steps;++i) parse(t.steps[i]);
    for (int i=0;i<int(nodes.size());++i) if (nodes[i].output<=0) emit(i);
    require(order.size()==nodes.size() && (shift() ? fock<0 : fock>=0));
    const string name=shift() ? "deci2" : "deci";
    os<<"namespace "<<name<<" {\n"
         "static constexpr int steps="<<t.num_steps<<", slots="<<t.num_slots<<", fock="<<fock<<";\n"
         "static constexpr Op ops[]={\n";
    set<int> ready;
    size_t next=0;
    for (size_t i=0;i<order.size();++i) {
      const auto& n=nodes[order[i]];
      const int count=i<next ? 0 : trace_group(i);
      if (count) next=i+count;
      const int s=n.output;
      const auto& r=n.step;
      const char* name=r.kind==6 ? "project" : r.kind==2 ? "gemm" : "dot";
      const int use=s>0 ? last.at(s) : -1;
      const int fold=linear.count(s) ? linear.at(s) : -1;
      os<<"  {"<<name<<","<<r.sub_idx<<","<<s<<","<<use<<","<<fold<<","
        <<(ready.insert(s).second || s<0 ? "false" : "true");
      Expression e;
      const bool pair=r.kind==2 && writers.at(s).size()==1 && !linear.count(s) &&
                      e.product(t,t.gemms[r.sub_idx]);
      if (pair && !shift() && !e.energy) common.sources.emplace(r.sub_idx,e);
      const bool share=pair && shift() && use==int(i+1) && nodes[order[use]].step.kind==6;
      if (count || share) os<<","<<count;
      if (share) {
        os<<",";
        common.match(os,e);
      }
      os<<"},\n";
    }
    os<<"};\n}\n";
  }
  explicit Compiler(PlanTable table):t(table) {}
};
}

int main() {
  using namespace bagel::SMITH::v2_gen;
  Common common;
  std::cout<<std::setprecision(17)<<"// Generated by tools/sequant_pass/v2/compile_deci.cc from V2 diagonal plans.\n"
             "#pragma once\nnamespace bagel { namespace SMITH { namespace v2_gen { namespace deci_device {\n"
             "enum Kind { gemm, dot, project };\n"
             "struct Share { int source=-1; double scale=0; int energy=0; int axis[6]{}; };\n"
             "struct Op { Kind kind; int index, target, last_use, linear; bool add; int traces=0; Share share{}; };\n";
  Compiler(mscaspt2_deciq_diag::table()).run(std::cout,common);
  Compiler(mscaspt2_deci2q_diag::table()).run(std::cout,common);
  common.density(std::cout);
  std::cout<<"} } } }\n";
}

// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <src/smith/caspt2/orthogonal_residual.h>

#ifdef BAGEL_CUDA
#include <iostream>
#include <src/smith/caspt2/resident_layout.h>
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/msmr.h>
#include <src/smith/smith_opt_config.h>
#endif
namespace bagel { namespace SMITH { namespace CASPT2 {

// Joint, real XMS energy action in the original 7 + nstates layout.
// Y = shalf and Z = Y S have the same joint row ordering. Taking their
// columns for reference I sums over *all* transition densities on the
// other side. No iteration visits a pair of reference states.
class MsmrResidual {
  using Context = OrthogonalResidualContext;
  using Vector = std::vector<double>;
  using MT = MultiTensor_<double>;
  struct Slice {
    Context op;
    const double* z_xxh=nullptr;
    const double* z_xhh=nullptr;
  };
  std::shared_ptr<const DenominatorView> view_;
  std::vector<Slice> slices_;

#ifdef BAGEL_CUDA
  std::unique_ptr<gpu::a1::Joint> device_;
  gpu::a1::Joint::Equation original_{};
  bool gpu_disabled_ = false;
  void setup(const MT& input, const ResidentLayout& plan) {
    if (device_) return;
    const auto& op=slices_.front().op;
    gpu::a1::Layout tiles;
    std::vector<gpu::a1::AibjTile> ext;
    if (op.nc_) {
      if (!plan.device_plan(tiles)) throw std::runtime_error("msmr_layout");
      ext=ResidentLayout::aibj_tiles(op,*input.at(7));
      if (ext.empty()) throw std::runtime_error("msmr_external");
    } else {
      // The compact two-sector layout omits every scalar placeholder.
      if (plan.rows()>INT_MAX) throw std::runtime_error("msmr_size");
      size_t offset=0;
      for (int s : {0,5}) {
        const int r=int(op.rdim_[s]), v=int(op.nv_), n=s ? 1 : v;
        tiles[s].words=size_t(r)*v*n;
        tiles[s].tiles.push_back({0,int(offset),r,r,v,n,1});
        offset+=tiles[s].words;
      }
      if (offset!=plan.rows()) throw std::runtime_error("msmr_pair_layout");
    }
    std::vector<gpu::a1::Joint::Slice> parts;
    for (size_t i=0; i<slices_.size(); ++i) {
      const auto& s=slices_[i];
      parts.push_back({ResidentLayout::factors(s.op),s.z_xxh,s.z_xhh,view_->e0(i)});
    }
    const auto limit=smith_opt::mib_to_bytes_clamped(smith_opt::active_config().gpu_device_mib);
    device_.reset(new gpu::a1::Joint(ResidentLayout::dimensions(op),parts,tiles,ext,original_,limit));
    std::cout<<"MSMR_GPU stage=action backend=fp64 bytes="<<device_->bytes()<<std::endl;
  }
  bool device_action(int target, MT& x, MT& y, MT& active) {
    if (gpu_disabled_ || !gpu_available()) return false;
    try {
      if (!device_) {
        setup(x,ResidentLayout(slices_.front().op,*view_,active));
      }
      std::vector<const double*> inputs;
      std::vector<double*> outputs;
      for (size_t i=0; i<x.nref(); ++i) {
        inputs.push_back(x.at(i)->storage_window().local_data());
        outputs.push_back(const_cast<double*>(y.at(i)->storage_window().local_data()));
      }
      device_->apply(target,inputs,outputs);
      return true;
    } catch (const std::exception& e) {
      std::cout<<"MSMR_GPU stage=action fallback=cpu reason="<<e.what()<<std::endl;
      device_.reset();
      gpu_disabled_=true;
      return false;
    }
  }
#endif

  // Accumulate Y(mu,r) Z(nu,r,u) or Y(mu,r) Z(nu,u,r).
  static void edge(Vector& k, size_t a, size_t rows, size_t cols,
                   const double* y, const double* z, double scale, bool transpose,
                   size_t channels = 1, size_t channel = 0) {
    const size_t stride = channels * a * rows;
    if (k.empty()) k.assign(stride * cols, 0.);
    for (size_t u = 0; u != a; ++u)
      Context::call_dgemm("N", "T", rows, cols, a, scale, y, rows,
          z + cols * (transpose ? u : a*u), cols * (transpose ? a : 1),
          1., k.data() + rows * (u + a*channel), stride);
  }

  bool factors(const Denom_MSMR<double>& d, size_t ref, int electrons) {
    auto& part = slices_[ref];
    Context& op = part.op;
    Context& joint = slices_.front().op;
    const size_t a = op.na_, a2 = a*a, ns = slices_.size();
    const size_t xx = op.rdim_[0], x = op.rdim_[1], h = op.rdim_[2], hh = op.rdim_[3];
    const size_t xh = op.rdim_[4], xxh = op.rdim_[5], xhh = op.rdim_[6];
    const char* tags[] = {"xx", "x", "h", "hh", "xh", "xxh", "xhh"};
    const size_t widths[] = {a2, a, a, a2, 2*a2, a2*a, a2*a};
    const double* y[7];
    const double* z[7];
    for (int s = 0; s != 7; ++s) {
      if (!op.nc_ && s!=0 && s!=5) continue;
      const MatView left = d.shalf(tags[s], ref);
      const MatView right = d.projected_metric(tags[s], ref);
      const size_t rows = ns * widths[s];
      if (!left.contiguous() || !right.contiguous() || op.rdim_[s] != rows ||
          left.ndim() != rows || left.mdim() != widths[s] ||
          right.ndim() != rows || right.mdim() != widths[s]) return false;
      y[s] = left.data();
      z[s] = right.data();
#ifdef BAGEL_CUDA
      if (!ref) {
        const std::string tag=tags[s];
        original_[s]={d.joint_block(tag),d.joint_block("raw_s_"+tag),d.joint_block("raw_w_"+tag)};
      }
#endif
    }
    // Only the pair factors are copied. The two cubic Z slices borrow
    // the denominator's storage for the lifetime of the solve.
    op.Y_xx_.assign(y[0], y[0] + xx*a2);
    part.z_xxh = z[5];
    if (!op.nc_) return true;
    op.Y_hh_.assign(y[3], y[3] + hh*a2);
    op.Y_xh_.assign(y[4], y[4] + xh*2*a2);
    part.z_xhh = z[6];

    // Group 1 is resolved by I. Tracing the first XH spin channel
    // contracts the active number operator, giving N (2Y_0 - Y_1) gamma.
    op.M_cx_arbi_.resize(op.nc_ * x);
    op.M_xa_airj_.resize(op.nv_ * h);
    Context::call_dgemm("N","T",op.nc_,x,a,1.,op.F_cx_.data(),op.nc_,z[1],x,0.,op.M_cx_arbi_.data(),op.nc_);
    Context::call_dgemm("T","T",op.nv_,h,a,1.,op.F_xa_.data(),a,z[2],h,0.,op.M_xa_airj_.data(),op.nv_);
    op.v_airs_aibj_.assign(xh, 0.);
    for (size_t r = 0; r != a; ++r)
      for (size_t nu = 0; nu != xh; ++nu)
        op.v_airs_aibj_[nu] += z[4][nu + xh*(r+a*r)] / electrons;

    // Groups 2-5 are independent of the external reference after this
    // sum. The first slice applies their forward and transpose products.
    const double root2 = std::sqrt(2.);
    edge(joint.K_arbs_arbi_,a,x,xx,y[1],z[0],-root2,false);
    edge(joint.K_arbs_arbi_sw_,a,x,xx,y[1],z[0],-root2,true);
    edge(joint.K_risj_airj_,a,h,hh,y[2],z[3],root2,true);
    edge(joint.K_risj_airj_sw_,a,h,hh,y[2],z[3],root2,false);
    for (size_t spin = 0; spin != 2; ++spin) {
      const double* zz = z[4] + xh*a2*spin;
      edge(joint.K_airs_arbi_,a,x,xh,y[1],zz,1.,false,2,spin);
      edge(joint.K_airs_airj_,a,h,xh,y[2],zz,-1.,true,2,spin);
      // The two hole couplings are -Z(u,r) + delta(u,r) (2,-1) v.
      Context::call_dgemm("N","T",h*a,xh,1,spin ? -1. : 2.,y[2],h*a,op.v_airs_aibj_.data(),xh,
                         1.,joint.K_airs_airj_.data() + h*a*spin,2*h*a);
    }

    // Groups 6 and 7. The traces of the triple metrics give the two
    // lower-rank terms exactly by the active particle-number identities.
    op.P_airs_tr_.resize(a2*xh);
    for (size_t nu = 0; nu != xh; ++nu)
      for (size_t i = 0; i != a2; ++i)
        op.P_airs_tr_[i+a2*nu] = 2.*y[4][nu+xh*(a2+i)] - y[4][nu+xh*i];
    op.W_tr_xxh_.assign(xxh*a, 0.);
    op.W_tr_xhh_risj_.assign(xhh*a, 0.);
    for (size_t k = 0; k != a; ++k)
      for (size_t r = 0; r != a; ++r) {
        for (size_t mu = 0; mu != xxh; ++mu)
          op.W_tr_xxh_[mu+xxh*k] += z[5][mu + xxh*(k+a*(r+a*r))] / (electrons-1);
        for (size_t mu = 0; mu != xhh; ++mu)
          op.W_tr_xhh_risj_[mu+xhh*k] -= z[6][mu + xhh*(r+a*(r+a*k))] / electrons;
      }
    if (!ref) {
      joint.W_arbi_arst_.assign(xxh*x, 0.);
      joint.W_airj_rist_.assign(xhh*h, 0.);
    }
    Context::call_dgemm("N","T",xxh,x,a,1.,op.W_tr_xxh_.data(),xxh,y[1],x,1.,joint.W_arbi_arst_.data(),xxh);
    Context::call_dgemm("N","T",xhh,h,a,-1.,op.W_tr_xhh_risj_.data(),xhh,y[2],h,1.,joint.W_airj_rist_.data(),xhh);
    return true;
  }

 public:
  // One initialization for sequential targets with the same XMS basis.
  // The caller owns denom and must keep it alive until the final action.
  bool init(const Tensor_<double>& f1, const Denom<double>& denom,
            const Orthogonal_Basis& basis, const IndexRange& closed,
            const IndexRange& active, const IndexRange& virt, int electrons, double shift2) {
#ifdef BAGEL_CUDA
    device_.reset();
    gpu_disabled_=false;
#endif
    view_.reset();
    slices_.clear();
    const auto d = dynamic_cast<const Denom_MSMR<double>*>(&denom);
    if (!d || !d->has_projected_metric() || mpi__->size()!=1 ||
        electrons<2 || !(shift2>0.) || !std::isfinite(shift2) ||
        !active.size() || !virt.size()) return false;
    if (!closed.size()) {
#ifdef BAGEL_CUDA
      if (!gpu::Caspt2Device::residual() || smith_opt::active_config().gpu_verify ||
          smith_opt::active_config().orth_residual=="check") return false;
#else
      return false;
#endif
    }
    const auto dv = basis.denom_view();
    if (!dv || dv->nstates()<2) return false;
    slices_.resize(dv->nstates());
    for (int ref = 0; ref != dv->nstates(); ++ref) {
      auto& op = slices_[ref].op;
      if (!op.init_layout(ref,f1,*dv,closed,active,virt,0.,shift2,1.e-11,0.,true) ||
          !factors(*d,ref,electrons)) {
        slices_.clear();
        return false;
      }
      op.ready_ = true;
    }
    view_ = dv;
#ifdef BAGEL_CUDA
    if (gpu::Caspt2Device::residual() && smith_opt::active_config().gpu_verify)
      std::cout << "MSMR_GPU fallback=cpu reason=verify" << std::endl;
#endif
    return true;
  }

  // The normal CPU verification route stays independent of the device
  // implementation. check_msmr --gpu compares both actions explicitly.
  bool gpu_available() const {
#ifdef BAGEL_CUDA
    return view_ && gpu::Caspt2Device::residual() && !smith_opt::active_config().gpu_verify;
#else
    return false;
#endif
  }

  bool gpu_action_active() const {
#ifdef BAGEL_CUDA
    return gpu_available() && bool(device_);
#else
    return false;
#endif
  }

#ifdef BAGEL_CUDA
 private:
  bool transform(Orthogonal_Basis& ob, const IndexRange& active, int target,
                 const MT& raw, bool expand) {
    if (!gpu_available() || !slices_.front().op.nc_ || raw.nref()!=slices_.size() ||
        target<0 || target>=view_->nstates() || !ob.data(target)) return false;
    try {
      const auto& op=slices_.front().op;
      auto& orth=*ob.data(target);
      if (orth.nref()!=raw.nref()+7) return false;
      MT first(7);
      for (size_t s=0; s<orth.nref(); ++s) {
        if (!orth.at(s) || !orth.at(s)->allocated() ||
            !orth.at(s)->storage_window().is_local_storage()) return false;
        if (s<7) first.at(s)=orth.at(s);
        else if (s>7 && (orth.at(s)->indexrange()!=orth.at(7)->indexrange() ||
                 orth.at(s)->size_alloc()!=orth.at(7)->size_alloc())) return false;
      }
      ResidentLayout plan(op,*view_,first);
      gpu::a1::Layout tiles;
      if (!plan.device_plan(tiles)) return false;
      const auto ext=ResidentLayout::aibj_tiles(op,*orth.at(7));
      if (ext.empty()) return false;
      std::vector<gpu::a1::SourcePlan> maps;
      std::vector<const double*> input,den;
      std::vector<double*> output;
      for (size_t i=0; i<raw.nref(); ++i) {
        if (!raw.at(i) || !raw.at(i)->allocated()) return false;
        maps.push_back(ResidentLayout::lambda_plan(ob,target,active,*raw.at(i),ob.closed(),
                                                  ob.virt(),expand,int(i),int(raw.nref())));
        auto src=raw.at(i)->storage_window().local_data();
        if (expand) output.push_back(const_cast<double*>(src));
        else input.push_back(src);
      }
      const auto weights=expand ? ob.denom(target) : nullptr;
      if (expand && (!weights || weights->nref()!=orth.nref())) return false;
      for (size_t i=0;i<orth.nref();++i) {
        const auto& t=orth.at(i);
        auto src=t->storage_window().local_data();
        if (expand) {
          input.push_back(src);
          if (!weights->at(i) || weights->at(i)->indexrange()!=t->indexrange()) return false;
          const auto& d=weights->at(i)->storage_window();
          if (!d.is_local_storage() || d.localsize()!=t->storage_window().localsize()) return false;
          den.push_back(d.local_data());
        } else output.push_back(const_cast<double*>(src));
      }
      const auto limit=smith_opt::mib_to_bytes_clamped(smith_opt::active_config().gpu_device_mib);
      const size_t live=device_ ? device_->bytes() : 0;
      if (limit && limit<=live) throw std::runtime_error("msmr_transform_budget");
      const auto bytes=gpu::a1::joint_transform(ResidentLayout::dimensions(op),tiles,ext,maps,
                                                input,output,den,limit ? limit-live : 0);
      std::cout << "MSMR_GPU stage=" << (expand ? "expand" : "project")
                << " backend=fp64 state=" << target << " bytes=" << bytes << std::endl;
      return true;
    } catch (const std::exception& e) {
      std::cout << "MSMR_GPU stage=" << (expand ? "expand" : "project")
                << " fallback=cpu state=" << target << " reason=" << e.what() << std::endl;
      return false;
    }
  }
 public:
  // All output blocks must exist. A false return requires a complete
  // CPU overwrite. The input is unchanged, including on a CUDA error.
  bool project(Orthogonal_Basis& ob, const IndexRange& active, int target,const MT& raw) {
    if (!transform(ob,active,target,raw,false)) return false;
    auto& out=*ob.data(target);
    for (size_t i=0;i<out.nref();++i) out.fac(i)=0.;
    return true;
  }
  // The caller supplies one ordinary amplitude tensor per reference.
  // Multiply by the original denominators, without scaling ob.data().
  bool expand(Orthogonal_Basis& ob, const IndexRange& active, int target,MT& raw) {
    if (!transform(ob,active,target,raw,true)) return false;
    for (size_t i=0;i<raw.nref();++i) raw.fac(i)=0.;
    return true;
  }

  // A rejected solve leaves the source intact and zeros all trial data.
  // A solve with run.full<0 still needs the host ordered-pair evaluation.
  bool solve(int target,MT& rhs,MT& trial,int maxiter,double scale,double threshold,
             gpu::a1::Joint::Run& run) {
    if (gpu_disabled_ || !gpu_available() || target<0 || target>=view_->nstates() ||
        &rhs==&trial || rhs.nref()!=7+slices_.size() || rhs.nref()!=trial.nref()) return false;
    const auto& op=slices_.front().op;
    MT active(op.nc_ ? 7 : 8), out(active.nref());
    std::vector<const double*> inputs;
    std::vector<double*> outputs;
    for (size_t s=0; s<rhs.nref(); ++s) {
      if (rhs.fac(s)!=0. || !rhs.at(s) || !trial.at(s) || !rhs.at(s)->allocated() ||
          !trial.at(s)->allocated() || rhs.at(s)==trial.at(s) ||
          rhs.at(s)->indexrange()!=trial.at(s)->indexrange()) return false;
      const auto& a=rhs.at(s)->storage_window();
      const auto& b=trial.at(s)->storage_window();
      if (!a.initialized() || !b.initialized() || !a.is_local_storage() || !b.is_local_storage() ||
          a.localsize()!=view_->sector(target,std::min<size_t>(s,7)).total_size ||
          a.localsize()!=b.localsize()) return false;
      if (s>=7 && rhs.at(s)->indexrange()!=rhs.at(7)->indexrange()) return false;
      if (!op.nc_ && s!=0 && s!=5 && (a.localsize()!=1 || *a.local_data()!=0.)) return false;
      if (s<active.nref()) {
        active.at(s)=rhs.at(s);
        out.at(s)=trial.at(s);
      }
      inputs.push_back(a.local_data());
      outputs.push_back(const_cast<double*>(b.local_data()));
    }
    try {
      ResidentLayout plan(op,*view_,active);
      setup(rhs,plan);
      Vector packed,solution;
      if (!op.nc_) {
        packed.resize(plan.rows());
        solution.resize(plan.rows());
        plan.pack(active,packed.data());
        const size_t second=op.rdim_[0]*op.nv_*op.nv_;
        inputs[0]=packed.data(); inputs[5]=packed.data()+second;
        outputs[0]=solution.data(); outputs[5]=solution.data()+second;
      }
      run=device_->solve(target,inputs,outputs,maxiter,scale,threshold);
      if (!op.nc_) {
        trial.zero();
        plan.unpack(solution.data(),out);
      }
      for (size_t s=0;s<trial.nref();++s) trial.fac(s)=0.;
      return true;
    } catch (const std::exception& e) {
      std::cout<<"MSMR_GPU stage=solve fallback=host state="<<target<<" reason="<<e.what()<<std::endl;
      device_.reset();
      gpu_disabled_=true;
      trial.zero();
      return false;
    }
  }
#else
  bool project(Orthogonal_Basis&, const IndexRange&, int, const MT&) { return false; }
  bool expand(Orthogonal_Basis&, const IndexRange&, int, MT&) { return false; }
#endif

  // Overwrite the whole image, including every external reference. A
  // rejected layout leaves both vectors untouched for the V2 fallback.
  // A device failure retries on the CPU after the single normalization.
  bool apply(int target, MT& x, MT& y, double inv_norm = 1.) {
    if (!view_ || !slices_.front().op.nc_ || target<0 || target>=view_->nstates() || &x==&y ||
        !std::isfinite(inv_norm) || x.nref()!=7+slices_.size() || x.nref()!=y.nref()) return false;
    for (size_t s = 0; s != x.nref(); ++s) {
      if (x.fac(s)!=0. || !x.at(s) || !y.at(s) || !x.at(s)->allocated() || !y.at(s)->allocated() ||
          x.at(s)==y.at(s) || x.at(s)->indexrange()!=y.at(s)->indexrange()) return false;
      const auto n = view_->sector(target,std::min<size_t>(s,7)).total_size;
      for (auto tensor : {x.at(s),y.at(s)}) {
        const auto& win = tensor->storage_window();
        if (!win.initialized() || !win.is_local_storage() || win.localsize()!=n) return false;
      }
    }
    MT in(8), out(8);
    for (int s = 0; s != 7; ++s) {
      in.at(s) = x.at(s);
      out.at(s) = y.at(s);
    }
    if (inv_norm != 1.) x.scale(inv_norm);
    for (size_t s = 0; s != y.nref(); ++s) y.fac(s) = 0.;
#ifdef BAGEL_CUDA
    if (device_action(target,x,y,in)) return true;
#endif
    for (size_t ref = 0; ref != slices_.size(); ++ref) {
      auto& part = slices_[ref];
      auto& op = part.op;
      op.e0_ = view_->e0(target);
      in.at(7) = x.at(7+ref);
      out.at(7) = y.at(7+ref);
      const double delta = view_->e0(ref) - op.e0_;
      // Reuse a single workspace. No 7-sector temporary image is needed.
      if (ref) std::swap(op.ws_, slices_.front().op.ws_);
      op.apply_slice(in,out,false,1.,ref!=0,delta,part.z_xxh,part.z_xhh);
      if (ref) std::swap(op.ws_, slices_.front().op.ws_);
    }
    return true;
  }
};

} } }

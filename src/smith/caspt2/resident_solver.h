// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/residual.h>
#include <src/smith/caspt2/resident_layout.h>
#include <src/smith/caspt2/subspace_products.h>
#include <climits>
#include <iomanip>

namespace bagel { namespace SMITH { namespace CASPT2 {

// A state is committed only after convergence and both final downloads.
// On failure the ordinary solver still owns its original, untouched RHS.
class ResidentSolver {
  using Context = OrthogonalResidualContext;
  using Basis = std::list<std::shared_ptr<const MultiTensor>>;

  struct Audit {
    size_t checked=0, failed=0, absolute=0;
    double worst=0.;
    void compare(const double* a, const double* b, size_t n, int stride=1) {
      double aa=0., bb=0., dd=0.;
      for (size_t k=0;k<n*stride;k+=stride) {
        aa+=a[k]*a[k];
        bb+=b[k]*b[k];
        dd+=(a[k]-b[k])*(a[k]-b[k]);
      }
      const double err=std::sqrt(dd), rel=1.e-12*std::sqrt(std::max(aa,bb));
      ++checked;
      worst=std::max(worst,err);
      if (!std::isfinite(aa+bb+dd) || err>std::max(1.e-12,rel)) ++failed;
      else if (err>rel) ++absolute;
    }
    void compare(const MultiTensor& ref, const MultiTensor& result) {
      for (int s=0;s<7;++s) {
        auto& a=ref.at(s)->storage_window();
        auto& b=result.at(s)->storage_window();
        compare(a.local_data(),b.local_data(),a.localsize());
      }
    }
    void report(std::ostream& out) const {
      out << " checked=" << checked << " failed=" << failed << " abs_fallback=" << absolute
          << " max_abs=" << std::scientific << worst << '\n';
    }
  };

  static gpu::a1::Dimensions dimensions(const Context& a) {
    auto dim=[](size_t n) {
      if (!n || n>INT_MAX) throw std::runtime_error("unsupported_dimensions");
      return int(n);
    };
    const auto& r=a.rdim_;
    return {dim(a.nc_),dim(a.na_),dim(a.nv_),dim(r[1]),dim(r[2]),dim(r[0]),dim(r[3]),
            dim(r[4]),dim(r[5]),dim(r[6]),a.e0_,a.e0loc_,a.shift2_};
  }

  static gpu::a1::Host factors(const Context& a) {
    const auto& p=a.phi_ret_;
    return {&a.eig_c_,&a.eig_v_,&a.F_cx_,&a.F_ca_,&a.F_xa_,
            &a.M_cx_arbi_,&a.M_xa_airj_,&a.v_airs_aibj_,
            &a.K_arbs_arbi_,&a.K_arbs_arbi_sw_,&a.K_risj_airj_,&a.K_risj_airj_sw_,
            &a.K_airs_arbi_,&a.K_airs_airj_,&a.Y_xx_,&a.Y_hh_,&a.Y_xh_,&a.Z_xxh_,&a.Z_xhh_,
            &a.W_tr_xxh_,&a.W_arbi_arst_,&a.W_tr_xhh_risj_,&a.W_airj_rist_,
            {&p[0],&p[1],&p[2],&p[3],&p[4],&p[5],&p[6]}};
  }

  static std::vector<gpu::a1::AibjTile> aibj_tiles(const Context& a,const Tensor& source) {
    const auto& w=source.storage_window();
    const auto& c=a.ax_c_;
    const auto& v=a.ax_v_;
    const auto& map=a.tmap_[DenominatorView::SEC_AIBJ];
    const size_t cv=c.total*v.total;
    if (!cv || cv>INT_MAX/cv || !w.is_local_storage() || w.localsize()!=cv*cv ||
        map.rank!=4 || map.nb[0]!=c.nblk || map.nb[1]!=v.nblk ||
        map.nb[2]!=c.nblk || map.nb[3]!=v.nblk) return {};
    std::vector<gpu::a1::AibjTile> tiles;
    const auto& ranges=source.indexrange();
    if (ranges.size()!=4) return {};
    size_t covered=0;
    for (size_t b=0;b<v.nblk;++b)
      for (size_t j=0;j<c.nblk;++j)
        for (size_t u=0;u<v.nblk;++u)
          for (size_t i=0;i<c.nblk;++i) {
            const size_t off=map.off4(i,u,j,b);
            const size_t pos=c.off[i]+c.total*(v.off[u]+v.total*(c.off[j]+c.total*v.off[b]));
            const size_t len=c.sz[i]*v.sz[u]*c.sz[j]*v.sz[b];
            const std::vector<size_t> keys={ranges[0].range().at(i).key(),ranges[1].range().at(u).key(),
                                            ranges[2].range().at(j).key(),ranges[3].range().at(b).key()};
            if (!len || off>cv*cv || len>cv*cv-off ||
                w.locate(generate_hash_key(keys))!=std::make_tuple(size_t(0),off,len)) return {};
            covered+=len;
            tiles.push_back({int(off),int(pos),int(c.sz[i]),int(v.sz[u]),int(c.sz[j]),int(v.sz[b])});
          }
    if (covered!=cv*cv) return {};
    return tiles;
  }

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

 public:
  struct Iteration { double error, seconds; };
  std::vector<Iteration> iterations;
  std::shared_ptr<MultiTensor> amplitude, sigma, action;
  std::shared_ptr<Tensor> recovered;
  double init=0., exec=0., project=0., small=0., combine=0., finish=0.;

  bool run(Context& a, const DenominatorView& dv, const MultiTensor& source, int cap, int maxiter,
           double rhs_scale, double divisor, double threshold, int teams, std::ostream& log,
           const Tensor* bd=nullptr, bool save_action=false, int lambda_target=-1,
           bool adaptive_capacity=false, double external_scale=1.) {
    // Verification and fallback must never compare two device applications.
    cas_response::HostCheck host_check;
    const auto& cfg=::bagel::smith_opt::active_config();
    const bool audit=cfg.gpu_verify;
    const size_t budget=::bagel::smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib);
    const size_t limit=budget ? std::max<size_t>(1,budget/teams) : 0;
    const auto state=a.istate_;
    size_t bytes=0, basis_bytes=0, rows=0;
    int width=0;
    Audit op, sub, boundary;
    gpu::ozaki::Stats products, corrected;
    bool correction=false;
    int fp32_steps=0;
    bool on_device=false;
    std::string reason="none";
    try {
      const double t0=now();
      ResidentLayout layout(a,dv,source);
      rows=layout.rows();
      if (!audit && rows<(1u<<20)) throw std::runtime_error("small");
      const auto dims=dimensions(a);
      // Fit the basis and residual together before touching the RHS. An
      // explicit memory limit or concurrent state teams keep the old fallback.
      std::unique_ptr<gpu::Caspt2Space> basis;
      std::unique_ptr<gpu::a1::Residual> residual;
      for (;;) {
        try {
          basis.reset(new gpu::Caspt2Space(rows,cap,limit));
          residual.reset(new gpu::a1::Residual(dims,factors(a),rows,limit,*basis,cfg.caspt2_iter_profile));
          break;
        } catch (const std::runtime_error& e) {
          if (!adaptive_capacity || limit || teams!=1 || cap<=4 || std::string(e.what())!="budget") throw;
          basis.reset();
          const int smaller=std::max(4,cap*4/5);
          log << "CASPT2_RESIZE state=" << state << " cap=" << cap << " retry_cap=" << smaller << '\n';
          cap=smaller;
        }
      }
      auto& space=*basis;
      auto& graph=*residual;
      basis_bytes=space.bytes();
      std::shared_ptr<MultiTensor> host_rhs;
      if (bd) {
        on_device=graph.prepare_schur(aibj_tiles(a,*bd),bd->storage_window().local_data(),external_scale);
        // The batched caller owns the shared host correction. Return its
        // unmodified RHS to that path when the scaled extension cannot fit.
        if (lambda_target>=0 && (!on_device || audit)) throw std::runtime_error("schur_extension");
        if (!on_device || audit) {
          host_rhs=source.clone();
          a.eval_schur_rhs_from_bd(*bd,source,*host_rhs);
          if (host_rhs->rms()<1.e-15) throw std::runtime_error("small_rhs");
        }
      }
      bytes=graph.bytes();
      width=graph.panel_width();
      std::unique_ptr<double[]> buf(new double[rows]);
      layout.pack(on_device || !bd ? source : *host_rhs,buf.get());
      double norm=graph.start(buf.get(),1.e-15*std::sqrt(double(source.size())));
      if (on_device && audit) {
        auto actual=source.clone();
        graph.read_gradient(buf.get());
        layout.unpack(buf.get(),*actual);
        boundary.compare(*host_rhs,*actual);
        if (boundary.failed) throw std::runtime_error("rhs_verification");
        host_rhs=std::move(actual);
      }
      graph.begin_iterations(cfg.iteration_moduli);
      const auto& rhs=host_rhs ? *host_rhs : source;
      Matrix mat(cap,cap), overlap(cap,cap), prod(cap,1);
      ProjectedSystem system{mat,overlap,prod};
      int n=0;
      Basis cs,ss;
      BatchedSubspaceProducts ops;
      init=now()-t0;
      for (int iter=0;iter<maxiter;++iter) {
        if (!(norm>0.) || !std::isfinite(1./norm) || !std::isfinite(norm))
          throw std::runtime_error("nonfinite");
        const double t1=now();
        if (n==cap) {
          system.drop_second(n);
          if (audit) {
            cs.erase(std::next(cs.begin()));
            ss.erase(std::next(ss.begin()));
          }
          --n;
        }
        graph.apply(1./norm);
        if (cfg.iteration_moduli) {
          (correction ? corrected : products)=graph.product_stats();
          bytes=graph.bytes();
        }
        if (audit) {
          auto x=rhs.clone(), y=rhs.clone(), ref=rhs.clone();
          graph.read_incoming(buf.get(),nullptr);
          layout.unpack(buf.get(),*x);
          graph.read_incoming(nullptr,buf.get());
          layout.unpack(buf.get(),*y);
          a.apply(*x,*ref,true,1.);
          op.compare(*ref,*y);
          if (op.failed) throw std::runtime_error("operator_verification");
          cs.push_back(std::move(x));
          ss.push_back(std::move(y));
        }
        const int last=n++;
        const auto values=space.project(n);
        const double device_s=graph.elapsed();
        exec+=device_s;
        if (audit) {
          ops.project(cs,ss,rhs,last,mat,overlap,prod);
          std::vector<double> ref(values.size());
          for (int j=0;j<n;++j) {
            ref[2*j]=overlap(j,last);
            ref[2*j+1]=mat(j,last);
          }
          ref.back()=-prod(last,0);
          sub.compare(ref.data(),values.data(),n,2);
          sub.compare(ref.data()+1,values.data()+1,n,2);
          sub.compare(&ref.back(),&values.back(),1);
          if (sub.failed) throw std::runtime_error("projection_verification");
        }
        for (int j=0;j<n;++j) {
          overlap(j,last)=overlap(last,j)=values[2*j];
          mat(j,last)=mat(last,j)=values[2*j+1];
        }
        prod(last,0)=-values.back();
        const double t2=now();
        auto weights=system.weights(n);
        const double t3=now();
        const bool fast=cfg.iteration_moduli==14 && !correction && !audit;
        const auto norms=space.combine(weights->data(),a.shift2_,fast);
        if (fast) ++fp32_steps;
        if (audit) {
          auto result=ops.combine_ortho_step(cs,ss,rhs,*weights,&dv,nullptr,state,a.shift2_,nullptr,rhs.clone());
          sub.compare(&result.res_norm,&norms[0],1);
          sub.compare(&result.next_amp_norm,&norms[1],1);
          // The next projection must audit the exact device inputs, even
          // when the CPU update differs in its last few bits.
          auto check_vector=[&](const MultiTensor& ref, int which) {
            auto actual=rhs.clone();
            space.read(0,rows,which==0 ? buf.get() : nullptr,which==1 ? buf.get() : nullptr,
                       which==2 ? buf.get() : nullptr);
            layout.unpack(buf.get(),*actual);
            sub.compare(ref,*actual);
            return actual;
          };
          cs.front()=check_vector(*cs.front(),0);
          ss.front()=check_vector(*ss.front(),1);
          check_vector(*result.next_amp,2);
          if (sub.failed) throw std::runtime_error("update_verification");
        }
        const double t4=now();
        system.replace_front(n,*weights);
        const double t5=now();
        project+=std::max(0.,t2-t1-device_s);
        small+=t3-t2+t5-t4;
        combine+=t4-t3;
        norm=norms[1];
        double err=rhs_scale*norms[0]/divisor;
        if (cfg.iteration_moduli==14 && !correction && err<=32.*threshold) {
          correction=true;
          graph.begin_iterations(gpu::ozaki::Policy::correction);
          // Do not accept a combination of low-modulus actions as the
          // final residual. Restart at the solution, using its true image.
          if (products.ozaki_calls) {
            space.restart_solution();
            graph.apply(1.);
            corrected=graph.product_stats();
            n=1;
            const auto fresh=space.project(n);
            overlap(0,0)=fresh[0];
            mat(0,0)=fresh[1];
            prod(0,0)=-fresh[2];
            const double unit=1.;
            const auto actual=space.combine(&unit,a.shift2_);
            norm=actual[1];
            err=rhs_scale*actual[0]/divisor;
            if (audit) {
              auto x=rhs.clone(), y=rhs.clone(), check=rhs.clone();
              space.read(0,rows,buf.get(),nullptr,nullptr);
              layout.unpack(buf.get(),*x);
              space.read(0,rows,nullptr,buf.get(),nullptr);
              layout.unpack(buf.get(),*y);
              a.apply(*x,*check,true,1.);
              op.compare(*check,*y);
              cs.assign(1,x);
              ss.assign(1,y);
              if (op.failed) throw std::runtime_error("correction_verification");
            }
          }
        }
        iterations.push_back({err,now()-t1});
        if (err<threshold) {
          auto x=rhs.clone();
          // finish() adds the Schur right hand side in place. Lambda recycling
          // needs the original (x, A*x) pair, before this becomes the residual.
          if (save_action) {
            action=rhs.clone();
            space.read(0,rows,nullptr,buf.get(),nullptr);
            layout.unpack(buf.get(),*action);
          }
          std::shared_ptr<Tensor> out;
          if (on_device) {
            out=bd->clone();
            auto& w=out->storage_window();
            RMAWindow<double>::visit_local({&w},{&w},
                [&](size_t n,const std::vector<const double*>&,const std::vector<double*>& dst) {
              if (n!=bd->storage_window().localsize()) throw std::runtime_error("recovery_layout");
              graph.finish(dst[0]);
            });
          } else if (lambda_target<0) {
            graph.finish(nullptr);
          }
          space.read(0,rows,buf.get(),nullptr,nullptr);
          layout.unpack(buf.get(),*x);
          // The batched adjoint consumes only the solution and the residual
          // norm. Its optional host check independently recomputes A*x+b.
          if (lambda_target<0) {
            sigma=rhs.clone();
            space.read(0,rows,nullptr,buf.get(),nullptr);
            layout.unpack(buf.get(),*sigma);
          }
          if (on_device && audit) {
            auto ref=bd->clone();
            a.recover_aibj(*x,*bd,*ref);
            boundary.compare(ref->storage_window().local_data(),out->storage_window().local_data(),
                             out->storage_window().localsize());
            if (boundary.failed) throw std::runtime_error("recovery_verification");
          }
          recovered=std::move(out);
          amplitude=std::move(x);
          finish=now()-t5;
          break;
        }
      }
      if (!amplitude) throw std::runtime_error("not_converged");
    } catch (const std::exception& e) {
      action.reset();
      reason=e.what();
      for (char& ch:reason) if (std::isspace(static_cast<unsigned char>(ch))) ch='_';
      if (reason=="nonfinite") ++op.failed;
    }
    std::ostringstream report;
    report << "CASPT2_GPU_RESIDUAL state=" << state << " steps=" << iterations.size()
           << " bytes=" << bytes << " reason=" << reason << " rows=" << rows << " panel=" << width;
    if (lambda_target>=0) report << " phase=lambda target=" << lambda_target;
    op.report(report);
    if (cfg.iteration_moduli)
      report << "CASPT2_GPU_ITERATION state=" << state << " requested=" << int(cfg.iteration_moduli)
             << " moduli=" << (products.ozaki_calls ? int(cfg.iteration_moduli) : 0)
             << " int8_calls=" << products.ozaki_calls << " fp64_calls=" << products.fp64_calls
             << " fp32_steps=" << fp32_steps << " correction_moduli=" << (correction ? 18 : 0)
             << " correction_int8=" << corrected.ozaki_calls << " correction_fp64=" << corrected.fp64_calls
             << " probes=" << products.ozaki_probes << " rejected=" << products.ozaki_rejected
             << " error=" << products.ozaki_error << " ratio=" << products.ozaki_ratio << '\n';
    if (on_device) {
      report << "CASPT2_GPU_SCHUR state=" << state;
      boundary.report(report);
    }
    if (amplitude) {
      report << "CASPT2_GPU_SUBSPACE state=" << state << " steps=" << iterations.size()
             << " bytes=" << basis_bytes << " reason=none";
      if (lambda_target>=0) report << " phase=lambda target=" << lambda_target;
      sub.report(report);
    } else if (sub.failed) {
      report << "CASPT2_GPU_RESIDENT_AUDIT state=" << state;
      sub.report(report);
    }
    log << report.str();
    return bool(amplitude);
  }
};
} } }

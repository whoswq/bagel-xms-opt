//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: moint.cc
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <src/smith/moint.h>
#include <src/casopt/pt2_handoff.h>
#include <src/casopt/context.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/smith_util.h>
#include <src/mat1e/rel/relhcore.h>
#include <src/df/reldffull.h>
#include <src/scf/dhf/dfock.h>
#include <src/ci/zfci/reljop.h>
#include <src/util/math/quatmatrix.h>
#include <src/util/exception.h>
#ifdef BAGEL_CUDA
#include <src/smith/caspt2/cuda/device.h>
#include <src/smith/caspt2/cuda/fock.h>
#include <src/smith/caspt2/cuda/k2ext.h>
#include <chrono>
#include <cstdio>
#endif
#include <climits>
#include <iostream>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

MOIntegralStage::~MOIntegralStage() {
  engine.reset();
  if (packed) packed->release();
}

namespace {
// Recover the same whitened triangle for CPU verification or recovery.
// A raw AO transform with a new metric multiplication would change the
// input of the fixed-DF audit, especially for ill-conditioned metrics.
const casopt::PackedWhitenedDF* host_triangle(MOIntegralStage& stage,const DFDist& df) {
  if (stage.audit_white) return stage.audit_white.get();
  if (mpi__->size()!=1 || (!df.block().empty() &&
      (!stage.packed || !smith_opt::active_config().gpu_verify))) return nullptr;
  auto* p=stage.packed;
  if (!p || !p->ready || p->owner_df!=&df) throw runtime_error("Missing XMS-CASPT2 DF store");
#ifdef BAGEL_CUDA
  if (p->L_tri.empty() && p->device) {
    vector<double> tri(p->m*p->q);
    gpu::caspt2_download_white(*p->device,p->q,p->n,tri.data());
    p->L_tri=std::move(tri);
  }
#endif
  if (p->L_tri.empty()) throw runtime_error("Empty XMS-CASPT2 DF triangle");
  p->device.reset();
  return p;
}

shared_ptr<DFHalfDist> white_half(const DFDist& df,const Matrix& coeff,const Index& i,
                                  const casopt::PackedWhitenedDF* packed) {
  if (!packed) return df.compute_half_transform(coeff.slice(i.offset(),i.offset()+i.size()))->apply_J();
  const int q=packed->q, n=packed->n;
  const auto dist=make_shared<const StaticDist>(q,1);
  auto block=make_shared<DFBlock>(dist,dist,q,i.size(),n,0,0,0,false);
  packed->half_transform(coeff.element_ptr(0,i.offset()),n,i.size(),casopt::active_config().df_aux_tile,block->data());
  auto half=make_shared<DFHalfDist>(df.shared_from_this(),i.size());
  half->add_block(block);
  return half;
}
} // namespace


template<typename DataType>
K2ext<DataType>::K2ext(shared_ptr<const SMITH_Info<DataType>> r, shared_ptr<const MatType> c, const vector<IndexRange>& b, MOIntegralStage& stage)
  : info_(r), coeff_(c), stage_(stage), blocks_(b) {

  // so far MOInt can be called for 2-external K integral and all-internals.
  if (blocks_[0] != blocks_[2] || blocks_[1] != blocks_[3])
    throw logic_error("MOInt called with wrong blocks");
  init();
}


template<>
void K2ext<complex<double>>::init() {
  // bits to store
  const bool braket = blocks_[0] == blocks_[1] && blocks_[2] == blocks_[3];
  const list<vector<int>> cblocks_int = braket ?
    list<vector<int>>{{0,0,0,0}, {0,0,0,1}, {0,0,1,1}, {0,1,0,1}, {0,1,1,0}, {0,1,1,1}, {1,1,1,1}} :
    list<vector<int>>{{0,0,0,0}, {0,0,0,1}, {0,0,1,0}, {0,0,1,1}, {0,1,0,1}, {0,1,1,0}, {0,1,1,1}, {1,0,1,1}, {1,0,1,0}, {1,1,1,1}};
  // convert this to list<vector<bool>>
  list<vector<bool>> cblocks;
  for (auto& i : cblocks_int) {
    vector<bool> tmp;
    for (auto& j : i)
      tmp.push_back(static_cast<bool>(j));
    cblocks.push_back(tmp);
  }
  // tabluate all the blocks that are to be stored
  unordered_set<size_t> sparse;
  for (auto& i0 : blocks_[0])
    for (auto& i1 : blocks_[1])
      for (auto& i2 : blocks_[2])
        for (auto& i3 : blocks_[3])
          if (find(cblocks.begin(), cblocks.end(), vector<bool>{i0.kramers(), i1.kramers(), i2.kramers(), i3.kramers()}) != cblocks.end())
            sparse.insert(generate_hash_key(i0, i1, i2, i3));
  // allocate
  data_ = make_shared<Tensor_<complex<double>>>(blocks_, /*kramers*/true, sparse, /*alloc*/true);
  data_->set_stored_sectors(cblocks);

  // Aux index blocking
  const IndexRange aux(info_->geom()->df()->adist_now());
  const size_t astart = info_->geom()->df()->block(0)->astart();

  auto compute = [&, this](const bool gaunt, const bool breit) {
    // create an intermediate array
    using MapType = map<int, shared_ptr<Tensor_<complex<double>>>>;
    MapType ext, ext2;
    auto alpha = gaunt ? list<int>{Comp::X, Comp::Y, Comp::Z} : list<int>{Comp::L};

    for (auto& i : alpha) {
      ext.emplace(i, make_shared<Tensor_<complex<double>>>(vector<IndexRange>{aux, blocks_[0], blocks_[1]}, false, unordered_set<size_t>{}, true));
      if (breit)
        ext2.emplace(i, make_shared<Tensor_<complex<double>>>(vector<IndexRange>{aux, blocks_[0], blocks_[1]}, false, unordered_set<size_t>{}, true));
    }

    for (auto& i0 : blocks_[0]) {
      shared_ptr<const ZMatrix> i0coeff = coeff_->slice_copy(i0.offset(), i0.offset()+i0.size());
      list<shared_ptr<RelDFHalf>> half, half2;
      tie(half, half2) = RelJop::compute_half(info_->geom(), i0coeff, gaunt, breit);

      for (auto& i1 : blocks_[1]) {
        shared_ptr<const ZMatrix> i1coeff = coeff_->slice_copy(i1.offset(), i1.offset()+i1.size());
        shared_ptr<const ListRelDFFull> full, full2;
        full = RelJop::compute_full(i1coeff, half, true);
        if (breit)
          full2 = RelJop::compute_full(i1coeff, half2, false);

        for (auto& a : aux)
          if (a.offset() == astart) {
            const size_t bufsize = a.size()*i0.size()*i1.size();
            unique_ptr<complex<double>[]> buf(new complex<double>[bufsize]);
            auto comp = [&](shared_ptr<const ListRelDFFull> cfull, MapType& cext) {
              for (auto& data : cfull->data()) {
                auto block = data->get_block(a.offset(), a.size(), 0, i0.size(), 0, i1.size());
                assert(block->size() == bufsize);
                copy_n(block->data(), bufsize, buf.get());
                cext.at(data->alpha_comp())->put_block(buf, a, i0, i1);
              }
            };
            comp(full, ext);
            if (breit)
              comp(full2, ext2);
          }
      }
    }
    if (!breit) ext2 = ext;
    // wait for other nodes
    for (auto& i : ext)
      i.second->fence();
    for (auto& i : ext2)
      i.second->fence();

    // form four-index integrals
    const double gscale = gaunt ? (breit ? -0.25 /*we explicitly symmetrize*/ : -1.0) : 1.0;
    for (auto& i0 : blocks_[0]) {
      for (auto& i1 : blocks_[1]) {
        for (auto& i2 : blocks_[2]) {
          for (auto& i3 : blocks_[3]) {
            if (sparse.count(generate_hash_key(i0, i1, i2, i3)) == 0 || !data_->is_local(i0, i1, i2, i3))
              continue;
            const size_t bufsize = data_->get_size(i0, i1, i2, i3);
            unique_ptr<complex<double>[]> buf(new complex<double>[bufsize]);
            fill_n(buf.get(), bufsize, 0.0);

            for (auto& a : aux) {
              for (auto& i : alpha) {
                auto comp = [&] (const MapType& cext, const MapType& cext2) {
                  unique_ptr<complex<double>[]> data01 = cext.at(i)->get_block(a, i0, i1);
                  unique_ptr<complex<double>[]> data23 = cext2.at(i)->get_block(a, i2, i3);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasTrans, CblasNoTrans, i0.size()*i1.size(), i2.size()*i3.size(), a.size(),
                                              gscale, data01.get(), a.size(), data23.get(), a.size(), 1.0, buf.get(), i0.size()*i1.size());
                };
                comp(ext, ext2);
                if (breit)
                  comp(ext2, ext);
              }
            }
            blas::conj_n(buf.get(), bufsize);
            data_->add_block(buf, i0, i1, i2, i3);
          }
        }
      }
    }
    data_->fence();
  };

  // coulomb operator
  compute(false, false);
  if (info_->gaunt())
    compute(true, info_->breit());

  map<vector<int>, pair<double,bool>> perm{{{0,1,2,3}, {1.0, false}}, {{2,3,0,1}, {1.0, false}}};
  if (braket) {
    perm.emplace(vector<int>{1,0,3,2}, make_pair(1.0, true));
    perm.emplace(vector<int>{3,2,1,0}, make_pair(1.0, true));
  }
  data_->set_perm(perm);
}


namespace {
#ifdef BAGEL_CUDA
template<class Visit, class Product>
bool device_k2ext(size_t q, size_t p, const double* b, double* dst, Visit visit, Product product,
                  gpu::Caspt2Fock* engine) {
  const auto& cfg=smith_opt::active_config();
  if (!engine && (!cfg.gpu_subspace || !gpu::Caspt2Device::residual())) return false;
  const auto start=chrono::steady_clock::now();
  size_t bytes=0;
  double error=0.,scale=0.;
  bool checked=false, failed=false, absolute=false;
  string reason="none";
  try {
    if (!engine && !cfg.gpu_verify && gpu::Caspt2Device::ozaki()!=2 && double(q)*p*p<(1u<<29)) throw runtime_error("small");
    if (p>INT_MAX || q>INT_MAX) throw runtime_error("unsupported_dimensions");
    vector<gpu::K2Tile> tiles;
    visit([&](const auto& x, const auto& y, double* xy, double* yx) {
      // SMITH orders pairs by hash, SYRK orders them by physical column.
      gpu::K2Tile t{int(x.offset/q),int(y.offset/q),int(x.cols),int(y.cols),size_t(xy-dst),size_t(yx-dst)};
      if (t.row<t.col) {
        swap(t.row,t.col);
        swap(t.m,t.n);
        swap(t.direct,t.reverse);
      }
      tiles.push_back(t);
    });
    const size_t budget=smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib);
    if (engine) {
      const size_t held=engine->bytes();
      if (budget && budget<=held) throw runtime_error("budget");
      gpu::k2ext_gram_device(q,p,b,tiles,dst,budget ? budget-held : 0,bytes);
      bytes+=held;
    } else {
      gpu::k2ext_gram(q,p,b,tiles,dst,budget,bytes);
    }
    if (cfg.gpu_verify) {
      // Audit the entire tensor including reciprocal blocks. Keep just one
      // CPU reference tile so verification needs no second p-by-p array.
      vector<double> ref;
      double aa=0.,bb=0.,dd=0.;
      auto add=[&](double a,double b) { aa+=a*a; bb+=b*b; dd+=(a-b)*(a-b); };
      visit([&](const auto& x, const auto& y, double* xy, double* yx) {
        ref.resize(x.cols*y.cols);
        product(x,y,ref.data());
        for (size_t j=0;j<y.cols;++j)
          for (size_t i=0;i<x.cols;++i) {
            const size_t k=i+x.cols*j;
            add(ref[k],xy[k]);
            if (xy!=yx) add(ref[k],yx[j+y.cols*i]);
          }
      });
      checked=true;
      if (!isfinite(aa+bb+dd)) throw runtime_error("nonfinite");
      error=sqrt(dd);
      scale=sqrt(max(aa,bb));
      if (error>1.e-12*max(1.,scale)) throw runtime_error("verification");
      absolute=error>1.e-12*scale;
    }
  } catch (const exception& e) {
    reason=e.what();
    failed=reason=="verification" || reason=="nonfinite";
    for (char& ch:reason) if (isspace(static_cast<unsigned char>(ch))) ch='_';
  }
  const double seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
  printf("CASPT2_GPU_K2EXT backend=%s pairs=%zu aux=%zu bytes=%zu checked=%d failed=%d abs_fallback=%d "
         "max_abs=%.12e max_rel=%.12e seconds=%.6f reason=%s device_factors=%d\n",reason=="none" ? "cuda" : "cpu",
         p,q,bytes,checked,failed,absolute,error,scale ? error/scale : 0.,seconds,reason.c_str(),int(engine!=nullptr));
  return reason=="none";
}
#endif

bool local_k2ext(const DFDist& df, const Matrix& coeff, const IndexRange& occ, const IndexRange& ext,
                 size_t q, RMAWindow<double>& out, MOIntegralStage& stage) {
  const size_t n=coeff.ndim();
  if (!q || !occ.size() || !ext.size() || n>INT_MAX || n!=df.nbasis0() ||
      (!df.block().empty() && (df.block().size()!=1 || df.block(0)->asize()!=q || df.block(0)->astart()!=0)) ||
      q>INT_MAX/size_t(occ.size()) || size_t(ext.size())>INT_MAX/size_t(occ.size()))
    return false;
  const size_t p=size_t(occ.size())*ext.size();
  if (!out.is_local_storage() || out.localsize()!=p*p) return false;

  // For each occupied tile transform all adjacent active and virtual columns
  // together. The resulting (Q,i,a) columns are contiguous for every pair.
  size_t next=ext.front().offset();
  for (const auto& a : ext) {
    if (a.offset()!=next) return false;
    next+=a.size();
  }
  if (next>coeff.mdim()) return false;
  struct Pair {
    const Index &i, &a;
    size_t key, cols, offset;
  };
  vector<Pair> pairs;
  size_t offset=0;
  vector<int> tiles;
  size_t first=occ.front().offset();
  for (const auto& i : occ) {
    if (first!=i.offset()) return false;
    first+=i.size();
    tiles.push_back(i.size());
    for (const auto& a : ext) {
      pairs.push_back({i,a,generate_hash_key(i,a),i.size()*a.size(),offset});
      offset+=q*i.size()*a.size();
    }
  }
  if (offset!=p*q) return false;

  // Do not allocate host factors for a successful device-only transform.
  // A verification request independently transforms the same DF input.
  unique_ptr<RMAWindow_bare<double>> factors;
  auto host_factors=[&]() {
    if (factors) return;
    const auto* packed=host_triangle(stage,df);
    factors.reset(new RMAWindow_bare<double>(q*p));
    RMAWindow<double>::visit_local({factors.get()},{factors.get()},[&](size_t, const auto&, const auto& dst) {
      size_t pos=0;
      for (const auto& i : occ) {
        const auto half=white_half(df,coeff,i,packed);
        const size_t rows=q*i.size();
        btas::gemm_impl<true>::call(CblasColMajor,CblasNoTrans,CblasNoTrans,rows,ext.size(),n,
            1.,half->block(0)->data(),rows,coeff.element_ptr(0,ext.front().offset()),n,0.,dst[0]+pos,rows);
        pos+=rows*ext.size();
      }
    });
  };
  const double* device_b=nullptr;
#ifdef BAGEL_CUDA
  if (stage.engine) {
    try {
      const int virt=int(ext.size())-int(first-ext.front().offset());
      device_b=stage.engine->factors(coeff.data(),occ.front().offset(),virt,tiles,
                                    stage.rotation ? stage.rotation->data() : nullptr);
    } catch (const std::exception& e) {
      string reason=e.what();
      for (char& c:reason) if (isspace(static_cast<unsigned char>(c))) c='_';
      printf("CASPT2_GPU_FACTORS backend=cpu reason=%s failed=%d\n",reason.c_str(),int(reason=="nonfinite"));
      stage.engine.reset();
    }
  }
#endif
  if (!device_b || smith_opt::active_config().gpu_verify) host_factors();
  // Preserve the original choice of triangle. Write each product and its
  // reciprocal directly into the final SMITH blocks, without a second Gram.
  RMAWindow<double>::visit_local({&out},{&out},[&](size_t, const auto&, const auto& dst) {
    auto block=[&](const Pair& x, const Pair& y) {
      return dst[0]+get<1>(out.locate(generate_hash_key(x.i,x.a,y.i,y.a)));
    };
    auto visit=[&](auto fn) {
      for (const auto& x : pairs)
        for (const auto& y : pairs)
          if (y.key<=x.key) fn(x,y,block(x,y),block(y,x));
    };
    auto product=[&](const Pair& x, const Pair& y, double* xy) {
      const auto* b=factors->local_data();
      btas::gemm_impl<true>::call(CblasColMajor,CblasTrans,CblasNoTrans,x.cols,y.cols,q,
          1.,b+x.offset,q,b+y.offset,q,0.,xy,x.cols);
    };
#ifdef BAGEL_CUDA
    if (device_k2ext(q,p,device_b ? device_b : factors->local_data(),dst[0],visit,product,stage.engine.get())) return;
    if (device_b) {
      stage.engine.reset();
      host_factors();
    }
#endif
    visit([&](const Pair& x, const Pair& y, double* xy, double* yx) {
      product(x,y,xy);
      if (xy!=yx) blas::transpose(xy,x.cols,y.cols,yx);
    });
  });
  return true;
}
} // namespace

template<>
void K2ext<double>::init() {
  data_ = make_shared<Tensor_<double>>(blocks_);
  data_->allocate();

  shared_ptr<const DFDist> df = info_->geom()->df();

  // It is the easiest to do integral transformation for each blocks.
  assert(blocks_.size() == 4);
  // AO dimension
  assert(df->nbasis0() == df->nbasis1());

  // Aux index blocking
  const bool device_only=df->block().empty() && mpi__->size()==1;
  const IndexRange aux(device_only ? make_shared<const StaticDist>(df->naux(),1) : df->adist_now());
  // Response jobs retain the original host AO integrals for derivative
  // consumers. Only the explicitly requested DF transform may be offloaded.
  bool local_transform = !info_->grad();
#ifdef BAGEL_CUDA
  local_transform |= gpu::Caspt2Device::df() && !df->block().empty();
#endif
  if (info_->method()=="caspt2" && local_transform && smith_opt::local_rma_active() && aux.nblock()==1 &&
      local_k2ext(*df,*coeff_,blocks_[0],blocks_[1],aux.front().size(),data_->storage_window(),stage_))
    return;

  // create an intermediate array
  const auto* packed=host_triangle(stage_,*df);
  Tensor_<double> ext(vector<IndexRange>{aux, blocks_[0], blocks_[1]});
  ext.allocate();

  // occ loop
  for (auto& i0 : blocks_[0]) {
    shared_ptr<DFHalfDist> df_half = white_half(*df,*coeff_,i0,packed);
    // virtual loop
    for (auto& i1 : blocks_[1]) {
      shared_ptr<DFFullDist> df_full = df_half->compute_second_transform(coeff_->slice(i1.offset(), i1.offset()+i1.size()));
      const size_t bufsize = df_full->block(0)->size();
      unique_ptr<double[]> buf(new double[bufsize]);
      copy_n(df_full->block(0)->data(), bufsize, buf.get());

      for (auto& a : aux)
        if (a.offset() == (packed ? 0 : df->block(0)->astart()))
          ext.put_block(buf, a, i0, i1);
    }
  }
  // wait for other nodes
  ext.fence();

  // form four-index integrals
  for (auto& i0 : blocks_[0]) {
    for (auto& i1 : blocks_[1]) {
      for (auto& i2 : blocks_[2]) {
        for (auto& i3 : blocks_[3]) {
          const size_t hashkey01 = generate_hash_key(i0, i1);
          const size_t hashkey23 = generate_hash_key(i2, i3);
          if (hashkey23 > hashkey01) continue;
          if (!data_->is_local(i0, i1, i2, i3)) continue;

          const size_t bufsize = data_->get_size(i0, i1, i2, i3);
          unique_ptr<double[]> buf0(new double[bufsize]);
          fill_n(buf0.get(), bufsize, 0.0);

          for (auto& a : aux) {
            unique_ptr<double[]> data01 = ext.get_block(a, i0, i1);
            unique_ptr<double[]> data23 = ext.get_block(a, i2, i3);
            // contract and accumulate
            btas::gemm_impl<true>::call(CblasColMajor, CblasTrans, CblasNoTrans, i0.size()*i1.size(), i2.size()*i3.size(), a.size(),
                                        1.0, data01.get(), a.size(), data23.get(), a.size(), 1.0, buf0.get(), i0.size()*i1.size());
          }

          // put in place
          data_->put_block(buf0, i0, i1, i2, i3);

          if (hashkey23 != hashkey01) {
            unique_ptr<double[]> buf1(new double[bufsize]);
            blas::transpose(buf0.get(), i0.size()*i1.size(), i2.size()*i3.size(), buf1.get());
            data_->put_block(buf1, i2, i3, i0, i1);
          }
        }
      }
    }
  }
  data_->fence();
}


template<typename DataType>
MOFock<DataType>::MOFock(shared_ptr<const SMITH_Info<DataType>> r, const vector<IndexRange>& b, MOIntegralStage& stage) : info_(r), coeff_(info_->coeff()), stage_(stage), blocks_(b) {
  assert(b.size() == 2 && b[0] == b[1]);

  init();
}


template<>
void MOFock<complex<double>>::init() {
  const int ncore   = info_->ncore();
  const int nclosed = info_->nclosed() - ncore;
  assert(nclosed >= 0);
  const int nocc    = info_->nocc();
  const int nact    = info_->nact();

  auto relref = dynamic_pointer_cast<const RelReference>(info_->ref());

  // first hcore
  auto hcore = make_shared<RelHcore>(info_->geom());
  shared_ptr<ZMatrix> cfock;
  core_energy_ = 0.0;
  if (ncore+nclosed) {
    cfock = make_shared<DFock>(info_->geom(), hcore, coeff_->slice_copy(0, 2*(ncore+nclosed)),
                               info_->gaunt(), info_->breit(), /*store_half*/false, info_->breit());
    shared_ptr<const ZMatrix> den = coeff_->form_density_rhf(2*(ncore+nclosed), 0);
    core_energy_ = detail::real((*den * (*hcore+*cfock)).trace()) * 0.5;
  } else {
    cfock = hcore->copy();
  }

  // active fock
  shared_ptr<const ZMatrix> fock1;
  if (nact) {
    shared_ptr<ZMatrix> tmp = relref->rdm1_av()->get_conjg();
    tmp->sqrt();
    shared_ptr<ZMatrix> weighted_coeff = coeff_->slice_copy(2*(ncore+nclosed), 2*nocc);
    *weighted_coeff *= *tmp;
    fock1 = make_shared<DFock>(info_->geom(), cfock, weighted_coeff, info_->gaunt(), info_->breit(), false, info_->breit());
  } else {
    fock1 = cfock;
  }

  // We substitute diagonal part of the two-body integrals.
  // Note that E_ij,kl = E_ij E_kl - delta_jk E_il
  // and SMITH uses E_ij E_kl type excitations throughout. j and k must be active
  if (nact) {
    cfock = make_shared<DFock>(info_->geom(), cfock, coeff_->slice_copy(2*(ncore+nclosed), 2*nocc),
                               info_->gaunt(), info_->breit(), /*store_half*/false, /*robust*/info_->breit(),
                               /*scale_exch*/0.5, /*scale_coulomb*/0.0);
  }

  // if closed/virtual orbitals are present, we diagonalize the fock operator within this subspace
  const ZMatrix forig = *coeff_ % *fock1 * *coeff_;
  VectorB eig(forig.ndim());
  auto newcoeff = coeff_->copy();
  if (nclosed > 1) {
    auto fcl = make_shared<QuatMatrix>(*forig.get_submatrix(0, 0, (ncore+nclosed)*2, (ncore+nclosed)*2));
    assert(fcl->is_t_symmetric(1.0e-6));
    fcl->diagonalize(eig);
    newcoeff->copy_block(0, 0, newcoeff->ndim(), (ncore+nclosed)*2, newcoeff->slice(0, (ncore+nclosed)*2) * *fcl);
    if (ncore)
      cout << endl << "  Core orbital energies: " << endl;
    for (int i = 0; i != ncore+nclosed; ++i) {
      if (i == ncore)
        cout << endl << "  Closed orbital energies: " << endl;
      cout << "    " << i+1 << "  " << setw(12) << setprecision(4) << fixed << eig[i] << endl;
    }
    cout << endl;
  }

  const int nvirt = info_->nvirt();
  const int nvirtall = nvirt+info_->nfrozenvirt();
  if (nvirtall > 1) {
    auto fvirt = make_shared<QuatMatrix>(*forig.get_submatrix(nocc*2, nocc*2, nvirtall*2, nvirtall*2));
    assert(fvirt->is_t_symmetric(1.0e-6));
    fvirt->diagonalize(eig);

    const ZMatrix crot = coeff_->slice(nocc*2, (nocc+nvirtall)*2) * *fvirt;
    newcoeff->copy_block(0, nocc*2,       newcoeff->ndim(), nvirt, crot.slice(0, nvirt));
    newcoeff->copy_block(0, nocc*2+nvirt, newcoeff->ndim(), nvirt, crot.slice(nvirtall, nvirtall+nvirt));
    if (info_->nfrozenvirt() > 0) {
      cout << "       - Truncating virtual orbitals: " << setw(20) << setprecision(10) << eig[nvirt] << endl;
      newcoeff = newcoeff->slice_copy(0, (nocc+nvirt)*2);
    }
    cout << endl << "  Virtual orbital energies: " << endl;
    for (int i = 0; i != nvirtall; ++i) {
      if (i == nvirt)
        cout << endl << "  Deleted orbital energies: " << endl;
      cout << "    " << nvirtall - i << "  " << setw(12) << setprecision(4) << fixed << eig[i] << endl;
    }
    cout << endl;
  }

  // **** CAUTION **** updating the coefficient
  coeff_ = newcoeff;

  auto f  = make_shared<ZMatrix>(*coeff_ % *fock1 * *coeff_);
  auto h1 = make_shared<ZMatrix>(*coeff_ % *cfock * *coeff_);

  if (!f->is_hermitian()) throw logic_error("Fock is not Hermitian");
  if (!h1->is_hermitian()) throw logic_error("Hcore is not Hermitian");

  if (info_->block_diag_fock()) {
    cout << "  * Removing off-diagonal blocks of the relativistic Fock matrix" << endl;
    if (to_lower(info_->method()) == "casa")
      cout << "    CAS/A with these blocks neglected is equivalent to partially contracted NEVPT2." << endl;
    auto fsave = f->copy();
    f->zero();
    const int nc = 2;
    assert(f->ndim() == f->mdim() && f->ndim() == nc * info_->nocc() + nc * info_->nvirt());
    f->copy_block(0, 0, nc*info_->nclosed(), nc*info_->nclosed(), fsave->get_submatrix(0, 0, nc*info_->nclosed(), nc*info_->nclosed()));
    f->copy_block(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact(),
                  fsave->get_submatrix(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact()));
    f->copy_block(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt(),
                  fsave->get_submatrix(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt()));
  }

  data_ = fill_block<2,complex<double>>(f->get_conjg(), {0,0}, blocks_);
  h1_   = fill_block<2,complex<double>>(h1->get_conjg(), {0,0}, blocks_);

  // print out the Fock matrix and terminate when preparing for external RDM runs
  if (info_->external_rdm() == "noref") {
    stringstream ss; ss << scientific << setprecision(15);
    for (int i = 0; i != nact*2; ++i) {
      for (int j = 0; j != nact*2; ++j)
        ss << f->element(j+(nclosed+ncore)*2, i+(nclosed+ncore)*2) << " ";
      ss << endl;
    }
    ofstream fs("FOCKMAT");
    fs << ss.str();
    throw Termination("Fock matrix has been dumped in FOCKMAT");
  }
}

template<>
void MOFock<double>::init() {
  // for simplicity, I assume that the Fock matrix is formed at once (may not be needed).
  const int ncore   = info_->ncore();
  const int nclosed = info_->nclosed() - ncore;
  assert(nclosed >= 0);
  const int nocc    = info_->nocc();
  const int nact    = info_->nact();
  const int nbasis  = coeff_->ndim();

  const auto df=info_->geom()->df();
  shared_ptr<Matrix> weighted;
  if (nact) {
    Matrix tmp(nact, nact);
    copy_n(info_->rdm1_av()->data(), tmp.size(), tmp.data());
    tmp.sqrt();
    tmp.scale(1.0/sqrt(2.0));
    weighted=coeff_->slice_copy(ncore+nclosed,nocc);
    *weighted *= tmp;
  }
  // The reference energy needs the uncorrected closed Fock. Keep the
  // active diagonal correction separate from both it and the MO Fock.
  shared_ptr<Matrix> closed, cfock;
  shared_ptr<const Matrix> fock1;
  auto host=[&]() {
    const auto* packed=df ? host_triangle(stage_,*df) : nullptr;
    casopt::ScopedPackedDFGuard guard(packed);
    closed=info_->hcore()->copy();
    if (ncore+nclosed)
      closed=make_shared<Fock<1>>(info_->geom(),info_->hcore(),nullptr,coeff_->slice(0,ncore+nclosed),false,true);
    cfock=closed->copy();
    shared_ptr<const Matrix> full=closed;
    if (nact) {
      full=make_shared<Fock<1>>(info_->geom(),closed,nullptr,weighted,false,true);
      const Index act(ncore+nclosed,ncore+nclosed,nact,0);
      const auto half=white_half(*df,*coeff_,act,packed);
      *cfock -= *half->form_2index(half,0.5);
    }
    // A failed reference calculation must not publish a partial Fock.
    fock1=std::move(full);
  };
#ifdef BAGEL_CUDA
  const auto& cfg=smith_opt::active_config();
  if (gpu::Caspt2Device::df() && info_->method()=="caspt2" &&
      (!info_->grad() || (df && !df->block().empty())) &&
      smith_opt::local_rma_active(cfg) && df && nact && ncore+nclosed>0) {
    const auto start=chrono::steady_clock::now();
    auto* transfer=casopt::PT2Handoff::current();
    if (transfer && transfer->packed.ready && transfer->packed.device &&
        transfer->packed.owner_df==df.get() && transfer->packed.n==nbasis &&
        size_t(transfer->packed.q)==df->naux())
      stage_.packed=&transfer->packed;
    const size_t budget=smith_opt::mib_to_bytes_clamped(cfg.gpu_device_mib);
    size_t bytes=0;
    double worst=0.,relative=0.;
    int checked=0,failed=0,absolute=0;
    string reason="none";
    try {
      const double *raw=nullptr,*metric=nullptr;
      if (!stage_.packed) {
        if (df->block().size()!=1 || df->block(0)->astart() || df->block(0)->asize()!=df->naux() ||
            df->nbasis0()!=size_t(nbasis) || df->nbasis1()!=size_t(nbasis) || !df->data2())
          throw runtime_error("df_layout");
        raw=df->block(0)->data();
        metric=df->data2()->data();
      }
      if (df->naux()>INT_MAX || nocc>nbasis || nocc>int(coeff_->mdim()))
        throw runtime_error("dimensions");
      auto engine=make_shared<gpu::Caspt2Fock>(df->naux(),nbasis,ncore+nclosed,nact,raw,metric,
          stage_.packed ? stage_.packed->device.get() : nullptr,budget);
      auto dc=make_shared<Matrix>(nbasis,nbasis), da=dc->clone(), dh=dc->clone();
      vector<double> white;
      if (cfg.gpu_verify && raw)
        white.resize(casopt::PackedWhitenedDF::packed_bytes(df->naux(),nbasis)/sizeof(double));
      engine->build(coeff_->data(),weighted->data(),info_->hcore()->data(),dc->data(),da->data(),dh->data(),
                    white.empty() ? nullptr : white.data());
      bytes=engine->peak_bytes();
      if (!white.empty()) {
        // Check the raw -> white preparation separately, then give both
        // CPU and CUDA the identical whitened tensor for operator audits.
        auto p=make_shared<casopt::PackedWhitenedDF>();
        p->build(*df);
        double aa=0.,bb=0.,dd=0.;
        for (size_t i=0;i<white.size();++i) {
          const double u=white[i],v=p->L_tri[i];
          aa+=u*u; bb+=v*v; dd+=(u-v)*(u-v);
        }
        const double err=sqrt(dd),scale=sqrt(max(aa,bb));
        const bool bad=!isfinite(aa+bb+dd) || err>1.e-12*max(1.,scale);
        printf("CASPT2_GPU_WHITE checked=1 failed=%d abs_fallback=%d max_abs=%.12e max_rel=%.12e\n",
            int(bad),int(!bad && err>1.e-12*scale),err,scale ? err/scale : 0.);
        if (bad) { ++failed; throw runtime_error("verification"); }
        p->L_tri=std::move(white);
        stage_.audit_white=std::move(p);
      }
      if (cfg.gpu_verify) host();
      auto inspect=[&](const Matrix& val,const shared_ptr<const Matrix>& ref) {
        double aa=0.,bb=0.,dd=0.;
        for (size_t i=0;i<val.size();++i) {
          const double u=val.data()[i],v=ref ? ref->data()[i] : u;
          aa+=u*u; bb+=v*v; dd+=(u-v)*(u-v);
        }
        if (!isfinite(aa+bb+dd)) throw runtime_error("nonfinite");
        if (!ref) return;
        ++checked;
        const double err=sqrt(dd),scale=sqrt(max(aa,bb));
        worst=max(worst,err);
        relative=max(relative,scale ? err/scale : 0.);
        if (err>1.e-12*max(1.,scale)) ++failed;
        else if (err>1.e-12*scale) ++absolute;
      };
      inspect(*dc,closed);
      inspect(*da,fock1);
      inspect(*dh,cfock);
      if (failed) throw runtime_error("verification");
      stage_.engine=std::move(engine);
      closed=std::move(dc);
      fock1=std::move(da);
      cfock=std::move(dh);
    } catch (const std::exception& e) {
      reason=e.what();
      if (reason=="nonfinite") ++failed;
      for (char& ch:reason) if (isspace(static_cast<unsigned char>(ch))) ch='_';
    }
    printf("CASPT2_GPU_FOCK backend=%s source=%s host_ao=%d bytes=%zu checked=%d failed=%d abs_fallback=%d "
           "max_abs=%.12e max_rel=%.12e seconds=%.6f reason=%s\n",
           stage_.engine ? "cuda" : "cpu",stage_.packed ? "casscf" : "host",int(!df->block().empty()),
           bytes,checked,failed,absolute,worst,relative,chrono::duration<double>(chrono::steady_clock::now()-start).count(),reason.c_str());
  }
#endif
  if (!stage_.engine && !fock1) host();
  // K2ext uses the Fock engine's own half transform. Gradients retain raw
  // host AO integrals for recovery and, in audit mode, the host triangle.
  if (info_->grad() && stage_.packed) stage_.packed->device.reset();
  core_energy_=0.;
  if (ncore+nclosed) {
    shared_ptr<const Matrix> den=coeff_->form_density_rhf(ncore+nclosed);
    core_energy_=(*den * (*info_->hcore()+*closed)).trace() * 0.5;
  }

  // if closed/virtual orbitals are present, we diagonalize the fock operator within this subspace
  const Matrix forig = *coeff_ % *fock1 * *coeff_;
  VectorB eig(nbasis);
  auto newcoeff = coeff_->copy();
  if (nclosed > 1) {
    shared_ptr<Matrix> fcl = forig.get_submatrix(0, 0, ncore+nclosed, ncore+nclosed);
    fcl->diagonalize(eig);
    if (stage_.engine) stage_.rotation=fcl;
    newcoeff->copy_block(0, 0, nbasis, ncore+nclosed, newcoeff->slice(0, ncore+nclosed) * *fcl);
  }
  const int nvirt   = info_->nvirt();
  const int nvirtall = nvirt+info_->nfrozenvirt();
  if (nvirtall > 1) {
    shared_ptr<Matrix> fvirt = forig.get_submatrix(nocc, nocc, nvirtall, nvirtall);
    fvirt->diagonalize(eig);
    newcoeff->copy_block(0, nocc, nbasis, nvirtall, newcoeff->slice(nocc, nocc+nvirtall) * *fvirt);
    if (info_->nfrozenvirt() > 0) {
      cout << "       - Truncating virtual orbitals: " << setw(20) << setprecision(10) << eig[nvirt] << endl;
      newcoeff = newcoeff->slice_copy(0, nocc+nvirt);
    }
  }

  // **** CAUTION **** updating the coefficient
  coeff_ = newcoeff;
  auto f  = make_shared<Matrix>(*coeff_ % *fock1 * *coeff_);
  auto h1 = make_shared<Matrix>(*coeff_ % *cfock * *coeff_);

  if (info_->block_diag_fock()) {
    cout << "  * Removing off-diagonal blocks of the (nonrel) Fock matrix" << endl;
    if (to_lower(info_->method()) == "casa")
      cout << "    CAS/A with these blocks neglected is equivalent to partially contracted NEVPT2." << endl;
    auto fsave = f->copy();
    f->zero();
    const int nc = 1;
    assert(f->ndim() == f->mdim() && f->ndim() == nc * info_->nocc() + nc * info_->nvirt());
    f->copy_block(0, 0, nc*info_->nclosed(), nc*info_->nclosed(), fsave->get_submatrix(0, 0, nc*info_->nclosed(), nc*info_->nclosed()));
    f->copy_block(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact(), fsave->get_submatrix(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact()));
    f->copy_block(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt(), fsave->get_submatrix(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt()));
  }

  data_ = fill_block<2,double>(f, {0,0}, blocks_);
  h1_   = fill_block<2,double>(h1, {0,0}, blocks_);

  // print out the Fock matrix and terminate when preparing for external RDM runs
  if (info_->external_rdm() == "noref") {
    stringstream ss; ss << scientific << setprecision(15);
    for (int i = 0; i != nact; ++i) {
      for (int j = 0; j != nact; ++j)
        ss << f->element(j+nclosed+ncore, i+nclosed+ncore) << " ";
      ss << endl;
    }
    ofstream fs("FOCKMAT");
    fs << ss.str();
    throw Termination("Fock matrix has been dumped in FOCKMAT");
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explict instantiation at the end of the file
template class bagel::SMITH::K2ext<double>;
template class bagel::SMITH::K2ext<complex<double>>;
template class bagel::SMITH::MOFock<double>;
template class bagel::SMITH::MOFock<complex<double>>;
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#endif

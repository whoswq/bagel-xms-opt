// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/df/deferred_df.h>
#include <src/df/cuda/resident_df.h>
#include <src/wfn/reference.h>
#include <src/mat1e/overlap.h>
#include <src/util/f77.h>
#include <openssl/sha.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace bagel {
namespace gpu {
CasDFLease abcd_lease(const double*, const double*, const double*, int, int, double, double, bool);
}
namespace abcd {

inline std::string digest(const double* x, size_t count) {
  unsigned char hash[SHA256_DIGEST_LENGTH];
  if (!SHA256(reinterpret_cast<const unsigned char*>(x), count*sizeof(double), hash))
    throw std::runtime_error("ABCD input hashing failed");
  std::ostringstream s;
  for (unsigned char h : hash) s << std::hex << std::setfill('0') << std::setw(2) << int(h);
  return s.str();
}

// Real, single-rank research fixture. Replace raw B by W B and data2 by I.
// Later raw and packed transforms then use one consistent auxiliary basis.
class Fit final : public detail::LocalFit {
 public:
  explicit Fit(const Geometry& g) : detail::LocalFit(g.nbasis(),g.naux(),g.atoms(),g.aux_atoms(),
                                                   g.overlap_thresh(),false,0.,false) {
    if (block_.size()!=1 || nindex1_!=nindex2_ || !naux_ ||
        block_[0]->size()!=size_t(naux_)*nindex1_*nindex2_)
      throw std::runtime_error("ABCD needs a local complete DF tensor");
    std::cout << "ABCD_INPUT n=" << nindex1_ << " naux=" << naux_
              << " J_sha256=" << digest(data2_->data(),data2_->size())
              << " B_sha256=" << digest(block_[0]->data(),block_[0]->size()) << std::endl;
  }

  std::shared_ptr<DFDist> device(double cutoff, double fraction, bool spectral) const {
    auto id = std::make_shared<Matrix>(naux_,naux_);
    id->unit();
    auto lease = gpu::abcd_lease(block_[0]->data(), data2_->data(), id->data(),
                                 nindex1_,naux_,cutoff,fraction,spectral);
    return std::make_shared<gpu::ResidentDF>(std::move(lease),std::move(id));
  }

  void host(double cutoff, bool spectral) {
    const int n=nindex1_, q=naux_, tile=2048;
    VectorB eig(q);
    data2_->diagonalize(eig);
    const size_t qq = size_t(q)*q;
    double* const v = data2_->data();
    std::vector<double> d(q);
    int rank=0;
    for (int j=0; j<q; ++j) {
      const bool keep=eig[j]>cutoff;
      rank+=keep;
      if (spectral) {
        d[j] = keep ? 1./std::sqrt(eig[j]) : 0.;
      } else {
        const double s=keep ? 1./std::sqrt(std::sqrt(eig[j])) : 0.;
        blas::scale_n(s,data2_->element_ptr(0,j),q);
      }
    }
    if (!rank) throw std::runtime_error("Empty ABCD metric");
    std::cout << "ABCD_METRIC side=cpu rank=" << rank << " naux=" << q
              << " method=" << (spectral ? "spectral_split" : "Dsyev/Dgemm/Dgemm") << std::endl;
    const int bits=(53-int(std::ceil(std::log2(q))))/2;
    auto split=[&](const double* x,double* hi,double* lo,int step) {
      double peak=0.;
      for (int i=0; i<q; ++i) peak=std::max(peak,std::abs(x[size_t(i)*step]));
      const double f=peak ? std::ldexp(1.,std::min(1023,bits-1-std::ilogb(peak))) : 1.;
      for (int i=0; i<q; ++i) {
        const size_t k=size_t(i)*step;
        hi[k]=std::nearbyint(x[k]*f)/f;
        lo[k]=x[k]-hi[k];
      }
    };
    std::vector<double> m(qq), mh, ml;
    if (!spectral) {
      dgemm_("N","T",q,q,q,1.,v,q,v,q,0.,m.data(),q);
      std::cout << "ABCD_SYMMETRIC sha256=" << digest(m.data(),m.size()) << std::endl;
    } else {
      mh.resize(qq);
      ml.resize(qq);
      #pragma omp parallel for
      for (int j=0;j<q;++j)
        for (int i=0;i<q;++i) m[i+size_t(q)*j] = v[j+size_t(q)*i];
      #pragma omp parallel for
      for (int i=0;i<q;++i) split(m.data()+i,mh.data()+i,ml.data()+i,q);
    }
    data2_->unit();
    data2_->localize();
    auto raw=block_[0]->data();
    const size_t nt=size_t(q)*tile, pairs=size_t(n)*(n+1)/2;
    std::vector<double> b(nt), l(nt), bh, bl, tail;
    std::vector<size_t> x(tile),y(tile);
    if (spectral) { bh.resize(nt); bl.resize(nt); tail.resize(nt); }
    size_t first=0;
    int width=0;
    for (int nu=0;nu<n;++nu) {
      for (int mu=0;mu<=nu;++mu) {
        x[width]=size_t(q)*(size_t(n)*nu+mu);
        y[width]=size_t(q)*(size_t(n)*mu+nu);
        std::copy_n(raw+x[width],q,b.data()+size_t(width)*q);
        if (++width<tile && first+width<pairs) continue;
        if (spectral) {
          #pragma omp parallel for
          for (int j=0;j<width;++j)
            split(b.data()+j*q,bh.data()+j*q,bl.data()+j*q,1);
          dgemm_("N","N",q,width,q,1.,mh.data(),q,bh.data(),q,0.,l.data(),q);
          dgemm_("N","N",q,width,q,1.,ml.data(),q,b.data(),q,0.,tail.data(),q);
          dgemm_("N","N",q,width,q,1.,mh.data(),q,bl.data(),q,1.,tail.data(),q);
          #pragma omp parallel for
          for (int j=0;j<width;++j)
            for (int i=0;i<q;++i) l[i+q*j]=(l[i+q*j]+tail[i+q*j])*d[i];
        } else {
          dgemm_("N","N",q,width,q,1.,m.data(),q,b.data(),q,0.,l.data(),q);
        }
        #pragma omp parallel for
        for (int j=0;j<width;++j) {
          std::copy_n(l.data()+j*q,q,raw+x[j]);
          if (x[j]!=y[j]) std::copy_n(l.data()+j*q,q,raw+y[j]);
        }
        first+=width;
        width=0;
      }
    }
    std::cout << "ABCD_WHITE sha256=" << digest(raw,block_[0]->size()) << std::endl;
  }
};

inline std::shared_ptr<Reference> prepare(std::shared_ptr<const Geometry> g,
                                          std::shared_ptr<const PTree> in) {
  const int n=g->nbasis(), occ=g->nele()/2;
  const bool gpu=in->get<bool>("casscf_opt.gpu.enabled",false);
  const bool spectral=in->get<bool>("abcd_spectral");
  if (g->df() || mpi__->size()!=1 || g->nele()%2 || !g->spherical())
    throw std::runtime_error("ABCD needs deferred single-rank spherical closed-shell DF");
  auto c=std::make_shared<Coeff>(g);
  std::ifstream f(in->get<std::string>("abcd_mo"),std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(c->data()),c->size()*sizeof(double)) || f.peek()!=EOF)
    throw std::runtime_error("Invalid ABCD RHF orbitals");
  Overlap s(g);
  Matrix id(n,n);
  id.unit();
  const double defect=(*c % s * *c - id).rms();
  if (!(defect<=1.e-10)) throw std::runtime_error("Invalid ABCD RHF orbital orthogonality");
  std::cout << "ABCD_MO sha256=" << digest(c->data(),c->size())
            << " orthogonality_rms=" << std::scientific << defect << std::fixed << std::endl;
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open("snapshots/overlap.bin",std::ios::binary);
  out.write(reinterpret_cast<const char*>(s.data()),s.size()*sizeof(double));
  out.close();
  const auto start=std::chrono::steady_clock::now();
  auto fit=std::make_shared<Fit>(*g);
  if (gpu)
    DeferredDF::publish(*g,fit->device(g->overlap_thresh(),in->get<double>("casscf_opt.gpu.memory_fraction"),
                                       spectral));
  else {
    fit->host(g->overlap_thresh(),spectral);
    DeferredDF::publish(*g,fit);
  }
  std::cout << "ABCD_PREPARE seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
            << std::endl;
  const double energy=in->get<double>("abcd_energy");
  return std::make_shared<Reference>(g,c,occ,0,n-occ,std::vector<double>{energy});
}
}  // namespace abcd
}  // namespace bagel

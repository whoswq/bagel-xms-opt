// SPDX-License-Identifier: GPL-3.0-or-later
// Export the audited, semicanonical CSF columns without round-tripping the
// wavefunction through the serialization format used by older consumers.
#include <src/global.h>
#include <src/util/cuda/options.h>
#include <src/scf/hf/cuda/job.h>
#include <src/wfn/active_guess/active_guess.h>
#include <src/multi/casscf/cassecond.h>
#include <src/df/df.h>
#include <src/util/archive.h>
#include <src/mat1e/hcore.h>
#include <fstream>
#include <iomanip>

using namespace bagel;
using namespace std;

extern "C" int native_reference(const char* input, const char* output, const char* xms) try {
  static_variables();
  const auto blocks = gpu::resolve_blocks(*make_shared<PTree>(string(input))->get_child("bagel"));
  if (blocks->size()!=4) throw invalid_argument("expected four standard CASSCF blocks");
  auto it = blocks->begin();
  const auto mol=*it++, hf=*it++, avas=*it++, cas=*it;
  if (avas->get<string>("title")!="active_guess" || cas->get<string>("title")!="casscf" ||
      cas->get<string>("ci_basis")!="csf" || cas->get<int>("nspin",0)!=0 ||
      cas->get<bool>("conv_ignore",false) || cas->get<int>("maxiter",1)<1)
    throw invalid_argument("a converged singlet CSF reference is required");
  gpu::RHFJob rhf(*blocks,*mol->get_child("gpu"));
  const auto geom=rhf.geometry(mol);
  shared_ptr<const Matrix> fock, overlap;
  const auto reference=rhf.compute(hf,geom,nullptr,&fock,&overlap);
  const auto guess=active_guess::generate(*avas,*reference,*fock,overlap.get());
  auto solver=make_shared<CASSecond>(active_guess::casscf_input(*cas,*guess),geom,guess);
  solver->compute();
  const auto roots=solver->fci()->csf_roots();
  const auto c=solver->coeff();
  if (!roots || roots->mdim()!=solver->energy().size() || !solver->fci()->has_fci_max_rms())
    throw runtime_error("missing audited native CSF columns");
  ofstream file;
  file.exceptions(ios::failbit|ios::badbit);
  file.open(output,ios::binary);
  const int64_t dims[]={int64_t(c->ndim()),int64_t(c->mdim()),solver->nclosed(),
                        solver->nact(),avas->get<int>("nelec"),int64_t(roots->ndim()),int64_t(roots->mdim())};
  file.write("BGROOT1\n",8);
  file.write(reinterpret_cast<const char*>(dims),sizeof(dims));
  file.write(reinterpret_cast<const char*>(solver->energy().data()),sizeof(double)*roots->mdim());
  file.write(reinterpret_cast<const char*>(c->data()),sizeof(double)*c->size());
  file.write(reinterpret_cast<const char*>(roots->data()),sizeof(double)*roots->size());
  file.close();
  cout<<"CSF_NATIVE rows="<<roots->ndim()<<" roots="<<roots->mdim()<<endl;
  // A separate optional archive is consumed only by the stock SMITH comparator.
  if (xms && *xms) {
    auto ref=solver->conv_to_ref();
    OArchive archive{string(xms)};
    archive << ref;
  }
  return 0;
} catch (const exception& e) {
  cerr<<"CSF_REFERENCE_ERROR "<<e.what()<<endl;
  return 1;
}

using Consumer=int (*)(int,int,double,const double*,const double*,const double*);
// AO integrals are borrowed only during the callback. The reader needs no
// CI archive. Keep the integral setup outside both post-CASSCF timers.
extern "C" int native_ao(const char* input, Consumer consume) try {
  static_variables();
  const auto blocks=make_shared<PTree>(string(input))->get_child("bagel");
  const auto geom=make_shared<Geometry>(*blocks->begin());
  const auto df=geom->df();
  const int n=geom->nbasis();
  if (!df || !df->data2() || df->block().size()!=1 ||
      df->block(0)->asize()!=df->naux() || df->block(0)->b1size()!=n || df->block(0)->b2size()!=n)
    throw runtime_error("expected one local AO DF block");
  const auto h=Hcore(geom);
  return consume(n,df->naux(),geom->nuclear_repulsion(),h.data(),df->block(0)->data(),df->data2()->data());
} catch (const exception& e) {
  cerr<<"CSF_AO_ERROR "<<e.what()<<endl;
  return 1;
}

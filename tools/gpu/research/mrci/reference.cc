// SPDX-License-Identifier: GPL-3.0-or-later
// Private-format bridge for reference.py. The table-free columns live outside
// the stock CIWfn archive. Never project or materialize determinant vectors.
#include <src/global.h>
#include <src/util/cuda/options.h>
#include <src/scf/hf/cuda/job.h>
#include <src/wfn/active_guess/active_guess.h>
#include <src/multi/casscf/cassecond.h>
#include <src/multi/casscf/cuda/ci/capacity.h>
#include <src/multi/casscf/cuda/ci/paths.h>
#include <src/ci/fci/native_csf/table_free.h>
#include <src/df/df.h>
#include <src/mat1e/hcore.h>
#include <src/mat1e/overlap.h>
#include <src/util/archive.h>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>

using namespace bagel;
using namespace std;

namespace {
constexpr uint64_t archive_version = 0x4247435346523031ULL;

template<typename T>
void put(ofstream& out, const T* values, size_t count) {
  if (count > size_t(numeric_limits<streamsize>::max()) / sizeof(T))
    throw overflow_error("CSF export exceeds stream capacity");
  out.write(reinterpret_cast<const char*>(values), count * sizeof(T));
}

void prepare(const PTree& input, int frozen, ofstream& out, bool save_archive) {
  const auto blocks = gpu::resolve_blocks(*input.get_child("bagel"));
  if (blocks->size()!=4)
    throw invalid_argument("Expected molecule, hf, active_guess and casscf blocks");
  auto it = blocks->begin();
  const auto mol=*it++, hf=*it++, avas=*it++, cas=*it;
  const int active=avas->get<int>("nact"), ne=avas->get<int>("nelec");
  if (hf->get<string>("title")!="hf" || avas->get<string>("title")!="active_guess" ||
      cas->get<string>("title")!="casscf" || cas->get<string>("ci_basis")!="csf" ||
      cas->get<int>("nspin",0)!=0 || active<4 || active>16 || ne!=active || ne%2)
    throw invalid_argument("Direct CSF requires a half-filled singlet with 4 to 16 active orbitals");
  if (cas->get<bool>("conv_ignore",false) || hf->get<bool>("conv_ignore",false) ||
      cas->get<int>("maxiter",1)<1 || !cas->get<bool>("casscf_opt.gpu.enabled",false) ||
      cas->get<string>("casscf_opt.gpu.precision","")!="fast")
    throw invalid_argument("Direct CSF requires a converged GPU CASSCF");
  gpu::RHFJob rhf(*blocks,*mol->get_child("gpu"));
  const auto geom = rhf.geometry(mol);
  shared_ptr<const Matrix> fock, overlap;
  auto ref = rhf.compute(hf,geom,nullptr,&fock,&overlap);
  const auto guess = active_guess::generate(*avas,*ref,*fock,overlap.get());
  if (frozen<0 || frozen>guess->nclosed())
    throw invalid_argument("Frozen orbital count exceeds the closed space");
  gpu::plan::EnergyScope scope(gpu::plan::EnergyConsumer::final);
  auto solver = make_shared<CASSecond>(active_guess::casscf_input(*cas,*guess),geom,guess);
  solver->compute();
  const auto r = solver->conv_to_ref();
  const auto ci = r->ciwfn();
  const auto c = r->coeff();
  const auto roots = native_csf::table_free_roots(ci);
  if (!roots || ci->civectors() || !solver->fci()->has_fci_max_rms() ||
      !isfinite(solver->fci()->last_fci_max_rms()) || !ci->det() ||
      r->nact()!=active || ci->det()->nelea()+ci->det()->neleb()!=ne ||
      !r->rdm1_av() || !r->rdm2_av() || r->nstate()!=ci->nstates())
    throw runtime_error("Missing audited direct singlet CSF reference");

  // Use the same AO Hamiltonian and DF factors as the converged reference.
  const auto df = geom->df();
  const int n=geom->nbasis(), q=geom->naux();
  if (!df || !df->data2() || df->block().size()!=1 || df->block(0)->asize()!=q ||
      df->block(0)->b1size()!=n || df->block(0)->b2size()!=n || !r->hcore() ||
      df->data2()->ndim()!=q || df->data2()->mdim()!=q)
    throw runtime_error("Expected a complete host AO DF block. Disable GPU DF reuse and pipeline.");
  const auto s = Overlap(geom);
  const double enuc = geom->nuclear_repulsion();
  const int64_t dims[]={n,q,int64_t(c->mdim()),r->nclosed(),r->nact(),r->nvirt(),
                        ne,int64_t(roots->size()/r->nstate()),r->nstate()};
  put(out,dims,9);
  const double angstrom = mol->get<bool>("angstrom",false) ? 1.0 : au2angstrom__;
  put(out,&angstrom,1);
  put(out,&enuc,1);
  put(out,r->energy().data(),r->nstate());
  put(out,c->data(),c->size());
  put(out,roots->data(),roots->size());
  put(out,r->hcore()->data(),r->hcore()->size());
  put(out,s.data(),s.size());
  put(out,df->data2()->data(),df->data2()->size());
  put(out,df->block(0)->data(),size_t(q)*n*n);
  const gpu::guga::PathSet<16> graph(active,ne);
  if (graph.csf.size()!=size_t(dims[7])) throw runtime_error("Inconsistent GUGA dimension");
  put(out,graph.csf.data(),graph.csf.size());

  if (save_archive) {
    OArchive archive("reference");
    archive << archive_version << frozen << r << *roots;
  }
  cout << "DIRECT_CSF roots=" << r->nstate() << " rows=" << graph.csf.size()
       << " electrons=" << ne << " frozen=" << frozen << " det_vectors=0" << endl;
}

} // namespace

int main(int argc,char** argv) try {
  if (argc!=3) throw invalid_argument("Run this driver via reference.py");
  static_variables();
  if (mpi__->world_size()!=1) throw invalid_argument("Direct CSF export requires one MPI rank");
  gpu::plan::DirectCsfScope direct;
  const PTree input(string("input.json"));
  if (ifstream("data.bin") || ifstream("reference.archive"))
    throw invalid_argument("Use a clean working directory via reference.py");
  ofstream out;
  out.exceptions(ios::badbit|ios::failbit);
  out.open("data.bin",ios::binary);
  const string mode(argv[1]);
  if (mode=="prepare" || mode=="prepare-npz")
    prepare(input,stoi(argv[2]),out,mode=="prepare");
  else throw invalid_argument("Unsupported reference task for this build");
  out.close();
  return 0;
} catch (const exception& error) {
  cerr << "CSF_REFERENCE_ERROR " << error.what() << endl;
  return 1;
}

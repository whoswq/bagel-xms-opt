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
#ifdef COMPILE_SMITH
#include <src/smith/smith.h>
#include <src/smith/caspt2/CASPT2.h>
#include <chrono>
#include <iomanip>
#ifdef BAGEL_CUDA
#include <cuda_runtime_api.h>
#endif
#endif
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

void prepare(const PTree& input, int frozen, ofstream& out, const string& mode) {
  const auto blocks = gpu::resolve_blocks(*input.get_child("bagel"));
  if (blocks->size()!=4)
    throw invalid_argument("Expected molecule, hf, active_guess and casscf blocks");
  auto it = blocks->begin();
  const auto mol=*it++, hf=*it++, avas=*it++, cas=*it;
  const int active=avas->get<int>("nact"), ne=avas->get<int>("nelec");
  if (hf->get<string>("title")!="hf" || avas->get<string>("title")!="active_guess" ||
      cas->get<string>("title")!="casscf" || cas->get<string>("ci_basis")!="csf" ||
      cas->get<int>("nspin",0)!=0 || active<2 || active>16 || ne<2 || ne>2*active || ne%2)
    throw invalid_argument("Expected 2-16 active orbitals and an even singlet occupation");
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

  // Analytic response differentiates a Cholesky factor of the AO metric.
  // It rebuilds both DF tensors and can leave the reference DF on device.
  const bool orbitals_only = mode == "prepare-orbitals";
  const auto df = geom->df();
  const int n=geom->nbasis(), q=geom->naux();
  if (!r->hcore() || q<=0) throw runtime_error("Expected AO Hamiltonian and auxiliary basis");
  if (!orbitals_only && (!df || !df->data2() || df->block().size()!=1 || df->block(0)->asize()!=q ||
      df->block(0)->b1size()!=n || df->block(0)->b2size()!=n ||
      df->data2()->ndim()!=q || df->data2()->mdim()!=q))
    throw runtime_error("Expected a complete host AO DF block. Disable GPU DF reuse and pipeline.");
  const auto s = Overlap(geom);
  const double enuc = geom->nuclear_repulsion();
  const int64_t dims[]={n,q,int64_t(c->mdim()),r->nclosed(),r->nact(),r->nvirt(),
                        ne,int64_t(roots->size()/r->nstate()),r->nstate()};
  if (roots->size()!=size_t(dims[7])*r->nstate()) throw runtime_error("Invalid CSF root dimensions");
  put(out,dims,9);
  const double angstrom = mol->get<bool>("angstrom",false) ? 1.0 : au2angstrom__;
  put(out,&angstrom,1);
  put(out,&enuc,1);
  put(out,r->energy().data(),r->nstate());
  put(out,c->data(),c->size());
  put(out,roots->data(),roots->size());
  put(out,r->hcore()->data(),r->hcore()->size());
  put(out,s.data(),s.size());
  if (!orbitals_only) {
    put(out,df->data2()->data(),df->data2()->size());
    put(out,df->block(0)->data(),size_t(q)*n*n);
  }
  const gpu::guga::PathSet<16> graph(active,ne);
  if (graph.csf.size()!=size_t(dims[7])) throw runtime_error("Inconsistent GUGA dimension");
  put(out,graph.csf.data(),graph.csf.size());

  if (mode=="prepare") {
    OArchive archive("reference");
    archive << archive_version << frozen << r << *roots;
  }
  cout << "DIRECT_CSF roots=" << r->nstate() << " rows=" << graph.csf.size()
       << " electrons=" << ne << " frozen=" << frozen << " det_vectors=" << int(bool(ci->civectors())) << endl;
}

#ifdef COMPILE_SMITH
void xms(const PTree& input, const string& prefix, ofstream& out) {
  const auto job = input.get_child("smith");
  if (job->get<string>("method")!="caspt2" || job->get<string>("ci_basis")!="csf" ||
      !job->get<bool>("convergence_throw",true) || job->get<int>("maxiter",1)<1)
    throw invalid_argument("Expected a converged CSF XMS-CASPT2 energy");
  auto roots = make_shared<vector<double>>();
  shared_ptr<Reference> r;
  int frozen;
  {
    IArchive archive(prefix);
    uint64_t version;
    archive >> version;
    if (version!=archive_version) throw runtime_error("Expected a direct CSF research archive");
    archive >> frozen >> r >> *roots;
  }
  if (!r || !r->ciwfn() || r->ciwfn()->civectors() || !r->rdm1_av() || !r->rdm2_av() ||
      !r->geom()->df() || r->nstate()<2 || frozen!=job->get<int>("ncore") ||
      frozen<0 || frozen>r->nclosed())
    throw invalid_argument("Inconsistent CSF archive or frozen orbital count");
  const auto ci = native_csf::with_table_free_roots(r->ciwfn(),roots);
  auto ref = make_shared<Reference>(r->geom(),r->hcore(),r->coeff(),r->nclosed(),r->nact(),
      r->nvirt(),r->energy(),r->rdm1(),r->rdm2(),r->rdm1_av(),r->rdm2_av(),ci);
  ref->set_eig(r->eig());
  ref->set_occup(r->occup());
  cout << "DIRECT_CSF roots=" << ci->nstates() << " rows=" << roots->size()/ci->nstates()
       << " frozen=" << frozen << " det_vectors=0" << endl;
  // This is the reference actually read by the restart. Report all digits
  // so that paired runs can compare it with the independent AO export.
  const auto precision = cout.precision(numeric_limits<double>::max_digits10);
  cout << "XMS_CAS_ROOTS";
  for (int i=0;i<ref->nstate();++i) cout << " " << ref->energy()[i];
  cout << setprecision(precision) << endl;
  // Time only the work after archive import, including SMITH setup.
#ifdef BAGEL_CUDA
  if (cudaDeviceSynchronize()!=cudaSuccess) throw runtime_error("GPU synchronization before SMITH failed");
#endif
  const auto start = chrono::steady_clock::now();
  Smith model(job,ref->geom(),ref);
  model.compute();
#ifdef BAGEL_CUDA
  if (cudaDeviceSynchronize()!=cudaSuccess) throw runtime_error("GPU synchronization after SMITH failed");
#endif
  const double seconds = chrono::duration<double>(chrono::steady_clock::now()-start).count();
  const auto digits = cout.precision(12);
  cout << "TIMED_XMS seconds=" << seconds << setprecision(digits) << endl;
  const auto algo = dynamic_pointer_cast<const SMITH::CASPT2::CASPT2>(model.algo());
  if (!algo) throw runtime_error("Missing XMS-CASPT2 solver");
  const auto rotation = algo->msrot();
  const int64_t states = ref->nstate();
  if (!rotation || rotation->ndim()!=states || rotation->mdim()!=states)
    throw runtime_error("Missing total XMS rotation");
  put(out,&states,1);
  for (int i=0;i<states;++i) {
    const double energy = algo->energy(i);
    put(out,&energy,1);
  }
  put(out,rotation->data(),rotation->size());
}
#endif
} // namespace

int main(int argc,char** argv) try {
  if (argc!=3) throw invalid_argument("Run this driver via reference.py");
  static_variables();
  if (mpi__->world_size()!=1) throw invalid_argument("Direct CSF export requires one MPI rank");
  const string mode(argv[1]);
  gpu::plan::DirectCsfScope direct;
  const PTree input(string("input.json"));
  if (ifstream("data.bin") || ifstream("reference.archive"))
    throw invalid_argument("Use a clean working directory via reference.py");
  ofstream out;
  out.exceptions(ios::badbit|ios::failbit);
  out.open("data.bin",ios::binary);
  if (mode=="prepare" || mode=="prepare-npz" || mode=="prepare-orbitals")
    prepare(input,stoi(argv[2]),out,mode);
#ifdef COMPILE_SMITH
  else if (mode=="xms") xms(input,argv[2],out);
#endif
  else throw invalid_argument("Unsupported reference task for this build");
  out.close();
  return 0;
} catch (const exception& error) {
  cerr << "CSF_REFERENCE_ERROR " << error.what() << endl;
  return 1;
}

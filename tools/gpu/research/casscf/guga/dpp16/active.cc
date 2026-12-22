// SPDX-License-Identifier: GPL-3.0-or-later
// Reproduce RHF and AVAS using the CPU library, with no CI table dependency.
#include <src/global.h>
#include <src/ci/fci/mofile.h>
#include <src/wfn/active_guess/select.h>
#include <src/util/math/matop.h>

using namespace bagel;
using namespace std;

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  static_variables();
  const auto jobs=PTree(string(argv[1])).get_child("bagel");
  if (jobs->size()!=3) return 2;
  auto it=jobs->begin();
  const auto mol=*it, hf=*++it, guess=*++it;
  const auto geom=make_shared<Geometry>(mol,Geometry::DFSetup::Build,0);
  shared_ptr<const Matrix> fock;
  RHF rhf(hf,geom);
  rhf.compute(&fock);
  if (!fock) throw runtime_error("RHF failed");
  const auto ref=rhf.conv_to_ref();
  const auto& c=*ref->coeff();
  const Matrix f=c % *fock * c;
  const auto proj=active_guess::project(*guess,*ref);
  const int n=guess->get<int>("nact"),occ=ref->nclosed(),start=occ-n/2;
  if (n!=guess->get<int>("nelec") || n%2 || n<2 || n>16 || start<0)
    throw runtime_error("Expected a half-filled singlet");
  const auto avas=active_guess::select(proj,f,occ,n/2,n/2,guess->get<double>("threshold"));
  const auto coeff=make_shared<Matrix>(c*avas.rotation);
  // external_rdm loads ref.archive. Preserve the exact gauge of this
  // AVAS selection rather than reconstructing it in a second RHF run.
  const auto selected=make_shared<const Reference>(geom,make_shared<const Coeff>(*coeff),
                                                   start,n,coeff->mdim()-start-n);
  OArchive archive("ref");
  archive << selected;
  Jop op(ref,start,start+n,coeff,false);
  const double core=geom->nuclear_repulsion()+op.core_energy();
  const int p=n*(n+1)/2;
  cout<<"active_input n="<<n<<" ao="<<geom->nbasis()<<" core_orbitals="<<start
      <<" candidates="<<avas.occupied_candidates<<","<<avas.virtual_candidates
      <<" offset="<<setprecision(17)<<core<<endl;
  ofstream out("active.bin",ios::binary);
  out.exceptions(ios::failbit | ios::badbit);
  out.write(reinterpret_cast<const char*>(&core),8);
  out.write(reinterpret_cast<const char*>(op.mo1e_ptr()),8*p);
  out.write(reinterpret_cast<const char*>(op.mo2e_ptr()),8*p*p);
}

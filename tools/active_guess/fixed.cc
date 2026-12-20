// SPDX-License-Identifier: GPL-3.0-or-later
// Offline harness. Raw MO imports are deliberately outside the BAGEL dispatcher.
#include <src/global.h>
#include <src/scf/hf/rhf.h>
#include <src/wfn/active_guess/select.h>
#include <src/util/math/matop.h>

using namespace bagel;
using namespace std;

void write_matrix(const char* path, const Matrix& value) {
  ofstream out(path,ios::binary);
  out.exceptions(ios::failbit | ios::badbit);
  out.write(reinterpret_cast<const char*>(value.data()),value.size()*sizeof(double));
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  static_variables();
  const auto job = PTree(string(argv[1])).get_child("bagel");
  auto it = job->begin();
  const auto mol = *it, hf = *++it, input = *++it;
  const bool archived = argc == 3;
  auto geom = make_shared<Geometry>(mol,archived ? Geometry::DFSetup::Defer : Geometry::DFSetup::Build,0);
  shared_ptr<const Reference> ref;
  shared_ptr<const Matrix> fock;
  if (archived) {
    const int n = geom->nbasis(), occ = geom->nele()/2;
    auto c = make_shared<Coeff>(geom);
    ifstream in(argv[2],ios::binary);
    if (!in.read(reinterpret_cast<char*>(c->data()),c->size()*sizeof(double)) || in.peek() != EOF)
      throw runtime_error("Incorrect archived MO size");
    ref = make_shared<Reference>(geom,c,occ,0,n-occ);
    // The PySCF archive contains no energies. Neither active block needs
    // energy ordering. Only the irrelevant inactive/external gauges are free.
    fock = make_shared<Matrix>(n,n);
  } else {
    RHF rhf(hf,geom);
    rhf.compute(&fock);
    if (!fock) throw runtime_error("RHF did not converge");
    ref = rhf.conv_to_ref();
  }
  const auto& c = *ref->coeff();
  const Matrix f = c % *fock * c;
  const auto p = active_guess::project(*input,*ref);
  const int no = input->get<int>("nelec")/2, nv = input->get<int>("nact")-no;
  const auto s = active_guess::select(p,f,ref->nclosed(),no,nv,input->get<double>("threshold",0.2));
  if (archived && (s.occupied_candidates != no || s.virtual_candidates != nv))
    throw runtime_error("Archived test requires exact AVAS ranks");
  write_matrix("rhf.bin",c);
  write_matrix("fock.bin",f);
  write_matrix("targets.bin",p.raw);
  write_matrix("rotation.bin",s.rotation);
  write_matrix("orbitals.bin",c * s.rotation);
}

// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/wfn/active_guess/active_guess.h>
#include <src/wfn/active_guess/select.h>
#include <src/mat1e/overlap.h>
#include <src/util/math/matop.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <numeric>

using namespace std;
using namespace bagel;
using namespace bagel::active_guess;

namespace {
using Clock = chrono::steady_clock;

double orthogonality(Matrix gram) {
  gram.add_diag(-1.);
  return gram.norm();
}

double square(double x) { return x*x; }

// The labels written into JSON are internal identifiers composed solely of
// fixed strings and integer indices. No input strings are interpolated.
void leading(ostream& log, ostream& json, const Matrix& coefficients, int j,
             const vector<string>& labels = {}) {
  vector<int> order(coefficients.ndim());
  iota(order.begin(),order.end(),0);
  const int count = min(3,int(order.size()));
  partial_sort(order.begin(),order.begin()+count,order.end(),[&](int a, int b){
    return abs(coefficients(a,j)) > abs(coefficients(b,j));
  });
  json << '[';
  for (int k = 0; k < count; ++k) {
    const int i = order[k];
    const double weight = square(coefficients(i,j));
    const string label = labels.empty() ? to_string(i+1) : labels[i];
    log << " " << label << "=" << weight;
    if (k) json << ',';
    if (labels.empty()) json << "{\"mo\":" << i+1;
    else json << "{\"ao\":\"" << label << "\"";
    json << ",\"weight\":" << weight << "}";
  }
  json << ']';
}

void report(const string& path, const Reference& guess, const Projections& p, const Selection& s,
            int occ, int open, double threshold, double error, double rotation_error, double density_error,
            Clock::time_point start) {
  const auto& u = s.rotation;
  const int first = guess.nclosed(), end = first+guess.nact();
  const Matrix projected = p.all % u;
  const Matrix character = p.valence % u;
  // Matrix products may be collective in a ScaLAPACK build.
  if (mpi__->rank() != 0) return;
  const double seconds = chrono::duration<double>(Clock::now()-start).count();
  ostringstream log, json;
  log << setprecision(9) << "  ACTIVE_GUESS nclosed=" << first << " active_occ=" << occ-first
      << " active_vir=" << end-occ << " external=" << guess.nvirt() << " threshold=" << threshold
      << " candidates=" << s.occupied_candidates << "/" << s.virtual_candidates << '\n';
  json << setprecision(17) << "{\n  " << (open ? "\"nopen\":1, \"rohf_energy\":" : "\"rhf_energy\":") << guess.energy(0)
       << ", \"nelec\":" << 2*(occ-first)-open << ", \"nact\":" << guess.nact()
       << ", \"nclosed\":" << first << ", \"active_occupied\":" << occ-first
       << ", \"active_virtual\":" << end-occ << ", \"external\":" << guess.nvirt()
       << ",\n  \"threshold\":" << threshold << ", \"occupied_candidates\":" << s.occupied_candidates
       << ", \"virtual_candidates\":" << s.virtual_candidates
       << ",\n  \"orthogonality_error\":" << error << ", \"rotation_error\":" << rotation_error
       << ", \"density_error\":" << density_error << ", \"seconds\":" << seconds
       << ",\n  \"orbitals\":[\n";
  for (int j = 0; j < int(u.mdim()); ++j) {
    const bool active = j >= first && j < end;
    if (!active && path.empty()) continue;
    const bool fill = s.sources[j] == "frontier_fill";
    double weight = 0.;
    for (size_t i = 0; i < projected.ndim(); ++i) weight += square(projected(i,j));
    if (!isfinite(weight)) throw runtime_error("active_guess: nonfinite projection");
    if (j) json << ",\n";
    json << "    {\"mo\":" << j+1 << ",\"occupation\":" << guess.occup()[j]
         << ",\"energy\":" << guess.eig()[j] << ",\"weight\":" << weight
         << ",\"source\":\"" << s.sources[j] << "\",\"auto_filled\":" << (fill ? "true" : "false")
         << ",\"leading_mos\":";
    ostringstream line;
    line << setprecision(7) << "    MO " << j+1 << (j < occ ? " occ " : " vir ") << s.sources[j]
         << " weight=" << weight << " energy=" << guess.eig()[j] << (open ? " ROHF" : " RHF");
    leading(line,json,u,j);
    if (active) {
      json << ",\"valence_overlaps\":";
      line << (p.has_working_ao ? " AO" : " MINAO");
      leading(line,json,character,j,p.valence_labels);
      log << line.str() << '\n';
    }
    json << "}";
  }
  json << "\n  ]\n}\n";
  log << "  ACTIVE_GUESS orthogonality_error=" << error << " rotation_error=" << rotation_error
      << " density_error=" << density_error << " seconds=" << seconds << '\n';
  cout << log.str() << flush;
  if (!path.empty()) {
    ofstream file(path);
    file << json.str();
    file.close();
    if (!file) throw runtime_error("active_guess: cannot write diagnostics to " + path);
  }
}
} // namespace

shared_ptr<const Reference> active_guess::generate(const PTree& input, const Reference& rhf,
                                                   const Matrix& fock, const Matrix* overlap) {
  const auto start = Clock::now();
  const int open = rhf.coeffB() ? 1 : 0;
  if (!rhf.coeff() || rhf.nstate() != 1 || !isfinite(rhf.energy(0)) ||
      (!open && rhf.nact()) || (open && (rhf.noccA() != rhf.noccB()+1 ||
      rhf.nact() != rhf.noccA() || !rhf.rdm1())))
    throw runtime_error("active_guess requires a closed-shell RHF or doublet ROHF reference");
  if (open) {
    const auto occupations = rhf.rdm1(0);
    for (int i=0; i<rhf.noccA(); ++i)
      if (!(abs(occupations->element(i,i) - (i < rhf.noccB() ? 2. : 1.)) < 1.e-8))
        throw runtime_error("active_guess: nonintegral ROHF natural occupations");
  }
  const int ne = input.get<int>("nelec"), nact = input.get<int>("nact");
  const int occ = open ? rhf.noccA() : rhf.nclosed(), nmo = rhf.coeff()->mdim();
  const int active_occ = ne/2 + open;
  if (ne <= 0 || ne%2 != open || active_occ > occ || nact < active_occ || nact-active_occ > nmo-occ)
    throw runtime_error("active_guess: CAS must fit the occupied and virtual spaces and match the HF spin");
  const int closed = occ-active_occ;
  if (input.get_child_optional("active") ||
      (input.get_child_optional("nclosed") && input.get<int>("nclosed") != closed))
    throw runtime_error("active_guess: manual active or conflicting nclosed");
  const double threshold = input.get_child_optional("threshold") ? input.get<double>("threshold") : 0.2;
  if (!(threshold >= 0. && threshold <= 1.)) throw runtime_error("active_guess: threshold outside [0,1]");
  const auto& c = *rhf.coeff();
  if (fock.ndim() != c.ndim() || fock.mdim() != c.ndim() || !isfinite(fock.norm()) || !isfinite(c.norm()))
    throw runtime_error("active_guess: invalid RHF coefficients or Fock matrix");

  const auto p = project(input,rhf);
  const auto projected = Clock::now();
  const Matrix f = c % fock * c;
  const auto s = active_guess::select(p,f,occ,active_occ,nact-active_occ,threshold,open);
  const auto selected = Clock::now();
  auto rotated = make_shared<Coeff>(c * s.rotation);
  const Matrix fu = f * s.rotation;
  VectorB energies(nmo);
  for (int j = 0; j < nmo; ++j) {
    energies[j] = inner_product(fu.element_ptr(0,j),fu.element_ptr(0,j+1),s.rotation.element_ptr(0,j),0.);
    if (!isfinite(energies[j])) throw runtime_error("active_guess: nonfinite orbital energy");
  }
  const double rotation_error = orthogonality(s.rotation % s.rotation);
  const double error = overlap ? orthogonality(*rotated % *overlap * *rotated)
                               : orthogonality(*rotated % Overlap(rhf.geom()) * *rotated);
  const auto density = c.form_density_rhf(occ);
  double density_error = (*density - *rotated->form_density_rhf(occ)).norm();
  if (open && occ > open)
    density_error = max(density_error, (*c.form_density_rhf(occ-open) - *rotated->form_density_rhf(occ-open)).norm());
  if (!(rotation_error <= 1.e-12*sqrt(double(nmo))) || !isfinite(error) ||
      !(density_error <= 1.e-12*max(1.,density->norm())))
    throw runtime_error("active_guess: invalid rotation or change in HF density");

  auto guess = make_shared<Reference>(rhf.geom(),rhf.hcore(),rotated,closed,nact,nmo-closed-nact,rhf.energy());
  if (open) {
    VectorB occupations(nmo);
    fill_n(occupations.data(), occ-open, 2.);
    occupations[occ-1] = 1.;
    guess->set_occup(occupations);
  } else guess->set_occup(rhf.occup());
  guess->set_eig(energies);
  if (mpi__->rank() == 0) {
    ostringstream timing;
    timing << "  AVAS_TIMING backend=cpu projection=" << chrono::duration<double>(projected-start).count()
           << " select=" << chrono::duration<double>(selected-projected).count()
           << " rotation_checks=" << chrono::duration<double>(Clock::now()-selected).count()
           << " reused_overlap=" << bool(overlap);
    cout << timing.str() << endl;
  }
  const auto path = input.get<string>("diagnostics","");
  int failed = 0;
  try {
    report(path,*guess,p,s,occ,open,threshold,error,rotation_error,density_error,start);
  } catch (const exception&) {
    if (mpi__->size() == 1) throw;
    failed = 1;
  }
  if (mpi__->size() > 1) mpi__->allreduce(&failed,1);
  if (failed) throw runtime_error("active_guess: failed to report diagnostics " + path);
  return guess;
}

shared_ptr<PTree> active_guess::casscf_input(const PTree& input, const Reference& guess) {
  if (input.get_child_optional("active") || input.get<bool>("restart",false) ||
      !input.get<string>("external_rdm","").empty())
    throw runtime_error("active_guess: incompatible CASSCF active list, restart or external_rdm");
  auto out = make_shared<PTree>(input);
  auto match = [&](const string& key, int value) {
    if (input.get_child_optional(key) && input.get<int>(key) != value)
      throw runtime_error("active_guess: conflicting CASSCF " + key);
    out->put(key,value);
  };
  const int open = count(guess.occup().begin(),guess.occup().end(),1.);
  const int electrons = 2*count(guess.occup().begin(),guess.occup().end(),2.) + open;
  if (open) match("nspin",open);
  match("nclosed",guess.nclosed());
  match("nact",guess.nact());
  match("charge",int(guess.geom()->nele())-electrons);
  if (input.get_child_optional("nelec")) match("nelec",electrons-2*guess.nclosed());
  return out;
}

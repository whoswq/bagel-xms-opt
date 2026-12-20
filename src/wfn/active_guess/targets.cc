// SPDX-License-Identifier: GPL-3.0-or-later
#include <src/wfn/active_guess/targets.h>
#include <src/integral/os/overlapbatch.h>
#include <src/mat1e/mixedbasis.h>
#include <src/mat1e/overlap.h>
#include <src/util/math/matop.h>
#include <src/util/string_util.h>

using namespace std;
using namespace bagel;
using namespace bagel::active_guess;

namespace {
#include "minao.inc"

using Direction = array<double,3>;

Direction normalized(Direction d) {
  const double length = hypot(hypot(d[0], d[1]), d[2]);
  if (!isfinite(length) || length < 1.e-12)
    throw runtime_error("active_guess: degenerate direction, bond or plane");
  for (double& x : d) x /= length;
  return d;
}

int index_of(const Geometry& geom, int atom) {
  if (atom < 1 || atom > geom.natom())
    throw runtime_error("active_guess: atom index out of range (indices start at 1)");
  return atom-1;
}

Direction bond(const Geometry& geom, int a, int b) {
  const auto from = geom.atoms(index_of(geom,a));
  const auto to = geom.atoms(index_of(geom,b));
  Direction d;
  for (int i = 0; i < 3; ++i)
    d[i] = to->position(i) - from->position(i);
  return normalized(d);
}

Direction normal(const PTree& t, const Geometry& geom) {
  if (bool(t.get_child_optional("normal")) == bool(t.get_child_optional("plane")))
    throw runtime_error("active_guess: pi needs exactly one of normal or plane");
  if (t.get_child_optional("normal")) return normalized(t.get_array<double,3>("normal"));
  const auto p = t.get_array<int,3>("plane");
  const auto a = bond(geom,p[0],p[1]), b = bond(geom,p[0],p[2]);
  return normalized({{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}});
}

vector<int> centers(const PTree& t, const Geometry& geom) {
  const bool single = bool(t.get_child_optional("atom"));
  const bool list = bool(t.get_child_optional("atoms"));
  const bool by_element = bool(t.get_child_optional("element"));
  if (single + list + by_element != 1)
    throw runtime_error("active_guess: specify exactly one of atom, atoms or element");
  vector<int> out;
  if (single) out.push_back(t.get<int>("atom"));
  else if (list) out = t.get_vector<int>("atoms");
  else {
    const auto element = to_lower(t.get<string>("element"));
    for (int i = 0; i < geom.natom(); ++i)
      if (to_lower(geom.atoms(i)->name()) == element) out.push_back(i+1);
  }
  if (out.empty()) throw runtime_error("active_guess: no atoms selected");
  for (int i : out) index_of(geom,i);
  return out;
}

// Only valence shells at the original coordinates. Atom normalizes both the
// primitives and contractions using the same conventions as the working AOs.
struct ValenceBasis : Molecule {
  vector<int> first;
  vector<string> labels;

  explicit ValenceBasis(const Geometry& geom) : first(geom.natom(), -1) {
    spherical_ = geom.spherical();
    aux_merged_ = false;
    for (int i = 0; i < geom.natom(); ++i) {
      const auto atom = geom.atoms(i);
      const int z = atom->atom_number();
      if (z < 1 || z > 18 || atom->use_ecp_basis()) continue;
      first[i] = labels.size();
      const string prefix = to_string(i+1) + "/" + to_string(z <= 2 ? 1 : z <= 10 ? 2 : 3);
      vector<tuple<string,vector<double>,vector<double>>> shells;
      for (const auto& radial : minao[z]) {
        vector<double> exp, coef;
        for (const auto& p : radial) {
          exp.push_back(p.first);
          coef.push_back(p.second);
        }
        if (shells.empty()) labels.push_back(prefix+"s");
        else for (const auto& p : {"px","py","pz"}) labels.push_back(prefix+p);
        shells.emplace_back(shells.empty() ? "s" : "p", exp, coef);
      }
      atoms_.push_back(make_shared<Atom>(spherical_, atom->name(), atom->position(), shells));
    }
    common_init1();
  }

  int offset_of(const Geometry& geom, int atom, bool need_p) const {
    const int i = index_of(geom,atom);
    if (first[i] < 0 || (need_p && minao[geom.atoms(i)->atom_number()].size() < 2))
      throw runtime_error("active_guess: missing MINAO valence function on atom " + to_string(atom));
    return first[i];
  }

  vector<double> hybrid(const Geometry& geom, int atom, const Direction& d, const string& h) const {
    const int s = offset_of(geom,atom,h != "1s");
    vector<double> v(nbasis());
    if (h == "1s" && geom.atoms(atom-1)->atom_number() == 1) {
      v[s] = 1.;
      return v;
    }
    const int n = h == "p" ? 0 : h == "sp" ? 1 : h == "sp2" ? 2 : h == "sp3" ? 3 : -1;
    if (n < 0) throw runtime_error("active_guess: invalid hybrid " + h);
    v[s] = n ? sqrt(1./(n+1)) : 0.;
    for (int j = 0; j < 3; ++j) v[s+1+j] = d[j] * sqrt(1.-v[s]*v[s]);
    return v;
  }
};

struct Builder {
  const Geometry& geom;
  const ValenceBasis& basis;
  vector<vector<double>> columns;
  vector<Target> targets;

  void add(const string& label, Role role, vector<double> v) {
    columns.push_back(std::move(v));
    targets.push_back({label,role});
  }

  void parse(const PTree& t) {
    const auto type = to_lower(t.get<string>("type"));
    // In particular, a misspelled hybrid must not select a default instead.
    for (const auto& field : t) {
      const auto key = field->key();
      if (key == "type" || key == "atom" || key == "atoms" || key == "element") continue;
      if ((type == "ao" && key == "orbital") ||
          (type == "pi" && (key == "plane" || key == "normal")) ||
          (type == "lone_pair" && (key == "direction" || key == "hybrid")) ||
          (type == "sigma" && key == "hybrid")) continue;
      throw runtime_error("active_guess: unexpected keyword " + key + " for " + type);
    }
    const auto ids = centers(t,geom);
    if (type == "sigma") {
      if (ids.size() != 2 || !t.get_child_optional("atoms"))
        throw runtime_error("active_guess: sigma needs two atoms");
      array<string,2> h;
      for (int i = 0; i < 2; ++i)
        h[i] = geom.atoms(ids[i]-1)->atom_number() == 1 ? "1s" : "sp3";
      if (auto x = t.get_child_optional("hybrid")) {
        if (x->size()) h = t.get_array<string,2>("hybrid");
        else h.fill(x->data());
      }
      const int a = ids[0], b = ids[1];
      auto plus = basis.hybrid(geom,a,bond(geom,a,b),h[0]);
      auto minus = plus;
      auto other = basis.hybrid(geom,b,bond(geom,b,a),h[1]);
      for (size_t j = 0; j < plus.size(); ++j) {
        plus[j] += other[j];
        minus[j] -= other[j];
      }
      const string pair = "(" + to_string(a) + "," + to_string(b) + ")";
      add("sigma"+pair, Role::Occupied, std::move(plus));
      add("sigma*"+pair, Role::Virtual, std::move(minus));
    } else if (type == "lone_pair") {
      if (!t.get_child_optional("atom")) throw runtime_error("active_guess: lone_pair needs one atom");
      const auto h = t.get<string>("hybrid","p");
      if (h == "1s") throw runtime_error("active_guess: lone_pair requires a directed hybrid");
      add("lone_pair("+to_string(ids[0])+")", Role::Occupied,
          basis.hybrid(geom,ids[0],normalized(t.get_array<double,3>("direction")),h));
    } else if (type == "pi") {
      const auto d = normal(t,geom);
      for (int i : ids)
        add("pi("+to_string(i)+")", Role::Screen, basis.hybrid(geom,i,d,"p"));
    } else if (type == "ao") {
      const auto orbital = to_lower(t.get<string>("orbital"));
      for (int i : ids) {
        basis.offset_of(geom,i,false);
        const string label = to_string(i)+"/"+orbital;
        const auto found = find(basis.labels.begin(),basis.labels.end(),label);
        if (found == basis.labels.end()) throw runtime_error("active_guess: unavailable valence AO "+label);
        vector<double> v(basis.nbasis());
        v[found-basis.labels.begin()] = 1.;
        add("ao("+label+")",Role::Screen,std::move(v));
      }
    } else throw runtime_error("active_guess: unknown target type " + type);
  }
};
} // namespace

Projections active_guess::project(const PTree& input, const Reference& rhf) {
  const auto geom = rhf.geom();
  auto basis = make_shared<ValenceBasis>(*geom);
  Builder b{*geom,*basis,{},{}};
  const auto list = input.get_child("targets");
  for (const auto& t : *list) b.parse(*t);
  const int count = b.targets.size();
  if (!count) throw runtime_error("active_guess: empty targets");

  // Same geometry throughout. Do not use the cross-geometry transport path.
  Matrix valence = *rhf.coeff() % MixedBasis<OverlapBatch>(basis,geom);
  Matrix t(basis->nbasis(),count);
  vector<int> screened;
  for (int j = 0; j < count; ++j) {
    copy_n(b.columns[j].data(),t.ndim(),t.element_ptr(0,j));
    if (b.targets[j].role == Role::Screen) screened.push_back(j);
  }
  Matrix metric = t % Overlap(basis) * t;
  Matrix raw = valence * t;
  for (int j = 0; j < count; ++j) {
    if (!(metric(j,j) > 1.e-12)) throw runtime_error("active_guess: zero target " + b.targets[j].label);
    const double scale = 1./sqrt(metric(j,j));
    for (size_t i = 0; i < raw.ndim(); ++i) raw(i,j) *= scale;
    for (int i = 0; i < count; ++i) {
      metric(i,j) *= scale;
      metric(j,i) *= scale;
    }
    if (!(raw.slice_copy(j,j+1)->norm() > 1.e-10))
      throw runtime_error("active_guess: target outside RHF space " + b.targets[j].label);
  }
  // AVAS in factored form, B = C^T S_AO,target S_target^(-1/2).
  // Named directions only enter the full diagnostic projector.
  Matrix inverse(metric);
  if (!inverse.inverse_half(1.e-10)) throw runtime_error("active_guess: linearly dependent targets");
  Matrix all = raw * inverse;
  shared_ptr<Matrix> screen;
  if (screened.size() == size_t(count)) screen = all.copy();
  else if (!screened.empty()) {
    Matrix m(screened.size(),screened.size()), r(raw.ndim(),screened.size());
    for (size_t j = 0; j < screened.size(); ++j) {
      copy_n(raw.element_ptr(0,screened[j]),raw.ndim(),r.element_ptr(0,j));
      for (size_t i = 0; i < screened.size(); ++i) m(i,j) = metric(screened[i],screened[j]);
    }
    if (!m.inverse_half(1.e-10)) throw runtime_error("active_guess: dependent AO or pi targets");
    screen = make_shared<Matrix>(r * m);
  }
  return {std::move(b.targets),std::move(basis->labels),std::move(valence),std::move(raw),std::move(all),screen};
}

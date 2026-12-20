#!/usr/bin/env python3
"""Emit a diagnostic RHF translation unit for an independent CPU spectral reference.

The regular CPU DF tensor and geometry are read-only. Only compensated_df=true
changes in this separate executable. Never link this object into production.
"""
from pathlib import Path

root = Path(__file__).resolve().parents[3] / 'src/scf/hf'


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError(f'Unexpected compensated CPU implementation: {key}')
    return s.replace(key, value)


def source():
    cc = (root/'rhf.cc').read_text()
    header = (root/'compensated_df.h').read_text().replace('#pragma once', '')
    header = replace(header, 'std::vector<double> high_, low_;', '''std::vector<double> high_, low_;
  std::vector<double> vectors_, weights_;''')
    header = replace(header, 'std::shared_ptr<const DFDist> df)',
                     'std::shared_ptr<const DFDist> df, const Geometry& geom)')
    header = replace(header, '    const auto m = df->data2()->data();', '''
    // Recover the unmodified two-center integral, independent of the GPU.
    struct Metric : DFDist {
      Metric(const Geometry& g, std::vector<double>& vectors, std::vector<double>& weights)
          : DFDist(g.nbasis(), g.naux()) {
        std::vector<std::shared_ptr<const Shell>> shells;
        for (const auto& atom : g.aux_atoms())
          shells.insert(shells.end(), atom->shells().begin(), atom->shells().end());
        compute_2index(shells, g.overlap_thresh(), false);
        VectorB eig(g.naux());
        data2_->diagonalize(eig);
        weights.resize(g.naux());
        for (int i = 0; i < g.naux(); ++i)
          weights[i] = eig[i] > g.overlap_thresh() ? 1./std::sqrt(eig[i]) : 0.;
        vectors.assign(data2_->data(), data2_->data()+data2_->size());
      }
    } metric(geom, vectors_, weights_);
    std::vector<double> transposed(high_.size());
    for (int j = 0; j < q_; ++j)
      for (int i = 0; i < q_; ++i)
        transposed[i+size_t(q_)*j] = vectors_[j+size_t(q_)*i];
    const auto m = transposed.data();''')
    header = replace(header, 'dst[i] += tail[i];',
                     'dst[i] = (dst[i] + tail[i])*weights_[i%q_];')
    header = replace(header, '    whiten(tmp.data(), rho->data(), 1);', '''
    // Apply W^T to the projected charge. Never apply W twice.
    #pragma omp parallel for
    for (int i = 0; i < q_; ++i) {
      long double sum = 0.;
      for (int k = 0; k < q_; ++k)
        sum += (long double)vectors_[i+size_t(k)*q_]*weights_[k]*tmp[k];
      rho->data()[i] = double(sum);
    }''')
    cc = replace(cc, '#include <src/scf/hf/compensated_df.h>', header)
    cc = replace(cc, 'CompensatedDF reference(df);', 'CompensatedDF reference(df, *geom_);')
    return replace(cc, 'CPU RHF compensated DF reference',
                   'CPU RHF compensated DF reference (spectral, CPU eigensolver)')


if __name__ == '__main__':
    print(source())

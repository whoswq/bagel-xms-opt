// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>

namespace bagel { namespace cc {

// Upper bound for additional tensor and staging storage, excluding BLAS internals.
std::size_t triples_host_bytes(int o, int v);

// Closed-shell (T) correction, in Eh. Host arrays use C order, chemist's
// integrals, and active orbital energies [occupied, virtual]. fov[ia] may
// be null for a canonical HF reference. A zero budget uses available VRAM.
double triples(int o, int v, const double* eps, const double* t1, const double* t2,
               const double* ovov, const double* ovoo, const double* ovvv,
               const double* fov, bool gpu, std::size_t device_bytes, bool& used_gpu,
               double fraction = .90, int device = 0);

} }

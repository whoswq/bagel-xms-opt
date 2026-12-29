// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <src/wfn/reference.h>
#include <src/util/input/input.h>

#include <future>
namespace bagel { namespace gpu {struct Blas;} namespace cc {
using Startup=std::shared_future<std::shared_ptr<gpu::Blas>>;
struct EomResult;
void report_eom(const EomResult&,double,const char*);
std::shared_ptr<gpu::Blas> prepare_cuda(int device);
double energy(const PTree&, const Reference&, const Matrix& fock, Startup* task=nullptr);
} }

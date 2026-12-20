#!/usr/bin/env python3
"""Load a common tensor on GPU or reconstruct it with CPU spectral compensation."""
import argparse
from pathlib import Path
import sys

ABCD = Path(__file__).resolve().parents[2]/'abcd'
sys.path.insert(0,str(ABCD))
from generate import dispatch, replace

header = (ABCD/'prepare.h').read_text()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cpu',action='store_true')
if parser.parse_args().cpu:
    # The CPU control independently regenerates its integrals. Exclude
    # the GPU-only white.cu study hook so the production DF object can link.
    start = header.index('  if (gpu)\n    DeferredDF::publish')
    end = header.index('    fit->host(',start)
    header = header[:start] + '  if (gpu) throw std::runtime_error("CPU control only");\n  {\n' + header[end:]
    print(replace(dispatch(), '#include "prepare.h"', header.replace('#pragma once','')))
    sys.exit(0)
start = header.index('  auto fit=std::make_shared<Fit>(*g);')
stop = header.index('  std::cout << "ABCD_PREPARE',start)
header = header[:start]+r'''
  if (!gpu || !spectral) throw std::runtime_error("Expected GPU solver and a spectral DF file");
  const size_t q=g->naux();
  const size_t rows=size_t(n)*(n+1)/2;
  auto identity=std::make_shared<Matrix>(q,q);
  identity->unit();
  gpu::check(cudaSetDevice(0));
  auto storage=std::make_shared<gpu::Buffer<>>(q*rows);
  std::ifstream tensor(in->get<std::string>("common_df"),std::ios::binary|std::ios::ate);
  if (!tensor || size_t(tensor.tellg())!=sizeof(double)*q*n*n)
    throw std::runtime_error("Wrong DF file size");
  std::vector<double> panel(n*q);
  for (size_t i=0;i<size_t(n);++i) {
    const size_t bytes=(i+1)*q*sizeof(double);
    tensor.seekg(i*n*q*sizeof(double));
    if (!tensor.read(reinterpret_cast<char*>(panel.data()),bytes))
      throw std::runtime_error("Incomplete DF file");
    gpu::check(cudaMemcpy(storage->p+q*i*(i+1)/2,panel.data(),bytes,cudaMemcpyHostToDevice));
    gpu::device_traffic().h2d+=bytes;
  }
  gpu::CasDFLease lease;
  lease.owner=storage;
  lease.raw=storage->p;
  lease.whitened=true;
  lease.n=n;
  lease.q=q;
  DeferredDF::publish(*g,std::make_shared<gpu::ResidentDF>(std::move(lease),std::move(identity)));
''' + header[stop:]
print('#include <src/util/cuda/runtime.cuh>')
print(replace(dispatch(), '#include "prepare.h"', header.replace('#pragma once','')))

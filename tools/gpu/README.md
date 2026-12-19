# Single-GPU molecular DF-RHF

This optional backend runs real closed-shell single-point energies with a single MPI rank. The default build and ordinary inputs use the existing CPU path. A subsequent DF-CASSCF step uses the CPU. Gradients, restarts, periodic calculations, magnetic fields, Cartesian bases and other multi-method jobs remain outside this backend's scope.

**Accuracy status.** Water passes the strict energy gate in all tested storage modes. The [RHF checks](research/README.md) also cover two unresolved cases. A water dimer fails a Fock comparison with the default GPU metric, and the TPE monomer fails the energy comparison with the packed CPU reference. Treat the backend as experimental.

## RHF implementation

| Responsibility | Location |
| --- | --- |
| SCF iteration, density, DIIS, energy, convergence and CPU Fock | [scf/hf/rhf.cc](../../src/scf/hf/rhf.cc) |
| Optional Fock, residual and orbital solve interface | [scf/hf/rhf_backend.h](../../src/scf/hf/rhf_backend.h) |
| CUDA input validation, host DF policy, SCF adapter and verification | [scf/hf/cuda](../../src/scf/hf/cuda/) |
| Device-resident RHF orbitals, density, DIIS and eigensolves | [scf/hf/cuda/resident.cu](../../src/scf/hf/cuda/resident.cu) |
| Integral descriptors, Rys table generation, screening and one-, two- and three-center kernels | [integral/cuda](../../src/integral/cuda/) |
| Storage planner, whitening, J/K contractions and fused Fock pipeline | [df/cuda](../../src/df/cuda/) |
| Deferred host DF construction and publication | [df/deferred_df.h](../../src/df/deferred_df.h) |
| Device buffers, cuBLAS handle, error checks and transfer counters | [util/cuda](../../src/util/cuda/) |

The dispatcher accepts CUDA only through `molecule.gpu.enabled`. A CPU-only build rejects an explicit CUDA request. The internal `_gpu` key is reserved. Ordinary `RHF` instances retain their CPU constructors and serialized state. By default the CUDA adapter shares the CPU SCF loop. It can supply both the overlap and core matrices. Supplying only one is an error. The CPU gradient path still builds a `Fock<1>` and retains its half transform.

Only an explicitly selected integral provider can defer host DF. Pending three-center blocks stay private until the worker team finishes. An exception invalidates the pending fit. The geometry then exposes no partial blocks. The normal host DF check applies again after RHF.

The [build rules](../../src/Makefile.am) compile the integral kernels, DF backend, and resident SCF as separate CUDA objects. Ozaki II helpers remain in `src/gpu`. Use separate build directories for each configuration. Rebuild the SCF library and the executable together after changing a backend interface.

## Build and run

Use the repository's normal MPI, MKL and Boost setup, Python 3.8+ for the generators, and a CUDA toolkit with nvcc, libcudart and cuBLAS. The example compiles for the visible GPU. Adjust NVCCFLAGS for cross-compilation or a different host compiler. Keep the build and installation directories separate from CPU builds.

```sh
ENABLE_CUDA=1 NVCCFLAGS="-arch=native -ccbin=g++-12" \
  BUILD_DIR="$PWD/build-gpu" PREFIX="$PWD/install-gpu" \
  JOBS=8 bash scripts/build_local.sh
python3 tools/gpu/inputs.py runs
install-gpu/bin/BAGEL runs/tpe1-auto.json
```

The equivalent configure switch is `--enable-cuda`. Add this object under `molecule` in a two-block `molecule`, `hf` job with a `df_basis`.

```json
"gpu": {
  "enabled": true,
  "device": 0,
  "memory_fraction": 0.8,
  "df_storage": "auto",
  "integrals": true,
  "profile": true,
  "verify": false
}
```

The generated TPE HF block sets `thresh` to `1e-12` for the RMS orbital-gradient residual and `report_scf` to true for a full-precision convergence record on either backend. The input does not change BAGEL's overlap or primitive screening thresholds. The device index is relative to visible GPUs. The fraction is applied to free device memory after context and cuBLAS initialization to plan the main DF arrays and any resident SCF state. Leave headroom for library workspaces and shell metadata. The profile logs cumulative transfer bytes and the peak of tracked DF and SCF allocations, excluding one-electron work, the CUDA context and library internals.

## Optional Ozaki II backend

The [GEMMul8 library](https://github.com/RIKEN-RCCS/GEMMul8) implements [Ozaki Scheme II](https://arxiv.org/abs/2504.08009). The tested build uses CUDA 12.9, C++20 for the CUDA translation unit, and the INT8 backend with FP64 inputs and outputs. GEMMul8 auto-detects the first GPU reported by nvidia-smi. For heterogeneous systems or cross-compilation, set GPU_ARCH and the nvcc target to match the deployment GPU.

```sh
export CUDA_PATH=/path/to/cuda-12.9
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:${LD_LIBRARY_PATH:-}"
export NVCC="$CUDA_PATH/bin/nvcc"
export GEMMUL8_ROOT="$PWD/GEMMul8"
git clone https://github.com/RIKEN-RCCS/GEMMul8.git "$GEMMUL8_ROOT"
git -C "$GEMMUL8_ROOT" checkout d8d390125964c7f1c60d5f1e0e5d9656e5614852
NVCC_CCBIN=g++-12 make -C "$GEMMUL8_ROOT" -j8 BACKEND=cuda GPU_ARCH=auto \
  OPS="gemm syrk trmm" OZ2_BACKENDS=INT8 CORE_TYPES=double \
  CORE_UNDO_TRIPLES=double_double_double GEMM_TYPE_TRIPLES_REAL=d_d_d \
  GEMM_TYPE_TRIPLES_COMPLEX= SYRK_TYPE_PAIRS_REAL=d_d SYRK_TYPE_PAIRS_COMPLEX= \
  TRMM_TYPE_TRIPLES_REAL=d_d_d TRMM_TYPE_TRIPLES_COMPLEX= lib/libgemmul8.a
ENABLE_CUDA=1 NVCCFLAGS="-arch=native -ccbin=g++-12" LDFLAGS="-L$CUDA_PATH/lib64" \
  BUILD_DIR="$PWD/build-oz2" PREFIX="$PWD/install-oz2" bash scripts/build_local.sh
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=close
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE CUDA_VISIBLE_DEVICES=0
python3 -B tools/gpu/inputs.py runs
install-oz2/bin/BAGEL runs/tpe1-ozaki2.json
```

The configure options are `--enable-cuda --with-gemmul8="$GEMMUL8_ROOT"`. The library is optional. Set `gpu.ozaki2` to true to opt into the dense path. A request without library support or enough memory for the dense tensor and a complete occupied transform raises an error. The generated monomer also sets `gpu.reference_metric` to true. This uses the CPU two-center metric immediately, saving the redundant eigensolve for a basis known to lose rank. Other inputs keep the existing automatic rank check. Use the same MKL thread count and basis thresholds for all energy comparisons.

The Ozaki II path uses 18 moduli for whitening, 14 for the occupied transform, and 14 for the symmetric Gram update by default. The optional `gpu.ozaki2_exchange_moduli` changes the latter two together (12–20). The faster `tpe1-ozaki2-fast.json` fixture uses 12. Recheck the final energy for each new geometry and basis. It transposes the packed AO triangle into contiguous AO planes once, then mirrors the triangle. Auxiliary panels share a workspace sized by the library query and the free-memory budget. The Gram reduction uses at most 65,536 terms per segment. With D = 2 C Cᵀ the Coulomb projection uses 2 Σᵢμ H(P,i,μ) C(μ,i). The fractional atomic guess uses the supplied density. The last Coulomb contraction uses FP64 GEMV. See the [TPE accuracy notes](research/README.md).

### Pipelined DF-RHF

Use `python3 tools/gpu/inputs.py runs` and run `BAGEL runs/tpe1-pipeline.json` with the GEMMul8 build above. The fixture selects `gpu.pipeline=true`, 18/12/12 moduli, `gpu.reference_metric=true`, DIIS history 5 and a residual threshold of 1e-12. The pipeline is optional. It requires GPU integrals, Ozaki II and final-energy verification only. The original dense and FP64 modes remain available.

* In `auto` mode, the memory planner uses free VRAM times `gpu.memory_fraction`, the host memory headroom and measured copy throughput. Set the fraction to 0.26 to test the constrained case. `packed` requires all whitened planes on the GPU. `stream` forces all planes into host RAM. If even the combined budgets cannot hold the tensor, use the separate FP64 `direct` mode with both pipeline and Ozaki II disabled.
* `CUDA_PIPELINE` reports the number of active and resident entries, the host spill in bytes and the measured payload rates. `CUDA_CODEC` reports cached auxiliary planes, buffer size and the padded occupied width of a fused transform (`fused_cols`). In fused mode the buffer holds only the packed orbital coefficients and their exponents. `peak_df_bytes` excludes runtime and library allocations.
* The [benchmark guide](research/README.md) describes the optional shortened INT8 stride build. Ordinary GEMMul8 needs no patches for this pipeline.
* For fast INT8 with 12, 13 or 14 transform moduli and up to 4096 AOs, the adapter can use the pinned GEMMul8 3.5.7 checkout's internal scaling headers. It verifies the workspace size before writing residues directly. `CUDA_CODEC encoded_ld` reports the stride in elements. A zero stride selects the original expansion path.
* The 12-modulus RHF path reuses the initial row exponents. With the 3.5.7 internal headers, SM80+ code and sufficient shared memory, 256–4096 AOs and 17–96 occupied columns can use a fused INT8 half transform. It writes the reconstructed panel directly in Gram order. A separate lower-triangle Gram path handles 512–4096 AOs and 1024–65536 terms if scratch permits. Unsupported cases continue to use GEMMul8. See [single-card measurements](research/rhf_fusion.md).
* With limited VRAM, in-place prefetch generates screened three-center integrals during the CPU metric calculation. Registered host panels are prefetched ahead of local work.

### Experimental GPU Coulomb metric whitening

The optional `gpu.metric_inverse` selects the whitener. The default `cpu` keeps the existing CPU solver and its rank-deficiency fallback. For comparisons on identical two-center integrals, leave `gpu.reference_metric=true` and set `gpu.metric_inverse` to one of the following values.

| Value | Eigensolver | Reconstruction |
| --- | --- | --- |
| `fp64` | cuSOLVER FP64 | cuBLAS DSYRK |
| `ozaki2` | cuSOLVER FP64 | GEMMul8 SYRK, 18 moduli |
| `ozaki2_gemm` | cuSOLVER FP64 | GEMMul8 GEMM, 18 moduli |
| `projected_cholesky` | FP64 Cholesky and inverse subspace iteration | Nonsymmetric left whitener, pipeline only |

Use a CUDA build with cuSOLVER and GEMMul8 and set `gpu.integrals=true`. With `gpu.reference_metric=false` the GPU also evaluates the two-center integrals. The first three methods form a symmetric inverse square root with the CPU eigenvalue cutoff. All experimental methods keep the result on device and bypass the CPU projector fallback.

`projected_cholesky` requires `gpu.pipeline=true` and a build with cuSOLVER 11.4.3 or newer. It estimates the discarded subspace, checks residuals and tests the shifted metric for additional excluded directions. A rejected candidate falls back to `ozaki2_gemm`. The resulting factor is only valid for a single left whitening.

With `gpu.profile=true`, `CUDA_METRIC` reports source, method, cutoff, discarded count and phase timings in seconds. On eligible large standalone pipeline jobs, the GPU solve overlaps the CPU's AO orthogonalization. `CUDA metric wait and SCF setup` includes the remaining wait and SCF initialization. Do not add it to `total_s`.

**The TPE energy check fails for all four GPU modes.** Keep the default for reference calculations. See the [full eigensolver comparison](research/metric_inverse.md) and [projected Cholesky benchmark](research/metric_subspace.md).

### Device-resident SCF iterations

Set `gpu.resident_scf=true` on a standalone `molecule` → `hf` pipeline job with an atomic guess. The default is false. Reconfigure the GEMMul8 build with cuSOLVER available to the linker and `cusolverDn.h` on the nvcc include path. A request without this support fails explicitly.

```sh
python3 -B tools/gpu/inputs.py runs
install-oz2/bin/BAGEL runs/tpe1-resident.json
python3 -B tools/gpu/benchmark.py install-oz2/bin/BAGEL runs/water.json scf-check \
  --cpu-binary install-cpu/bin/BAGEL --repeat 1 --modes pipeline resident resident-stream
```

The host prepares the atomic density and AO orthogonalizer once. The TPE fixture also keeps BAGEL's CPU reference metric. The GPU diagonalizes the initial density, builds the initial Fock matrix and solves for the starting orbitals. Each iteration forms the density, J/K, Fock matrix, commutator, energy and residual norm on the GPU. The device solves the Pulay system with pivoted LU, extrapolates the Fock matrix, rotates the orbitals with cuSOLVER and rebuilds the density. The CPU schedules calls and reads scalar results and status codes. The final orbitals, eigenvalues and density are downloaded for the standard BAGEL reference and property routines.

The resident solver retains the DIIS Gram matrix when space permits. It updates only the column associated with the newest residual. Three square orbital products can use 18-modulus GEMMul8 when the full rank is at least 512, the device reports a single-to-double precision throughput ratio of at least 16, and the scratch fits within 1% of the device budget. Other shapes and devices use cuBLAS. The eigensolver still uses FP64. Check `CUDA_RESIDENT_SCF` for `orbital_moduli` and `incremental_diis`.

The memory planner reserves the SCF matrices, DIIS history and solver workspace before allocating DF planes. With `df_storage=auto`, the pipeline can keep part of the whitened tensor in host memory and prefetch it through two device buffers. Encoded panels use the remaining space. Set `memory_fraction=0.26` on the TPE fixture to exercise a tighter budget, or use `df_storage=stream` to put all whitened planes in host memory. The SCF state must still fit on the GPU. The [timing notes](research/README.md) distinguish the DF allocation budget from total device usage.

`CUDA_RESIDENT_SCF` reports the space reserved for the iteration. `CUDA_SCF_TRANSFERS` counts explicit transfers between the initial orbital solve and the final download, including streamed DF panels. It excludes library-internal transfers. The benchmark checks these counters and compares final energies. Iteration-by-iteration CPU Fock verification remains unavailable for the pipeline.

### Pipelined RHF followed by CASSCF

For a single-rank `molecule` → `hf` → `casscf` job, `gpu.overlap_cas_df` defaults to true. During GPU integral preparation and J/K calls, spare OpenMP threads compute the original BAGEL three-center integrals for CASSCF. The calling thread retains MPI and CUDA ownership. The full team remains available for CPU eigensolves. Any remaining tasks finish before the geometry exposes the host DF tensor.

This scheduling requires the RHF pipeline, CUDA integrals, `verify=false`, more than one OpenMP thread and no molecule `molden_file`. To run the original sequential setup, set `overlap_cas_df` to false in the molecule's `gpu` block. HF-only jobs skip this work. The `CUDA_HOST_DF` line reports the number of tasks finished during GPU calls, total tasks and the final wait in seconds. Budget host memory for the full raw tensor and metric even when the final wait is zero.

## Computation

The CUDA kernels take normalized contractions from BAGEL and specialize Cartesian recurrences and spherical transformations using the existing Rys tables. Supported orbital shells are s–d and fitting shells s–g. The GPU evaluates overlap, kinetic, point-nucleus attraction, the Coulomb metric and three-center ERIs in FP64. Use `integrals: false` for a CPU integral build followed by GPU J/K. This requires the full host tensor. The GPU one-electron kernels require the standard field-free all-electron Hamiltonian.

BAGEL computes the inverse square root on the CPU. If the metric loses rank at BAGEL's cutoff, the code repeats the two-center calculation using BAGEL's CPU routines to reproduce its sensitive projection. It logs this decision. AO orthogonalization runs on the CPU. By default the orbital solve, DIIS and convergence checks also run on the CPU.

With raw integrals B and metric V, the cached modes form L = V^(-1/2) B once. Each iteration contracts J = Lᵀ(L D) and K = Hᵀ H, where H(Qi,μ) = Σν L(Q,μν) C(ν,i). Atomic guesses use the original occupation weights. The final Fock matrix uses the total RHF density for J and one copy of the occupied projector for K.

| df_storage | Representation |
| --- | --- |
| dense | Full L on the GPU with strided batched occupied transforms |
| packed | One AO triangle on the GPU, expanded by auxiliary panel |
| stream | One AO triangle in host RAM, transferred by auxiliary panel |
| direct | Regenerate B in auxiliary panels for each occupied slice and again for J. Apply the complete metric across auxiliary panels |
| auto | Choose dense, packed, stream or direct in that order based on device and host memory estimates |

The design draws on [Wang et al., GPU density fitting in CASSCF](https://doi.org/10.1021/acs.jctc.5c02079) and [Song and Martínez, GPU tensor construction and AO sparsity](https://doi.org/10.1063/1.4948438). It retains the BAGEL DF equations and adds no THC factorization or distance cutoff.

## Validation

```sh
python3 -B -m unittest discover -s tools/gpu
python3 -B tools/gpu/check_dispatch.py install-cpu/bin/BAGEL install-gpu/bin/BAGEL runs/water.json
bash tools/gpu/research/build.sh build-gpu host-check check_deferred
OMP_NUM_THREADS=4 host-check/check_deferred runs/water.json
python3 tools/gpu/benchmark.py install-gpu/bin/BAGEL runs/water.json smoke \
  --repeat 1 --modes dense packed stream direct jk --verify
bash tools/gpu/research/build.sh build-oz2 study
python3 tools/gpu/benchmark.py install-oz2/bin/BAGEL runs/tpe1-ozaki2.json bench \
  --cpu-binary study/packed_cpu --repeat 1 --modes fp64 ozaki2
```

The host tests need a C++11 compiler. The dispatch test compares DF and non-DF runs with CUDA omitted and explicitly disabled. It also checks rejected inputs and nonconvergence. The deferred DF test checks cancellation, completion and agreement with the original CPU tensor without launching a downstream calculation. Run the benchmark with `--cpu-binary install-cpu/bin/BAGEL` to compare two separate builds. A nonzero process status or a BAGEL exception fails the run even when an energy was printed.

The script runs a CPU reference for the same molecule, retains all inputs and logs, and writes results.json with wall times, medians and accuracy counters. The jk case selects CPU integrals. The optional `--cpu-binary study/packed_cpu` selects the existing single-rank CPU PackedWhitenedDF path for the TPE reference. Verification additionally compares S, T, V, the raw metric, the full three-center tensor and every J/K/F against CPU results. It requires enough host memory for conventional DF and is intended for small cases. The default tolerance is max(1e-12 × max(norms), 1e-12). The TPE packed CPU and GPU energies currently fail this gate even with SCF residuals below 1e-12. See the [accuracy notes](research/README.md). An absolute-only pass increments abs_fallback. A failure, missing convergence record or missing requested backend fails the run.

The TPE fixtures are idealized propeller geometries with 50° ring twist, stacked at 6.6 Å intervals with lateral shifts and rotations. Each file is a single electronic system. These are performance fixtures without geometry optimization.

| TPE units | AOs | Auxiliary functions | Dense FP64 GiB | Packed FP64 GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 778 | 2876 | 12.97 | 6.49 |
| 2 | 1556 | 5752 | 103.76 | 51.91 |
| 4 | 3112 | 11504 | 830.08 | 415.17 |

The table excludes workspaces. For four TPE units even a single full occupied half transform takes 93.89 GiB. The direct mode trades repeated integral evaluation for a smaller working set. Run large direct jobs with BAGEL itself. The comparison script also starts conventional CPU DF, which can exceed host capacity.

## Earlier FP64 check with an SCF threshold of 1e-11

The synthetic monomer ran on one RTX 3090 with CUDA 12.0 and a Xeon Silver 4310 with 12 OpenMP and MKL threads. Both paths used the same 778-AO input and 2876-function JKFIT basis. Two near-null metric directions triggered the reference projection. GPU integral generation and dense DF-J/K remained enabled.

| Backend | Iterations | Final residual | Energy (Eh) | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| CPU | 27 | 5.840e-12 | -996.30033648885592 | 260.43 |
| CUDA auto (dense) | 27 | 5.266e-12 | -996.30033648799599 | 49.25 |

The energy difference was 8.60e-10 Eh against a 9.96e-10 Eh limit. This is a single timing pair. Some compilation and small validation jobs overlapped the CPU measurement, so the ratio is provisional. Tracked GPU DF buffers peaked at 15.55 GiB. The monomer check compares final energies. The water check additionally verified individual integrals and J/K/F for all four storage modes and J/K/F for CPU integrals, with 290 matrix or tensor comparisons, zero absolute-only passes and zero failures. No four-unit timing has been measured.

# GPU 编译、输入与运行参数

This optional backend runs real closed-shell single-point energies with a single MPI rank. The default build and ordinary inputs use the existing CPU path. The [single-GPU performance suite](../../tools/gpu/research/casscf/stable/README.md) defines the eight systems, their common iteration settings and CPU/GPU checks. A build with SMITH can follow GPU CASSCF with an [XMS-CASPT2 energy calculation](caspt2/README.md) using host DF by default. An adjacent energy block with `smith_opt.reuse_df=true` can consume the whitened device triangle. The Fock and MO transforms use FP64. The optional Ozaki II trial is confined to the final K2ext Gram product. The [Oxazole derivative study](../../tools/gpu/research/casscf/archive/oxazole.md) also exercises a GPU CASSecond reference inside a CPU XMS-CASPT2 gradient and NAC job. Nuclear derivatives, restarts, periodic calculations, magnetic fields and Cartesian bases are outside the GPU kernels covered here.

**Numerical checks.** See the [accuracy criteria](#accuracy-criteria) for current tolerances. The [RHF study](../../tools/gpu/research/rhf_precision.md) tests cancellation against binary128 dot products. The [CASSCF study](../../tools/gpu/research/casscf/research.md) isolates the effects of initial orbitals, integrals and state averaging. Its [records](../../tools/gpu/research/casscf/data/README.md) retain the original experimental conditions.

## RHF implementation

| Responsibility | Location |
| --- | --- |
| SCF iteration, density, DIIS, energy, convergence and CPU Fock | [scf/hf/rhf.cc](../../src/scf/hf/rhf.cc) |
| Optional compensated CPU DF reference | [scf/hf/compensated_df.h](../../src/scf/hf/compensated_df.h) |
| Optional Fock, residual and orbital solve interface | [scf/hf/rhf_backend.h](../../src/scf/hf/rhf_backend.h) |
| CUDA input validation, host DF policy, SCF adapter and verification | [scf/hf/cuda](../../src/scf/hf/cuda) |
| Device-resident RHF orbitals, density, DIIS and eigensolves | [scf/hf/cuda/resident.cu](../../src/scf/hf/cuda/resident.cu) |
| Integral descriptors, Rys table generation, screening and one-, two- and three-center kernels | [integral/cuda](../../src/integral/cuda) |
| Storage planner, whitening, J/K contractions and fused Fock pipeline | [df/cuda](../../src/df/cuda) |
| Deferred host DF construction and publication | [df/deferred_df.h](../../src/df/deferred_df.h) |
| Device buffers, cuBLAS handle, error checks and transfer counters | [util/cuda](../../src/util/cuda) |

The RHF dispatcher accepts CUDA through `molecule.gpu.enabled`. A CPU-only build rejects an explicit CUDA request. The internal `_gpu` key is reserved. Ordinary `RHF` instances retain their CPU constructors and serialized state. Outside the resident pipeline the CUDA adapter shares the CPU SCF loop. It can supply both the overlap and core matrices. Supplying only one is an error. The CPU gradient path still builds a `Fock<1>` and retains its half transform.

Only an explicitly selected integral provider can defer host DF. Pending three-center blocks stay private until the worker team finishes. An exception invalidates the pending fit. The geometry then exposes no partial blocks. A supported energy-only CASSecond job may instead consume the device buffers directly.

## CASSCF implementation

[CASSecond](../../src/multi/casscf/cassecond.cc) owns the macro iterations, accepts or rejects orbital steps and checks convergence. The [CASSCF CUDA module](casscf/INTERNALS.md) exposes host interfaces through `casscf.h` and `ci/ci.h`. Each solver instance owns its device state for one geometry.

| Responsibility | Location |
| --- | --- |
| Transfer of raw, metric and optional whitened buffers from RHF | [df/cuda/cas_lease.h](../../src/df/cuda/cas_lease.h) |
| Device budget, measured rates and trial precision policy | [plan.h](../../src/multi/casscf/cuda/plan.h) and [ci/plan.h](../../src/multi/casscf/cuda/ci/plan.h) |
| Resident DF store, raw and active halves, trial cache and contractions | [resident.cuh](../../src/multi/casscf/cuda/resident.cuh) and [df/](../../src/multi/casscf/cuda/df) |
| Orbital Hessian products, micro iterations and rotation updates | [orbital/](../../src/multi/casscf/cuda/orbital) |
| CI Hamiltonian, Davidson, RDMs, denominators, Schur and trust region | [ci/](../../src/multi/casscf/cuda/ci) |
| Projected RFO solve shared by the CPU and GPU | [casopt/projected_rfo.h](../../src/casopt/projected_rfo.h) |
| CASSCF-specific Ozaki II kernels and common integer operations | [ozaki/](../../src/multi/casscf/cuda/ozaki) and [gpu/](../../src/gpu) |

The [build rules](../../src/Makefile.am) compile [casscf.cu](../../src/multi/casscf/cuda/casscf.cu) and [ci/ci.cu](../../src/multi/casscf/cuda/ci/ci.cu) as separate objects alongside the integral, DF and RHF objects. The `.cuh` files are private to these translation units. Keep CUDA headers out of the host interfaces. The [research index](../../tools/gpu/research/casscf/README.md) links operator checks and diagnostic tools. Use separate build directories for each configuration. Rebuild the SCF library and the executable together after changing a backend interface.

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

The generated TPE HF block sets `thresh` to `1e-12` for the RMS orbital-gradient residual and `report_scf` to true. Both backends then report the first occupied-density energy (`RHF_INITIAL`) and converged result (`RHF_RESULT`) at full precision. For a separate single-rank CPU energy check, remove `molecule.gpu` and set `hf.compensated_df=true`. This splits the metric products into leading and correction terms and keeps the conventional CPU timing baseline unchanged by default. Gradients and restarts are unsupported in this mode.

Use `benchmark.py --compensated-cpu --cpu-repeat 1 --repeat 3 --modes resident` to compare one compensated CPU run with three independent GPU runs. The tool checks the CPU backend marker, strips the CPU flag from GPU inputs and labels the reference in `results.json`. The [whitening study](../../tools/gpu/research/rhf_whitening.md) uses a separate `1e-10` SCF threshold. It includes a binary128 check of the same input matrices and a timed comparison of native FP64 and 18-modulus products.

The input does not change BAGEL's overlap or primitive screening thresholds. The device index is relative to visible GPUs. The fraction is applied to free device memory after context and cuBLAS initialization to plan the main DF arrays and any resident SCF state. Leave headroom for library workspaces and shell metadata. The profile logs cumulative transfer bytes and the peak of tracked DF and SCF allocations, excluding one-electron work, the CUDA context and library internals.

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

The Ozaki II path uses 18 moduli for whitening, 14 for the occupied transform, and 14 for the symmetric Gram update by default. The optional `gpu.ozaki2_exchange_moduli` changes the latter two together (12–20). The faster `tpe1-ozaki2-fast.json` fixture uses 12. Recheck the final energy for each new geometry and basis. It transposes the packed AO triangle into contiguous AO planes once, then mirrors the triangle. Auxiliary panels share a workspace sized by the library query and the free-memory budget. The Gram reduction uses at most 65,536 terms per segment. With D = 2 C Cᵀ the Coulomb projection uses 2 Σᵢμ H(P,i,μ) C(μ,i). The fractional atomic guess uses the supplied density. The last Coulomb contraction uses FP64 GEMV. See the [TPE accuracy notes](../../tools/gpu/research/README.md).

### Pipelined DF-RHF

Use `python3 tools/gpu/inputs.py runs` and run `BAGEL runs/tpe1-pipeline.json` with the GEMMul8 build above. The fixture selects `gpu.pipeline=true`, 18/12/12 moduli, `gpu.reference_metric=true`, DIIS history 5 and a residual threshold of 1e-12. The pipeline is optional. It requires GPU integrals and final-energy verification only. It supports Ozaki II and a [native FP64 control](#native-fp64-control). The original dense and FP64 modes remain available.

* In `auto` mode, the memory planner uses free VRAM times `gpu.memory_fraction`, the host memory headroom and measured copy throughput. Set the fraction to 0.26 to test the constrained case. `packed` requires all whitened planes on the GPU. `stream` forces all planes into host RAM. If even the combined budgets cannot hold the tensor, use the separate FP64 `direct` mode with both pipeline and Ozaki II disabled.
* `CUDA_PIPELINE` reports the number of active and resident entries, the host spill in bytes and the measured payload rates. A fully resident plan can skip bandwidth measurements and report zero rates. `CUDA_CODEC` reports cached auxiliary planes, buffer size and the padded occupied width of a fused transform (`fused_cols`). In fused mode the buffer holds only the packed orbital coefficients and their exponents. `peak_df_bytes` excludes runtime and library allocations.
* The [benchmark guide](../../tools/gpu/research/README.md) describes the optional shortened INT8 stride build. Ordinary GEMMul8 needs no patches for this pipeline.
* For fast INT8 with 12, 13 or 14 transform moduli and up to 4096 AOs, the adapter can use the pinned GEMMul8 3.5.7 checkout's internal scaling headers. It verifies the workspace size before writing residues directly. `CUDA_CODEC encoded_ld` reports the stride in elements. A zero stride selects the original expansion path.
* The 12-modulus RHF path reuses the initial row exponents. With the 3.5.7 internal headers, SM80+ code and sufficient shared memory, 256–4096 AOs and 17–96 occupied columns can use a fused INT8 half transform. It writes the reconstructed panel directly in Gram order. A separate lower-triangle Gram path handles 512–4096 AOs and 1024–65536 terms if scratch permits. Unsupported cases continue to use GEMMul8. See [single-card measurements](../../tools/gpu/research/rhf_fusion.md).
* With limited VRAM, in-place prefetch generates screened three-center integrals during the CPU metric calculation. Registered host panels are prefetched ahead of local work. See the [GPU4PySCF test](../../tools/gpu/research/gpu4pyscf/README.md) for matched SCF criteria, observed memory usage, timings and the final energy discrepancy.

### Experimental GPU Coulomb metric whitening

The optional `gpu.metric_inverse` selects the whitener. Combined resident SCF and CASSCF jobs with `reference_metric=false` default to `fp64`. The remaining jobs default to `cpu`, which retains the CPU solver and its rank-deficiency fallback. Set `gpu.ozaki2_metric_moduli` from 12 to 20 to vary the Ozaki reconstruction or, in spectral mode, the projection of the three-center integrals. The default is 18. For comparisons on identical two-center integrals, use `gpu.reference_metric=true` and set `gpu.metric_inverse` to one of the following values.

| Value | Eigensolver | Reconstruction |
| --- | --- | --- |
| `fp64` | cuSOLVER FP64 | cuBLAS DSYRK |
| `ozaki2` | cuSOLVER FP64 | GEMMul8 SYRK, 18 moduli |
| `ozaki2_gemm` | cuSOLVER FP64 | GEMMul8 GEMM, 18 moduli |
| `projected_cholesky` | FP64 Cholesky and inverse subspace iteration | Nonsymmetric left whitener, pipeline only |
| `spectral` | cuSOLVER FP64 | 20-modulus residual correction and a factored left whitener, pipeline only |

Use a CUDA build with cuSOLVER and GEMMul8 and set `gpu.integrals=true`. With `gpu.reference_metric=false` the GPU also evaluates the two-center integrals. The first three methods form a symmetric inverse square root with the CPU eigenvalue cutoff. All experimental methods keep the result on device and bypass the CPU projector fallback.

`spectral` requires `gpu.pipeline=true` and `gpu.ozaki2=true`. It projects the raw integrals before applying the inverse square roots. The retained-space whitening defect determines the number of corrections (zero to three). A failed residual check stops the job. With profiling enabled, `CUDA_SPECTRAL` reports both defects and the update count. Both left-only modes obtain a separate symmetric metric for CASSCF by default.

For a combined spectral RHF and second-order CASSCF energy job, explicitly set `gpu.reuse_cas_df=true` to share the whitened integrals. When both stages fit the measured memory budget, RHF writes each projected AO pair back to its device triangle and passes that triangle to CASSCF. The left whitener stays private to RHF. The host reference uses an identity metric and the device skips identity products. RHF releases its own packed planes before the CASSCF allocation. Check for `CUDA_CAS_SPECTRAL`, `CUDA_HANDOFF reuse_whitened=1` (after the byte count), and `CUDA_CAS_LEASE` with `prewhitened=1`. If retention is unavailable, the solver uses separate host DF data. The [TPE experiment](../../tools/gpu/research/casscf/spectral/README.md) checks these markers and rejects that fallback. Projected Cholesky does not support this handoff.

`projected_cholesky` requires `gpu.pipeline=true` and a build with cuSOLVER 11.4.3 or newer. It estimates the discarded subspace, checks residuals and tests the shifted metric for additional excluded directions. A rejected candidate falls back to `ozaki2_gemm`. The resulting factor is only valid for a single left whitening.

With `gpu.profile=true`, `CUDA_METRIC` reports source, method, cutoff, discarded count and phase timings in seconds. On eligible large standalone pipeline jobs, the GPU solve overlaps the CPU's AO orthogonalization. `CUDA metric wait and SCF setup` includes the remaining wait and SCF initialization. Do not add it to `total_s`.

**Reference choice matters for TPE.** The [earlier eigensolver comparison](../../tools/gpu/research/metric_inverse.md) and [projected Cholesky benchmark](../../tools/gpu/research/metric_subspace.md) missed the CPU reference tolerance. The [spectral mode](../../tools/gpu/research/metric_spectral.md) passes against an independent spectral CPU reference and fails against both historical CPU energies. Keep `reference_metric=true` and `metric_inverse=cpu` to reproduce the earlier compensated comparison. With an explicit GPU solver, `benchmark.py` honors `reference_metric=false` for GPU two-center integrals.

### Device-resident SCF iterations

Set `gpu.resident_scf=true` on a standalone `molecule` → `hf` pipeline job with an atomic guess. A pipeline job followed by CASSCF or requesting adaptive SCF automatically enables resident SCF for atomic guesses when the solver is available. Other standalone jobs default to false. Reconfigure the GEMMul8 build with cuSOLVER available to the linker and `cusolverDn.h` on the nvcc include path. An explicit resident request without this support fails.

```sh
python3 -B tools/gpu/inputs.py runs
install-oz2/bin/BAGEL runs/tpe1-resident.json
python3 -B tools/gpu/benchmark.py install-oz2/bin/BAGEL runs/water.json scf-check \
  --cpu-binary install-cpu/bin/BAGEL --repeat 1 --modes pipeline resident resident-stream
```

The host prepares the atomic density. The resident solver diagonalizes the AO overlap on the device and forms a symmetric orthogonalizer or a rectangular canonical orthogonalizer when the rank drops. The TPE fixture also keeps BAGEL's CPU reference metric. The GPU diagonalizes the initial density, builds the initial Fock matrix and solves for the starting orbitals. Each iteration forms the density, J/K, Fock matrix, commutator, energy and residual norm on the GPU. The device solves the Pulay system with pivoted LU, extrapolates the Fock matrix, rotates the orbitals with cuSOLVER and rebuilds the density. The CPU schedules calls and reads scalar results and status codes. The final orbitals, eigenvalues and density are downloaded for the standard BAGEL reference and property routines.

The resident solver retains the DIIS Gram matrix when space permits. It updates only the column associated with the newest residual. Three square orbital products can use 18-modulus GEMMul8 when the full rank is at least 512, the device reports a single-to-double precision throughput ratio of at least 16, and the scratch fits within 1% of the device budget. Other shapes and devices use cuBLAS. Orbital eigensolves default to FP64. Check `CUDA_RESIDENT_SCF` for `orbital_moduli` and `incremental_diis`.

The memory planner reserves space for the SCF matrices, solver workspace and at least one DIIS slot before allocating DF planes. If the history cannot fit, the GPU reads older slots from mapped pinned memory. `resident_history`, `diis_mapped_read_bytes` and `diis_mapped_write_bytes` distinguish this case. With `df_storage=auto`, the pipeline can keep part of the whitened tensor in host memory and prefetch it through two device buffers. Encoded panels use the remaining space. Set `memory_fraction=0.26` on the TPE fixture to exercise a tighter budget, or use `df_storage=stream` to put all whitened planes in host memory. The SCF state must still fit on the GPU. The [timing notes](../../tools/gpu/research/README.md) distinguish the DF allocation budget from total device usage.

`CUDA_RESIDENT_SCF` reports the space reserved for the iteration. `CUDA_SCF_TRANSFERS` counts explicit transfers between the initial orbital solve and the final download, including streamed DF panels. It excludes library-internal transfers. The benchmark checks these counters and compares final energies. Iteration-by-iteration CPU Fock verification remains unavailable for the pipeline.

#### Native FP64 control

For an independent GPU DF-RHF calculation, set `gpu.pipeline=true`, `gpu.resident_scf=true`, `gpu.integrals=true`, `gpu.metric_inverse="fp64"`, `gpu.reference_metric=false`, `gpu.ozaki2=false` and `gpu.adaptive_scf=false`. The shared pipeline still requires a build with GEMMul8 and cuSOLVER. This mode uses native FP64 operations for the metric eigensolve and reconstruction, whitening, J/K, orbital products, eigensolves and DIIS. The CPU handles the atomic guess, assembly of T + V, nuclear repulsion and orchestration.

```sh
python3 -B tools/gpu/benchmark.py install-oz2/bin/BAGEL runs/water.json native-check \
  --cpu-repeat 1 --repeat 1 --modes resident-fp64
```

The benchmark checks for a GPU-generated metric, zero orbital moduli, native DF kernels and no adaptive trials. The [TPE control runs](../../tools/gpu/research/rhf_native_fp64.json) use the two-block `ta` input from the [diagnostic inputs](../../tools/gpu/research/casscf/diagnostic_inputs.json) and its 1e-10 SCF threshold. The absolute energy gate against conventional CPU fails on this input. The benchmark stops at the first failure. The three independent measurements were collected by running the same GPU input directly.

### Pipelined RHF followed by CASSCF

The second-order solver with packed whitened DF, projected Hessian, exact batched denominator and active cache can take ownership of the raw AO triangle and metric. With all auxiliary planes resident it also reuses the whitened data. `CUDA_HANDOFF` records the transfer and `CUDA_CAS_DEFERRED` counts deferred active halves. Set `gpu.reuse_cas_df=false` to force the host DF route.

For small CSF spaces a hardware and memory cost estimate can select a full eigensolve and reuse its eigenspace for Schur products. `gpu.ci_spectrum=false` keeps the GPU Davidson path. `gpu.trial_fp32=true` opts into single-precision DF trial products and source projections for the diagonal preconditioner when the caches fit. This changes the intermediate energy trajectory and is off by default. The energy evaluation, orbital gradient and final stopping tests retain their usual precision. Monitor `CUDA_CAS_TRIAL` for actual coverage.

#### TPE state-averaging inputs

[inputs.py](../../tools/gpu/inputs.py) generates `tpe1-sa{2,3}-cas{8,10}.json` for the four independent RHF and CASSCF energy calculations on the project-generated TPE geometry. These jobs use a `1e-10` RHF threshold. Use a CUDA build with cuSOLVER and GEMMul8, and Python with NumPy and SciPy for the CSF generator. The CSF tables are relative to the working directory. For example, run SA3-CAS(8,8) from a fresh directory as follows.

```bash
out=$(mktemp -d)
python3 -B tools/gpu/inputs.py "$out"
python3 -B tools/csf_table/generate_bgcsf.py --norb 8 --nelec 8 --out "$out/cas8.bgcsf"
python3 -B tools/csf_table/generate_bgcsf.py --norb 10 --nelec 10 --out "$out/cas10-10.bgcsf"
app=$(realpath build-gpu/src/BAGEL)
(cd "$out" && "$app" tpe1-sa3-cas8.json)
```

These are ordinary energy jobs. The [trajectory analysis](../../tools/gpu/research/casscf/sa3/reproduce.md) additionally requires diagnostic snapshots. Use the [performance suite](../../tools/gpu/research/casscf/stable/README.md) for timing comparisons.

#### Adaptive precision

Set `"adaptive_precision": true` in the existing `molecule.gpu` object to enable both stages. The default is off. Boolean `adaptive_scf` and `adaptive_casscf` override each stage independently. For a loaded reference, put the CASSCF switch under `casscf_opt.gpu`. Adaptive CASSCF takes precedence over `trial_fp32`. The [measurements and per-state checks](../../tools/gpu/research/casscf/archive/adaptive_precision.md) cover three workloads.

* Resident RHF can solve an early projected Fock matrix in FP32. It corrects the occupied vectors in FP64, checks orthogonality, the occupied–virtual gap and the eigenpair residual, and rejects a step that increases energy or fails to reduce the SCF residual. A rejected density is replaced before DIIS records it. A trial cannot supply the final orbitals. AO orthogonalization, the Pulay solve and convergence tests retain their precision. `CUDA_SCF_PRECISION` counts accepted trials and extra Fock evaluations.
* With `reference_metric=true` and `metric_inverse=cpu`, adaptive RHF estimates the sensitivity of whitening from the one-norm of the inverse square root times FP64 epsilon. Above `1e-12` it selects 18-modulus Ozaki II, with a compensated GPU dot product if no encoded column fits. Otherwise it uses native FP64. `CUDA_SCF_WHITEN` records the choice and the numerical proxy. Exchange still gets a 14-modulus convergence check if the input requests fewer.
* CASSCF compares DF and CI work using AO, auxiliary, active and CSF dimensions, states and measured device rates. When favorable, it uses strict FP32 GEMMs for DF trial contractions and for source and virtual projections in the preconditioner. The latter reuse existing scratch. The CC, CA and AC blocks needed later and the final norm and Gram reductions keep their original precision. Small or nonfinite denominators trigger a rebuild. A stalled gradient, small state gap, trust-region contraction or slow final approach selects 18-modulus Ozaki II or FP64 for that step. The precision stays fixed during each Krylov solve. `CUDA_CAS_PRECISION` shows the decision and `CUDA_CAS_ADAPTIVE` counts the products actually executed. The RDM, outer energy, gradient and stopping criteria retain their usual precision.
* Set `gpu.cumulative_recovery=true` to let the stalled-gradient guard clear when several consecutive decreases of more than 5% together exceed 25%. A weak or rejected step resets the accumulated decrease. The default requires a single decrease above 25%. Gap, denominator, final-gradient and rejection safeguards still apply.
* On a resident sparse CSF Hamiltonian, Davidson and iterative Schur can share a GPU cache of FP32 off-diagonal entries. The diagonal, energy shift, dot products, projections and independent residual checks stay in FP64. The planner estimates the cost using the row count, number of states, nonzero count, measured device rates and remaining memory. The implicit and dense spectral paths skip the cache.
* `gpu.adaptive_davidson` and `gpu.adaptive_schur` each inherit the CASSCF setting and accept explicit boolean overrides. Setting both to false reproduces the earlier adaptive RHF and DF path. `CUDA_CI_PRECISION` records the image counts, checks, retries, truncated Schur solves and cache bytes. The [CI benchmarks and safeguards](../../tools/gpu/research/casscf/archive/adaptive_ci.md) describe the original adaptive path.
* Adaptive Schur can build an FP64 [block preconditioner](../../tools/gpu/research/casscf/archive/schur_block.md) from CSFs with the lowest Hamiltonian diagonal entries. It reuses the eigenspace across all trial directions of a macro step. The planner checks the sparse matrix size, cache, measured rates and recycle workspace. Set `gpu.schur_block=false` to keep the original diagonal preconditioner and recycled Ritz guesses. An explicit `casscf_opt.ci_krylov_recycle` also preserves the requested recycling policy. `CUDA_CI_PRECISION` reports the last block order, cumulative block calls and batched CG steps. The CG tolerance and iteration limit are unchanged.

For the [iteration-only TPE test](../../tools/gpu/research/casscf/archive/iteration.md), use
`tpe1-casscf-iter.json` from `inputs.py` with `cas8.bgcsf`. This fixture caps
CASSCF at three macro steps and sets `gpu.memory_fraction=0.95`. The full
input and default memory limit are unchanged. The first active transformation
checks the raw integrals against host BLAS before reusing a device cache.
A pinned host tail can overlap the closed-shell Fock build. When memory is
tight the original asynchronous host transform remains available.

With cuSOLVER the uncoupled orbital AugHess solve keeps its basis, products,
preconditioner and projected eigensolve on the GPU. Look for
`CUDA_CAS_MICRO`, `CUDA_CAS_HESSIAN` and `CUDA_CAS_RAW_HITS` in the log.
For a supported real singlet with `ci_basis=csf` and cuSOLVER, the device
also handles the block Davidson solve, RDMs, natural-orbital rotation, CI
transport, exact denominator and coupled Schur response. The log reports
`CUDA_CI` counters and `CUDA_CI_TR ... resident=1` for device-resident
trust-region trials. With insufficient memory, unsupported dimensions or a
build without cuSOLVER, the CI path retains the host solver. Set `csf=false`
inside the GPU options to disable this acceleration.

For single-rank second-order `casscf` or a CASPT2 reference, add the
following inside the method's `casscf_opt` object. A standalone `casscf`
job can start with `load_ref` to reuse the exact same CPU RHF solution. Leave
the molecule on the CPU. This requires the packed whitened DF store and
DF-projected Hessian. The example uses an Ozaki II build. Set `ozaki2` to
false for plain CUDA. RHF, SMITH and the gradient and NAC response remain on
the CPU. See [Oxazole timings and accuracy](../../tools/gpu/research/casscf/archive/oxazole.md) for
the current limitations.

```json
"gpu": {"enabled": true, "device": 0, "memory_fraction": 0.95, "ozaki2": true}
```

The [CI planner](../../src/multi/casscf/cuda/ci/plan.h) selects an explicit or implicit CSF Hamiltonian subject to the GPU memory budget. The optional
`casscf_opt.adaptive_fci_thresh` changes the early CI tolerances. It remains
off by default.

The [CI scheduler](../../tools/gpu/research/casscf/archive/ci_schedule.md) operates at the original
CI tolerance. On the first eligible Davidson block it times Gram products
and paired rotations on the current GPU, checks the results against cuBLAS
and estimates the cost of extending or rebuilding the projection. RDM and
Schur batched products each check their own shape. The `CUDA_CI_PLAN` and
`CUDA_CI_GRAM` lines report timings in microseconds and normalized errors.
The choices are local to the current CI object.

Leave the following environment variables unset for automatic scheduling.
For comparisons, `BAGEL_CAS_H=implicit` disables the explicit Hamiltonian.
`BAGEL_CAS_DAVIDSON=0` selects the generalized solver, `1` uses incremental
projection with cuSOLVER, `2` enables the small Ritz solver and `3` requests
narrow kernels as well. `BAGEL_CAS_GRAM=0` selects cuBLAS for batched
products, `1` requests the tiled kernel and larger values request a split
count. Manual selections bypass timing and candidate verification, subject
to kernel limits. The final CI residual check remains active.

When the host DF route is needed for a single-rank `molecule` → `hf` → `casscf` job, `gpu.overlap_cas_df` defaults to true. If the complete raw triangle fits, the GPU expands it in panels before whitening and fills the host CASSCF tensor. The CPU team prepares the destination pages and skips the duplicate integral tasks. With profiling enabled, `CUDA_DF_EXPORT` reports the transfer volume and time. When the triangle is streamed or staged in place, spare OpenMP threads evaluate the host integrals during GPU calls. Any remaining tasks finish before the geometry exposes the host DF tensor.

This scheduling requires the RHF pipeline, CUDA integrals, `verify=false`, more than one OpenMP thread and no molecule `molden_file`. To run the original sequential setup, set both `reuse_cas_df` and `overlap_cas_df` to false in the molecule's `gpu` block. HF-only jobs skip this work. The `CUDA_HOST_DF` line reports the number of tasks finished during GPU calls, total tasks and the final wait in seconds. Budget host memory for the full raw tensor and metric even when the final wait is zero.

The CASSCF source projection benchmarks the 18-modulus encoder against the library on the current device and checks the encoded bytes and exponents. It keeps the library path if the check fails or the custom kernel is slower.

## Computation

The CUDA kernels take normalized contractions from BAGEL and specialize Cartesian recurrences and spherical transformations using the existing Rys tables. Supported orbital shells are s–f and fitting shells s–g, including the six-root (ff|g) case. The GPU evaluates overlap, kinetic, point-nucleus attraction, the Coulomb metric and three-center ERIs in FP64. Use `integrals: false` for a CPU integral build followed by GPU J/K. This requires the full host tensor. The GPU one-electron kernels require the standard field-free all-electron Hamiltonian.

The integral planner queries kernel occupancy and local memory on the current device. For partially occupied batches with thread-local storage, it times full and component-wise projections on the same shell jobs when a representative sample fits. It selects the split layout only after comparing the tile norms and timing both variants. `gpu.profile=true` logs `CUDA_RYS_PLAN` decisions. Three-center keys encode the three angular momenta as decimal digits. One-electron keys are −1 − (10A + B). Decisions are cached within the current device basis. The pipeline reserves the largest actual triangular shell row before choosing a panel size from resident capacity and spare bytes.

By default BAGEL computes the inverse square root on the CPU. If the metric loses rank at BAGEL's cutoff, the code repeats the two-center calculation using BAGEL's CPU routines to reproduce its sensitive projection. It logs this decision. AO orthogonalization runs on the CPU. By default the orbital solve, DIIS and convergence checks also run on the CPU.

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

The script runs a CPU reference for the same molecule, retains all inputs and logs, and writes results.json with wall times, medians and accuracy counters. The jk case selects CPU integrals. The optional `--cpu-binary study/packed_cpu` selects the existing single-rank CPU PackedWhitenedDF path for the TPE reference. Verification additionally compares S, T, V, the raw metric, the full three-center tensor and every J/K/F against CPU results. It requires enough host memory for conventional DF and is intended for small cases. A failure, missing convergence record or missing requested backend fails the run.

### Accuracy criteria

Both backends must satisfy their specified convergence criteria for the same physical input. Compare the RHF total energy, every converged state energy and every reported gap with **absolute error ≤ 1e-9 Eh** per value. Calculate each gap independently on the two backends. Missing or nonfinite values fail. The energy tolerance is independent of system size and leaves the solver thresholds unchanged. `--energy-rtol` adds a historical relative diagnostic only.

For unconverged states and gaps, report the largest absolute deviation and the number of steps exceeding `max(1e-10 × max(|a|, |b|), 1e-12 Eh)`. These diagnostics do not affect final acceptance.

Fixed-input operators and other quantities retain `max(1e-12 × max(norms), 1e-12)`. Use full Frobenius norms for matrices and tensors, a three-component Euclidean norm per atom for gradients and forces, and all nine virial components. Each required check must have `failed=0`. Only checks combining relative and absolute tolerances can increment `abs_fallback`. Final energy comparisons always set it to zero. Archived research studies retain their original criteria.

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

# CASSCF CUDA 接口与内存约定

[CASSecond](../../../src/multi/casscf/cassecond.cc) drives the outer optimization for one geometry on one MPI rank. It manages the trust radius, accepts orbital updates and checks convergence. GPU code accelerates dense and sparse contractions, CI, orbital response and eligible solves. The host still prepares tables, runs control flow and some small solves, and handles unsupported CI cases. See the [build and input guide](../REFERENCE.md#casscf-implementation).

## Interfaces and ownership

| Component | Contract |
|---|---|
| [Options](../../../src/multi/casscf/cuda/options.h) and [CASSCF entry](../../../src/multi/casscf/casscf.cc) | Read the GPU options from the RHF pipeline or a separate reference. Reject malformed values before selecting a path. |
| [RHF job](../../../src/scf/hf/cuda/job.cc) and [DF lease](../../../src/df/cuda/cas_lease.h) | Decide whether the following solver can consume the buffers. Keep the owner alive until the final device use. |
| [Host DF interface](../../../src/multi/casscf/cuda/casscf.h) and [implementation](../../../src/multi/casscf/cuda/casscf.cu) | Own persistent storage, transforms, contractions and trial caches. [Resident allocation](../../../src/multi/casscf/cuda/resident.cuh) applies the [layout plan](../../../src/multi/casscf/cuda/plan.h). |
| [DF](../../../src/multi/casscf/cuda/df) and [orbital kernels](../../../src/multi/casscf/cuda/orbital) | Build transformed integrals, the orbital response, Hessian products and rotation updates. The [projected RFO solver](../../../src/casopt/projected_rfo.h) is shared. |
| [CI interface](../../../src/multi/casscf/cuda/ci/ci.h) and [implementation](../../../src/multi/casscf/cuda/ci/ci.cu) | Manage excitation maps, Hamiltonian images, Davidson or full diagonalization, RDMs, Schur response and denominators. [CI plans](../../../src/multi/casscf/cuda/ci/plan.h) use state and CSF counts and available workspace. |
| [Ozaki II](../../../src/multi/casscf/cuda/ozaki) and [common GPU arithmetic](../../../src/gpu) | Handle CASSCF layouts locally and share integer arithmetic with RHF. Keep encoding and modulus selection separate from physical input choices. |

Use `molecule.gpu` for the RHF pipeline and `casscf_opt.gpu` for offloading CASSCF with a separate reference. Enabling both on the same job is invalid. Device indices must be nonnegative and `memory_fraction` must lie in (0, 1]. Its default is 0.8. Keep orbital indices, molecule names, card models and affinity masks in inputs or experiment scripts.

[ResidentDF::take()](../../../src/df/cuda/resident_df.h) transfers its lease once. The device, dimensions, layout and ownership must match. Raw three-center data need a metric. A spectral lease already holds whitened integrals and uses the identity in subsequent products. Applying a second whitener would change the Hamiltonian. The left spectral factor need not be symmetric.

Spectral reuse requires explicit `reuse_cas_df=true`. [RHF eligibility checks](../../../src/scf/hf/cuda/job.cc) include the atomic guess, second-order TRAH optimizer, packed whitened DF, projected Hessian, exact batched denominator and active cache. Ineligible jobs can prepare DF on the host. `CasCIScope` installs the CI backend for the solve and restores the previous context on exit. Release the scope before releasing the geometry.

## Memory and precision

1. Query free and total device memory after selecting the device. The lease already occupies memory. Apply the fraction once to `min(total, free + held)`, then subtract `held`. Pass the remaining count of **doubles** to `resident_layout`. The public allocation and log counters use **bytes**.
2. Reserve mandatory packed integrals, response and scratch space before optional caches. The planner sizes panels from AO, auxiliary, closed and active dimensions. An extra Ozaki panel is used only when both panels fit. A zero batch means the mandatory store cannot fit. The resident constructor reports this condition explicitly. Smaller panels cannot eliminate a fixed storage requirement.
3. Evaluate paths using measured device rates, problem dimensions, number of roots, CSFs and nonzeros. Reject invalid calibration data. CI may use implicit products, a sparse matrix or a full eigensystem. If the device CI backend is unavailable, the solver reports host CI. No particular model of GPU is required by these policies.
4. `adaptive_precision` defaults to false. `adaptive_casscf` overrides it. `adaptive_davidson` and `adaptive_schur` inherit the CASSCF setting independently of DF screening. The explicit `trial_fp32` switch is subordinate to adaptive CASSCF. See the [guard descriptions](../REFERENCE.md#adaptive-precision).
5. Evaluate `TrialPolicy` before forming the preconditioner. Keep the selected operator fixed through a Krylov solve. Recheck unsafe denominators. A small gap, rejected step, stalled progress or approach to convergence can restore protected products. `cumulative_recovery` is opt-in. CI trial images require independent residual checks. Trial arithmetic never relaxes a convergence threshold.

## CI subspaces and implicit diagonals

The [incremental Davidson solver](../../../src/multi/casscf/cuda/ci/davidson.cuh) considers a restart only when appending the pending corrections would exceed the allocated subspace, `m + active > cap`. Here `m` is the current basis width, `active` counts the corrections and `cap = roots * (subspace + 1)`. The device solver requires `subspace >= 2` and `cap <= 4096`.

The [restart guard](../../../src/multi/casscf/cuda/ci/plan.h) requires `1 <= active <= roots` and a combined block width `w = roots + active` that fits the 16-column QR kernel and leaves room for expansion (`w <= 16` and `w < cap`). Split Gram reduction also requires `w * w <= cap * roots` per scratch slice. A configured trial operator or prior mixed-precision images disable the restart.

On restart, the solver keeps all Ritz vectors on the device and appends the pending corrections. The next iteration reorthogonalizes this block and recomputes every Hamiltonian image and the full projected matrix. The `CUDA_CI` summary counts these restarts in `davidson_restarts`. If the guard fails, `CUDA_CI_DAVIDSON_FALLBACK` marks a return to the generalized solver from the original guess. Both paths consume the same `maxiter_fci` budget. The final residual audit still uses the original operator.

The [implicit CSF diagonal](../../../src/multi/casscf/cuda/ci/sigma.cuh) uses one flag byte per row. The first evaluation checks all pairs of links for repeated targets other than the row itself, even when the corresponding integrals vanish. As long as the link structure is fixed, later evaluations skip these pair searches on rows with unique non-self targets. Every row retains the self-link cross terms and each link's squared contribution. Explicit matrices use their own diagonal.

## Reuse within a macro iteration

The [DF denominator](../../../src/casopt/denominator.h) stages CC, CA and AC in the idle response buffer. CA and AC are independent projections. Their combined storage with CC is bounded by `q*(c+a)^2` doubles. The [pair builder](../../../src/multi/casscf/cuda/resident.cuh) consumes these blocks once, after the last denominator retry. The Schur coupling requests a host copy of CA before consumption. Replay still requests all three host blocks. The [active transform](../../../src/multi/casscf/cuda/df/active.cuh) writes directly into the unused tail of the closed half when safe. If the unwhitened input occupies that tail, the multiplication uses separate scratch.

The [initial CI model](../../../src/ci/fci/native_csf/native_reference.h) still selects the lowest diagonal entries and seeds the guesses on the CPU. Unit vectors and Hamiltonian images are generated on the device in root-sized batches. Only the selected principal submatrix returns to the host. Warm starts keep the diagonal on the GPU. A host fallback can request it explicitly.

The two [Sigma panels](../../../src/multi/casscf/cuda/ci/sigma.cuh) occupy `2*pairs+1` columns per root plus alignment. This suffices for the `n*n` ordered RDM columns because `pairs=n*(n+1)/2`. The two uses are serialized on the same stream. A real Davidson vector supplies a timing sample for cuBLAS and the narrow FP64 kernel. Both results fit in the existing output panel. The alternate kernel must pass a full sample norm check and beat cuBLAS by the measured launch latency in both timing orders.

Each determinant string can execute all Givens rotations in shared memory, with the phase included in the second spin pass. Strings that exceed the device's per-block shared memory use the original streaming path. Rollback snapshots and externally visible determinant vectors still use host storage.

The [Davidson correction](../../../src/multi/casscf/cuda/ci/precondition.h) starts from an FP32 reciprocal of the FP64 clamped denominator. A Newton refinement with double-precision FMAs restores accuracy for ordinary corrections. Range exceptions use double division. Existing explicit trial iterations retain their own precision policy. The correction kernel splits long vectors across SMs using the idle projected matrix for partial sums. The root-selection launch combines those sums. The independent FP64 audit retains its original reduction order.

## Device calibration

After one warm-up launch, [resident DF](../../../src/multi/casscf/cuda/resident.cuh) uses CUDA events to measure three separate batches of 64 empty kernel launches. The planner uses the median of the three per-launch averages. This limits the effect of a single host scheduling delay on solver selection. `CUDA_CAS_DEVICE` reports the median as `launch_us` and the range as `launch_min_us` and `launch_max_us`.

For 13-modulus Ozaki II trial transforms, [the scheduler](../../../src/multi/casscf/cuda/df/schedule.cuh) compares reading encoded DF panels with generating their integer fragments during multiplication. Even a complete cache competes with the direct kernel. Each direct candidate must match the library result element by element on a real sample. With full coverage, it must also beat both staged and warm cached timings by at least 1%. The selected direct path retains row exponents and avoids allocating the residue cache. Each new trial is packed independently.

If a cold single-panel comparison favors native FP64, eligible warm layouts get a second comparison in both timing orders. The slower warm product must beat the faster native gather, multiplication and reorder by more than 3%, and the complete output must pass the Frobenius check. `CUDA_CAS_HALF_CACHE` reports `direct_ms` or `cached_ms` for this test. Probe products are excluded from panel counts and CRT route timing. A failed comparison releases optional storage and keeps native FP64. The optimizer, stopping criteria and modulus counts are unchanged.

## Build, diagnose and test

The [build rules](../../../src/Makefile.am) compile `casscf.cu` and `ci/ci.cu` as separate CUDA translation units. Keep CUDA headers out of the host interfaces and include private `.cuh` files only in their owning translation unit. Update the object dependencies and distribution lists when adding a header. Rebuild the library and executable together after an interface change.

From the repository root, run the host tests and verify the archived data without a GPU.

```bash
python3 -B tools/gpu/test_gpu.py
python3 -B tools/gpu/research/casscf/data/audit.py
```

The [planner tests](../../../tools/gpu/research/casscf/checks/check_plan.cc) exercise budget boundaries, Davidson restart conditions, precision guards and calibration failures. The [option tests](../../../tools/gpu/research/casscf/checks/check_options.cc) cover inheritance and the separation of diagnostic flags. On a CUDA device, run the [implicit diagonal check](../../../tools/gpu/research/casscf/checks/README.md#隐式-csf-对角元检查) to verify the row flags and the full diagonal against an ordered CPU sum. See the [operator checks](../../../tools/gpu/research/casscf/README.md#算子与调度检查) for other GPU-specific paths.

Production [CI tuning](../../../src/multi/casscf/cuda/ci/tuning.h) ignores the historical `BAGEL_CAS_*` and `BAGEL_CUDA_SIGMA_*` kernel overrides. Only the `probe` and `efn` targets of [research/build.sh](../../../tools/gpu/research/build.sh) compile a private CI object with `BAGEL_CI_DIAGNOSTICS` and the [diagnostic reader](../../../tools/gpu/research/casscf/checks/ci_diagnostics.h). A diagnostic executable must never replace a production object in the build tree.

| Log records | What to verify |
|---|---|
| `CUDA_CAS_SPECTRAL`, `CUDA_HANDOFF`, `CUDA_CAS_LEASE` | Representation, metric and actual host traffic at handoff |
| `CUDA_CAS_BUDGET`, `CUDA_CAS_SCHEDULE` | Lease charge, available bytes and panel work |
| `CUDA_CAS_PRECISION`, `CUDA_CAS_ADAPTIVE`, `CUDA_CI_PRECISION` | Policy decision, products actually executed, checks and retries |
| `CUDA_CI`, `CASOPT_PROF`, `CUDA_CASSCF energies` | CI work, macro and micro counts, stage timing and each final energy |

For a performance comparison, save the initial orbitals, integrals, root count, iteration counts and actual precision decisions. Report an independent RHF start separately. The [TPE study](../../../tools/gpu/research/casscf/research.md) shows why a different converged branch can change the work substantially.

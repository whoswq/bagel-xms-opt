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

## Diagonal generators in the implicit CI product

For each diagonal generator the link table must map every CSF to itself or have an empty row. The [implicit operator](../../../src/multi/casscf/cuda/ci/sigma.cuh) verifies this property before caching two contractions of the occupations with the two-electron integral matrix. Keeping the two orientations separate avoids assuming bitwise symmetry. The cache costs 16 bytes per CSF and orbital pair and is refreshed when the integrals change. For 12 active orbitals this reduces the two pair dimensions in the repeated product from 78 to 66.

The [planner](../../../src/multi/casscf/cuda/ci/ci.cu) checks the available memory and measures both orders of the two complete products on the first Davidson block. The slower compact sample must beat the faster original sample by at least 5%. Each root must pass the full-vector norm check. Only Davidson expansion uses the compact product. The independent residual and the fallback solver keep the original contraction. See [fixed-input tests](../../../tools/gpu/research/casscf/checks/README.md).

## Resident DF under memory pressure

When keeping both RHF representations would crowd out the CAS workspace, the [DF handoff](../../../src/df/cuda/df_jk.cu) can transfer the unwhitened triangle and the metric alone. The receiver whitens its own triangle once. A deferred half transform still needs a separate buffer. Check `CUDA_CAS_DEFERRED` before attributing any savings to deferred downloads. A dense product fitting the allocated workspace can reuse it after CI allocations have exhausted the remaining budget.

The [active-space ERI check](../../../src/multi/casscf/cuda/df/raw_methods.cuh) also tries splitting the metric contraction into independent groups before combining their sums. Some multithreaded BLAS paths use such a reduction. With an ill-conditioned metric the rounding order can affect the subsequent Gram matrix. The first complete host tensor is the reference for selecting a reduction. A mismatch keeps the original host path. The `groups` field is a numerical reduction parameter, independent of GPU model and CPU thread count.

## Orbital extrapolation

The experimental `casscf_opt.orbital_extrapolation` option defaults to `false` on both CPU and GPU. It targets slow relaxation of the CI wave function between successive orbital steps. The [outer solver](../../../src/multi/casscf/cassecond.cc) requires single-rank DF, the automatic optimizer, adaptive micro-iterations and a converged CI solve at the requested precision. It collects only unconstrained orbital steps in the selected basin with gradient RMS below 1e−4. Coupled Schur steps and THC exchange are excluded.

For a proposed orbital correction $s(x)$, let $p_i$ be the actual rotation accepted at macro step $i$. [The extrapolator](../../../src/casopt/orbital_extrapolation.h) rotates the history into the current natural-orbital basis. It estimates the derivative $J$ of the orbital update map from up to four secants,

$$ Jp_i \simeq p_i + s(x_{i+1}) - s(x_i). $$

The trial adds a finite number of terms $Js, J^2s, \ldots$ to $s$. Its norm must stay below 0.08 and half the trust radius. The trial must retain the descent direction and improve the predicted first-order decrease. To limit overshoot, the predicted next correction must retain more than 20% of the current norm in the general case. A strongly aligned, contracting mode with no previous negative curvature can retain as little as 12.5%. Slow, nearly parallel modes can approach the requested tolerance more closely. These guards bound the prediction. Only the CI and orbital residuals on the updated orbitals determine convergence.

After detection of negative curvature, a separate scalar estimate allows growth along the original direction only, until the average energy drops by more than 1e−4 Hartree. A rejected extrapolation restores the previous orbitals and CI guess and disables extrapolation for the rest of the solve. A state-averaged gradient can pass the stopping criterion while individual state energies still depend on the trajectory. Check each final energy and gap against the independent reference.

With `casscf_opt.profile=true`, each proposed extrapolation logs `CASOPT_ORBITAL_EXTRAPOLATION` with the macro index, number of terms and ratio of trial to original step norm. The term count does not count actual evaluations. To exercise the extrapolator on linear maps and sign changes without CUDA, run the [host test](../../../tools/gpu/research/casscf/checks/check_orbital_extrapolation.cc) from the repository root.

```bash
work=$(mktemp -d)
c++ -std=c++17 -O3 -I. tools/gpu/research/casscf/checks/check_orbital_extrapolation.cc -o "$work/check"
"$work/check"
```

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

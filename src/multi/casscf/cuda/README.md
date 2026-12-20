# Single-GPU second-order CASSCF

[CASSecond](../cassecond.cc) drives the outer optimization for one geometry on one MPI rank. It manages the trust radius, accepts orbital updates and checks convergence. GPU code accelerates dense and sparse contractions, CI, orbital response and eligible solves. The host still prepares tables, runs control flow and some small solves, and handles unsupported CI cases. See the [build and input guide](../../../../tools/gpu/README.md#casscf-implementation).

## Interfaces and ownership

| Component | Contract |
|---|---|
| [Options](options.h) and [CASSCF entry](../casscf.cc) | Read the GPU options from the RHF pipeline or a separate reference. Reject malformed values before selecting a path. |
| [RHF job](../../../scf/hf/cuda/job.cc) and [DF lease](../../../df/cuda/cas_lease.h) | Decide whether the following solver can consume the buffers. Keep the owner alive until the final device use. |
| [Host DF interface](casscf.h) and [implementation](casscf.cu) | Own persistent storage, transforms, contractions and trial caches. [Resident allocation](resident.cuh) applies the [layout plan](plan.h). |
| [DF](df/) and [orbital kernels](orbital/) | Build transformed integrals, the orbital response, Hessian products and rotation updates. The [projected RFO solver](../../../casopt/projected_rfo.h) is shared. |
| [CI interface](ci/ci.h) and [implementation](ci/ci.cu) | Manage excitation maps, Hamiltonian images, Davidson or full diagonalization, RDMs, Schur response and denominators. [CI plans](ci/plan.h) use state and CSF counts and available workspace. |
| [Ozaki II](ozaki/) and [common GPU arithmetic](../../../gpu/) | Handle CASSCF layouts locally and share integer arithmetic with RHF. Keep encoding and modulus selection separate from physical input choices. |

Use `molecule.gpu` for the RHF pipeline and `casscf_opt.gpu` for offloading CASSCF with a separate reference. Enabling both on the same job is invalid. Device indices must be nonnegative and `memory_fraction` must lie in (0, 1]. Its default is 0.8. Keep orbital indices, molecule names, card models and affinity masks in inputs or experiment scripts.

[ResidentDF::take()](../../../df/cuda/resident_df.h) transfers its lease once. The device, dimensions, layout and ownership must match. Raw three-center data need a metric. A spectral lease already holds whitened integrals and uses the identity in subsequent products. Applying a second whitener would change the Hamiltonian. The left spectral factor need not be symmetric.

Spectral reuse requires explicit `reuse_cas_df=true`. [RHF eligibility checks](../../../scf/hf/cuda/job.cc) include the atomic guess, second-order TRAH optimizer, packed whitened DF, projected Hessian, exact batched denominator and active cache. Ineligible jobs can prepare DF on the host. `CasCIScope` installs the CI backend for the solve and restores the previous context on exit. Release the scope before releasing the geometry.

## Memory and precision

1. Query free and total device memory after selecting the device. The lease already occupies memory. Apply the fraction once to `min(total, free + held)`, then subtract `held`. Pass the remaining count of **doubles** to `resident_layout`. The public allocation and log counters use **bytes**.
2. Reserve mandatory packed integrals, response and scratch space before optional caches. The planner sizes panels from AO, auxiliary, closed and active dimensions. An extra Ozaki panel is used only when both panels fit. A zero batch means the mandatory store cannot fit. The resident constructor reports this condition explicitly. Smaller panels cannot eliminate a fixed storage requirement.
3. Evaluate paths using measured device rates, problem dimensions, number of roots, CSFs and nonzeros. Reject invalid calibration data. CI may use implicit products, a sparse matrix or a full eigensystem. If the device CI backend is unavailable, the solver reports host CI. No particular model of GPU is required by these policies.
4. `adaptive_precision` defaults to false. `adaptive_casscf` overrides it. `adaptive_davidson` and `adaptive_schur` inherit the CASSCF setting independently of DF screening. The explicit `trial_fp32` switch is subordinate to adaptive CASSCF. See the [guard descriptions](../../../../tools/gpu/README.md#adaptive-precision).
5. Evaluate `TrialPolicy` before forming the preconditioner. Keep the selected operator fixed through a Krylov solve. Recheck unsafe denominators. A small gap, rejected step, stalled progress or approach to convergence can restore protected products. `cumulative_recovery` is opt-in. CI trial images require independent residual checks. Trial arithmetic never relaxes a convergence threshold.

## Build, diagnose and test

The [build rules](../../../Makefile.am) compile `casscf.cu` and `ci/ci.cu` as separate CUDA translation units. Keep CUDA headers out of the host interfaces and include private `.cuh` files only in their owning translation unit. Update the object dependencies and distribution lists when adding a header. Rebuild the library and executable together after an interface change.

From the repository root, run the host tests and verify the archived data without a GPU.

```bash
python3 -B tools/gpu/test_gpu.py
python3 -B tools/gpu/research/casscf/data/audit.py
```

The [planner tests](../../../../tools/gpu/research/casscf/checks/check_plan.cc) exercise budget boundaries, precision guards and calibration failures. The [option tests](../../../../tools/gpu/research/casscf/checks/check_options.cc) cover inheritance and the separation of diagnostic flags. The [operator checks](../../../../tools/gpu/research/casscf/README.md#算子与调度检查) cover GPU-specific paths.

Production [CI tuning](ci/tuning.h) ignores the historical `BAGEL_CAS_*` and `BAGEL_CUDA_SIGMA_*` kernel overrides. Only the `probe` and `efn` targets of [research/build.sh](../../../../tools/gpu/research/build.sh) compile a private CI object with `BAGEL_CI_DIAGNOSTICS` and the [diagnostic reader](../../../../tools/gpu/research/casscf/checks/ci_diagnostics.h). A diagnostic executable must never replace a production object in the build tree.

| Log records | What to verify |
|---|---|
| `CUDA_CAS_SPECTRAL`, `CUDA_HANDOFF`, `CUDA_CAS_LEASE` | Representation, metric and actual host traffic at handoff |
| `CUDA_CAS_BUDGET`, `CUDA_CAS_SCHEDULE` | Lease charge, available bytes and panel work |
| `CUDA_CAS_PRECISION`, `CUDA_CAS_ADAPTIVE`, `CUDA_CI_PRECISION` | Policy decision, products actually executed, checks and retries |
| `CUDA_CI`, `CASOPT_PROF`, `CUDA_CASSCF energies` | CI work, macro and micro counts, stage timing and each final energy |

For a performance comparison, save the initial orbitals, integrals, root count, iteration counts and actual precision decisions. Report an independent RHF start separately. The [TPE study](../../../../tools/gpu/research/casscf/research.md) shows why a different converged branch can change the work substantially.

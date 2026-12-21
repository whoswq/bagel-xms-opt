# Numerical records for the DF-RHF precision study

**Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?**

Jianxin Cheng, Independent Researcher

This archive reproduces the analysis of the reported measurements without a GPU, BAGEL installation or network connection. It contains the norms used to compare matrix products and the scalar outputs of the electronic structure calculations. It cannot regenerate the input tensors, eigensystems or molecular orbitals. The two XYZ files give the geometries in angstrom in the original atom order.

## Reproduce the analysis

From the directory containing this file, check the distributed files before regenerating any outputs.

~~~sh
python3 -B scripts/analyze.py
python3 -B scripts/plot.py
~~~

The analysis uses the Python standard library. The figures require NumPy and Matplotlib with the noninteractive Agg backend. The tested versions appear in requirements.txt. Each figure is available in vector PDF and 600 dpi PNG. The scripts locate inputs relative to their own location. In a fresh copy, copying just inputs and scripts is sufficient to generate results and figures. If you use different software or fonts, compare numerical tables before comparing rendered files.

A successful audit means the comparisons reproduced, including deliberately retained failing controls. It does not imply that every implementation passed.

## Inputs

* **molecules.json** contains the structures, orbital and fitting basis identifiers, AO counts, auxiliary dimensions, archived summary norms and counts. Both systems use the BAGEL definitions of aug-cc-pVDZ and aug-cc-pVDZ-JKFIT. The constructed tetraphenylethene monomer has 26 carbon and 20 hydrogen atoms. Oxazole is a product check only.
* **columns.csv** contains the three deterministic strata for 32 anchors per molecule. AO indices start at zero. For anchor a = 1,...,32, nu = floor((n-1)a/32) and mu equals nu, nu-1 or floor(nu/2). Within a molecule all methods act on the same two binary64 operands. The reference R is the host binary128 product rounded to binary64. Each row retains the full column norms of R, the absolute product |M||b|, each result and its difference from R. The two original over_limit columns are dimensionless ratios, not binary flags. The article recalculates all decisions from norms.
* **runs.json** stores 30 complete TPE runs. Energy is the reported binary64 total in Hartree, residual is the final commutator RMS and iterations includes the first occupied evaluation. Read scalar energies as binary64 before subtraction to recover the stored differences. The last digits of differences formed from truncated decimal strings can differ. Only the HF module timer is used for Table 3. The occupied-build timer already includes the verification work.
* **controls.json** retains the printed SCF trajectories as eight-decimal strings, the separate first-step probes and the high-resolution fixed-orbital electronic energies. Subtract the last pair using decimal arithmetic. The two raw-integral sources in order are CPU and GPU. In the first-step probes, tagpu and tam14 use FP64 whitening with 12 and 14 exchange moduli. taoz and taoz14 use 18-modulus whitening with the same respective exchange choices. tacpu and fix/tastable denote conventional and compensated CPU evaluations.
* **metric.json** retains the host Gram comparisons and independent whitening checks. cpuMM, gpuSYRK, gpu18 and gpu20 share fixed CPU eigenpairs. cpuVD and gpuVD use uncorrected CPU and GPU factors on CPU integrals. factors.bin denotes the two-step refined GPU factor on CPU integrals. device-residual is the corresponding check on GPU integrals. These are labels, not binary files in this collection.
* **setup.json** records hardware, settings, the nine interleaved panel timings and two scalar results from the archived reports. The approximate largest eigenvalue is from the spectral metric report. The frozen-orbital total energy is from the initial-energy investigation. GPU options describe the native run, while gpu_base gives the base options to which the spectral overrides were applied.
* **subspaces.json** contains the precomputed occupied-space diagnostics from separate orbital exports. For orthonormal bases X and Y of the occupied columns transformed by the same upper Cholesky factor Q of the overlap (S = Q^T Q), the diagnostic is the spectral norm of Y - X(X^T Y). The analysis checks the exported energies against the measured runs.
* **sources.json** lists the input records and probes relative to the research directory. FILES.txt lists the packaged files.

## Run labels

| Label | Meaning |
|---|---|
| cpu, native-1 through native-3 | Conventional CPU and fully native GPU FP64 |
| spectral, device-1 through device-3 | Independent compensated CPU and refined GPU spectral paths |
| compensated, gpu, gpu2, gpu3 | Compensated CPU and 18-modulus GPU with the CPU symmetric factor |
| before, after | Single-run comparison with the CPU factor, changing the whitening path |
| cpum, test-cplain | Controlled substitution of CPU DGEMM and 20-modulus reconstruction for identical scaled CPU eigenvectors |
| fp, g18, g20 | GPU eigensolve on CPU two-center integrals with three reconstruction algorithms and 18-modulus whitening |
| shared-1 through shared-3 | Refined GPU spectral projection of CPU metric integrals, 18 moduli for projection |
| s20, on20, low | 20-modulus projection with CPU or GPU metric, and reduced memory budget control |
| v1/s18, v1/ondev | Unrefined spectral diagnostics on three CPU cores with CPU or GPU metric |
| test-gplain, test-cdirect, test-gdirect | Additional diagnostic substitutions excluded from the main timing comparisons |

## Outputs and acceptance criteria

| Paper item | Files under results |
|---|---|
| Figure 1 | sweep.csv, reference_bounds.csv, reference_counts.csv and comparisons.csv |
| Figure 2 | column_errors.csv, normalized.csv and rounding.csv |
| Figure 3 and Table 2 | methods.csv and methods.tex |
| Figure 4 | defects.csv and paths.csv, with gram.csv for the fixed-eigenpair control |
| Figure 5 | trajectories.csv and diagnostics.csv |
| Table 1 | Molecular settings in inputs/molecules.json and inputs/setup.json |
| Table 3 | calculations.csv and scf.tex |
| Other reported differences, timings and conditioning | checks.json |

The operator tolerance is t times the larger of 1 and the two output norms, with t = 1e-12 except in the sweep. The sweep holds the 18-modulus output fixed and varies the reference and t. Against either native result, the lower and upper bounds for the distance are the absolute difference and sum of the two distances to R. A column is certainly rejected when its lower bound exceeds the threshold, and certainly accepted when its upper bound does not exceed the threshold. The script requires the minimum and maximum rejection counts to coincide at every plotted point. For R the distance is measured directly. No assumption on the directions of the error vectors is needed.

The relative Frobenius error divides by the reference norm. The acceptance test uses both norms. The failed field counts violations. The abs_fallback field counts tests passing only through the absolute floor. Matrix decisions apply to the entire sampled block. Column decisions include zeros. Ratios and medians omit zero reference columns. The wins field counts nonzero columns for which a method beats both native errors strictly. The rounding estimates use the analytic model in Appendix A and measured finite-precision norms.

Converged energies are accepted only for finite results with residual below 1e-10 and absolute difference at most 1e-10 Hartree. abs_fallback is always zero for this test. The first 22 steps use a separate diagnostic threshold of max(1e-10 max(|a|, |b|), 1e-12) in Hartree. The uncertainty flag reflects the 1e-8 Hartree printing resolution for a difference. The historical trajectory is a supplementary control. It is excluded from Figure 5 and its ambiguous flags have no bearing on energy acceptance.

The 96 TPE columns do not form a random sample. Counts apply only to the sampled matrices. A close pair of independently converged energies cannot certify the exact energy. Only the matrix-product experiment has a binary128 accumulation reference.

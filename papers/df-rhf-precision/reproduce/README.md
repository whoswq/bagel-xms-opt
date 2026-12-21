# Numerical records for the DF-RHF precision study

**Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?**

Jianxin Cheng, Independent Researcher

This archive reproduces the analysis of the reported measurements without a GPU, BAGEL installation or network connection. It contains column norms and scalar outputs. It cannot regenerate integral tensors, eigensystems or molecular orbitals. The two XYZ files give the original structures in angstrom. The five-system series includes all three geometries and their units in series.json.

## Reproduce the analysis

From the directory containing this file, check the distributed files before regenerating any outputs.

~~~sh
python3 -B scripts/analyze.py
python3 -B scripts/products.py
python3 -B scripts/series.py
python3 -B scripts/plot.py
~~~

The analysis uses the Python standard library. The figures require NumPy and Matplotlib with the noninteractive Agg backend. The tested versions appear in requirements.txt. Each figure is available in vector PDF and 600 dpi PNG. The scripts locate inputs relative to their own location. In a fresh copy, copying just inputs and scripts is sufficient to generate results and figures. If you use different software or fonts, compare numerical tables before comparing rendered files.

A successful audit means the comparisons reproduced, including deliberately retained failing controls. It does not imply that every implementation passed.

## Inputs

* **molecules.json** contains the original structures, basis identifiers, dimensions, summary norms and counts. Both systems use BAGEL's aug-cc-pVDZ and aug-cc-pVDZ-JKFIT. The constructed tetraphenylethene monomer has 26 carbon and 20 hydrogen atoms. The original oxazole test covers the matrix product.
* **columns.csv** contains the three deterministic strata for 32 anchors per molecule. AO indices start at zero. For anchor a = 1,...,32, nu = floor((n-1)a/32) and mu equals nu, nu-1 or floor(nu/2). Within a molecule all methods act on the same two binary64 operands. The reference R is the host binary128 product rounded to binary64. Each row retains the full column norms of R, the absolute product |M||b|, each result and its difference from R. The two original over_limit columns are dimensionless ratios, not binary flags. The article recalculates all decisions from norms.
* **runs.json** stores 30 complete TPE runs. Energy is the reported binary64 total in Hartree, residual is the final commutator RMS and iterations includes the first occupied evaluation. Read scalar energies as binary64 before subtraction to recover the stored differences. The last digits of differences formed from truncated decimal strings can differ. Only the HF module timer is used for Table 3. The occupied-build timer already includes the verification work.
* **controls.json** retains the printed SCF trajectories as eight-decimal strings, the separate first-step probes and the high-resolution fixed-orbital electronic energies. Subtract the last pair using decimal arithmetic. The two raw-integral sources in order are CPU and GPU. In the first-step probes, tagpu and tam14 use FP64 whitening with 12 and 14 exchange moduli. taoz and taoz14 use 18-modulus whitening with the same respective exchange choices. tacpu and fix/tastable denote conventional and compensated CPU evaluations.
* **metric.json** retains the host Gram comparisons and independent whitening checks. cpuMM, gpuSYRK, gpu18 and gpu20 share fixed CPU eigenpairs. cpuVD and gpuVD use uncorrected CPU and GPU factors on CPU integrals. factors.bin denotes the two-step refined GPU factor on CPU integrals. device-residual is the corresponding check on GPU integrals. These are labels, not binary files in this collection.
* **setup.json** records hardware, settings, the nine interleaved panel timings and two scalar results from the archived reports. The approximate largest eigenvalue is from the spectral metric report. The frozen-orbital total energy is from the initial-energy investigation. GPU options describe the native run, while gpu_base gives the base options to which the spectral overrides were applied.
* **subspaces.json** contains the precomputed occupied-space diagnostics from separate orbital exports. For orthonormal bases X and Y of the occupied columns transformed by the same upper Cholesky factor Q of the overlap (S = Q^T Q), the diagnostic is the spectral norm of Y - X(X^T Y). The analysis checks the exported energies against the measured runs.
* **sources.json** lists the original input records and probes relative to the research directory. FILES.txt lists the packaged files.

## Five-system series

The new calculations are independent of the original measurements. The labels oxdz, ox, napdz, nap and tpe denote Ox/D, Ox/aD, Nap/aD, Nap/aT and TPE/aD in Table 1. Naphthalene coordinates are in bohr. The other coordinates are in angstrom. Each uses the matching JKFIT basis. The auxiliary cutoff is 1e-8 except for Nap/aT at 1e-10.

The files under **inputs/products** store seven measured panels as compressed text. The two complete oxazole panels count each pair once. The other panels use 32 anchors each. The four-thread data for the five systems are the primary comparison. The additional ox1 and ox4 panels use one and four threads, respectively, to prepare and evaluate a separate 96-column test. The analysis also selects the matching 96 rows directly from the complete ox panel as ox96. These controls are excluded from the pooled column count.

Each row includes the norm of the sequential binary128 sum H, its binary64 rounding R, their distance and the norm of the absolute product. Differences are formed in binary128 before accumulating squared norms in long double. The fields ending in _high_error and _error measure Euclidean distances to H and R, respectively. The two _vs_ozaki18 fields store the measured distances to the 18-modulus result. The analysis checks the pair order, finite norms, triangle inequalities and nearest-rounding condition. See the docstring of products.py for the output fields. In resolution.csv the gains are ratios of distances at 18 and 20 moduli. The estimated relative uncertainty of H uses the second term in Appendix A. The excess at 20 moduli is the ratio of its distance to H to the rounding distance, minus one.

**series.json** contains 77 converged records with the same SCF settings as setup.json. One MPI rank used four host threads on the GPU. CPU suffixes indicate the number of OpenMP and MKL threads. The native CPU used a CPU build. Both CPU spectral diagnostics ran on the host, linked to the CUDA build. The GPU paths used the device metric. The two research diagnostics for refinement were separate executables. All energies are in Hartree.

| Label after the system name | Calculation |
|---|---|
| cpu4, cpu8 | Native CPU |
| spec4, spec8 | Spectral CPU with split products |
| corr4, corr8 | Same spectral procedure with CPU refinement |
| native, gpu | Native GPU or spectral GPU with automatic refinement and final exchange verification |
| ref0, ref1, refauto | Instrumented spectral GPU with zero, one or automatic updates and both evaluations at the exchange switch |
| g14, g20 | Spectral GPU starting exchange at 14 moduli or using 20 moduli for the projection |
| -2, -3 | Separate launches of native and gpu for every system and of cpu4 and cpu8 for Nap/aT |

The CPU comparison uses four threads except for TPE with eight. The additional eight-thread Nap/aT runs measure sensitivity to host configuration. No timings from this series enter the paper. Two module times are retained for provenance. Concurrent CPU work, different locations of integral preparation and extra checks preclude a controlled speed comparison.

In pairs.csv each difference is the right endpoint minus the left, evaluated in binary64. The failed_paper field applies the absolute energy tolerance of 1e-10 Hartree to the indicated comparison after checking both residuals. In steps.csv the common unconverged rows use the original eight-decimal print resolution. As in Appendix C, the diagnostic threshold is max(1e-10 max(|a|, |b|), 1e-12) in Hartree. An uncertain flag marks a decision within 1e-8 Hartree of its boundary. These flags do not enter the final energy test. The switch in series.csv uses the two evaluations of the same density in refauto. The projection and exchange comparisons use independently converged runs.

## Original run labels

| Label | Meaning |
|---|---|
| cpu, native-1 through native-3 | Independent native CPU and GPU FP64 calculations with symmetric whitening |
| spectral, device-1 through device-3 | Independent compensated CPU and refined GPU spectral paths |
| compensated, gpu, gpu2, gpu3 | Compensated CPU and 18-modulus GPU with the CPU symmetric factor |
| before, after | Single-run comparison with the CPU factor, changing the whitening path |
| cpum, test-cplain | Controlled substitution of CPU DGEMM and 20-modulus reconstruction for identical scaled CPU eigenvectors |
| fp, g18, g20 | GPU eigensolve on the CPU metric, reconstruction by GPU DSYRK or Ozaki II with 18 or 20 moduli, and 18-modulus whitening |
| shared-1 through shared-3 | Refined GPU spectral whitening with the CPU metric and an 18-modulus projection |
| s20, on20, low | 20-modulus projection with CPU or GPU metric, and reduced memory budget control |
| v1/s18, v1/ondev | Unrefined GPU spectral diagnostics on three CPU cores using the CPU and GPU metrics, respectively. Both are excluded from timings |
| test-gplain, test-cdirect, test-gdirect | Additional diagnostic substitutions excluded from the main timing comparisons |

## Outputs and acceptance criteria

| Paper item | Files under results |
|---|---|
| Figure 1 | sweep.csv, reference_bounds.csv, reference_counts.csv and comparisons.csv |
| Figure 2 | column_errors.csv, normalized.csv and rounding.csv |
| Figure 3 and Table 2 | methods.csv and methods.tex |
| Figure 4 | defects.csv and paths.csv, with gram.csv for the fixed-eigenpair control |
| Figure 5 | trajectories.csv and diagnostics.csv |
| Figure 6 | series.csv, with pairs.csv and steps.csv for individual comparisons |
| Table 1 | Molecular settings in inputs/series.json and inputs/setup.json |
| Table 3 | calculations.csv and scf.tex |
| Table 4 | Absolute differences from checks.json (shift) and comparisons.csv (abs_Eh), in the order below |
| Table 5 | products.csv, products.tex and resolution.csv |
| Table 6 | series.csv and series.tex |
| Other reported differences, timings and conditioning | checks.json |

### Table 4 source records

The table quotes archived differences rounded for display. The first three rows compare GPU calculations. Only the first row supplies identical scaled CPU eigenvectors to both reconstruction algorithms.

| Comparison | Record |
|---|---|
| Reconstruction at fixed CPU eigenvectors | checks.json, cpum to test-cplain |
| Reconstruction with a GPU eigensolver | checks.json, g18 to g20 |
| Source of the metric for refined GPU whitening | checks.json, shared-1 to device-1 |
| Symmetric pair sharing the CPU factor | comparisons.csv, gpu / compensated |
| CPU switch to spectral whitening | checks.json, compensated to spectral |
| GPU switch to spectral whitening | checks.json, gpu to device-1 |
| Independent native pair | comparisons.csv, native / cpu |
| Independent spectral pair | comparisons.csv, device / spectral |

### Interpreting the original tests

Figure 1(a) compares the 18-modulus output with each reference. Table 2 compares each method with R. The identical TPE rejection counts for the two comparisons at t = 1e-12 have different meanings. For Table 2, divide the absolute bound rho in rounding.csv by the Frobenius norm of R to obtain the relative reference scale. Zero recorded distance to R does not prove an exact real product.

The operator tolerance is t times the larger of 1 and the two output norms, with t = 1e-12 except in the sweep. The sweep holds the 18-modulus output fixed and varies the reference and t. Against either native result, the lower and upper bounds for the distance are the absolute difference and sum of the two distances to R. A column is certainly rejected when its lower bound exceeds the threshold, and certainly accepted when its upper bound does not exceed the threshold. The script requires the minimum and maximum rejection counts to coincide at every plotted point. For R the distance is measured directly. No assumption on the directions of the error vectors is needed.

The relative Frobenius error in methods.csv divides by the reference norm. The max_column field is an absolute Euclidean distance. The relative column errors in Figure 2 are in column_errors.csv. The acceptance test uses both norms. The failed field counts violations. The abs_fallback field counts tests passing only through the absolute floor. Matrix decisions apply to the entire sampled block. Column decisions include zeros. Ratios and medians omit zero reference columns. The wins field counts nonzero columns for which a method beats both native errors strictly. The rounding estimates use the analytic model in Appendix A and measured finite-precision norms.

Converged energies are accepted only for finite results with residual below 1e-10 and absolute difference at most 1e-10 Hartree. abs_fallback is always zero for this test. The first 22 steps use a separate diagnostic threshold of max(1e-10 max(|a|, |b|), 1e-12) in Hartree. The uncertainty flag reflects the 1e-8 Hartree printing resolution for a difference. The historical trajectory is a supplementary control. It is excluded from Figure 5 and its ambiguous flags have no bearing on energy acceptance.

The 96 TPE columns do not form a random sample. Counts apply only to the sampled matrices. A close pair of independently converged energies cannot certify the exact energy. Only the matrix-product experiment has a binary128 accumulation reference.

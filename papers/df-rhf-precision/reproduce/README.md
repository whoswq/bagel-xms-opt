# Numerical records for the DF-RHF precision study

**Can Native FP64 Serve as an Accuracy Benchmark for GPU Quantum Chemistry?**

Jianxin Cheng, Independent Researcher

Use `reproduction.zip` to regenerate the tables and figures from the recorded column norms and SCF results. The analysis runs offline without BAGEL or a GPU. The two XYZ files give the original structures in angstrom. The five-system series includes all three geometries and their units in `inputs/series.json`.

To rerun the calculations from molecular inputs, use the separate software supplement, `df-rhf-precision-source-data-019875a.tar.xz`. It includes the modified BAGEL and GEMMul8 sources, basis sets, inputs, logs and TPE orbital coefficients. Its top-level README explains how to build the CPU and CUDA programs and run the five cases. The product tests generate their operands at run time. Neither archive contains the large intermediate matrices from the earlier TPE controls.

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

## Earlier TPE runs and product samples

* **molecules.json** contains the original structures, basis identifiers, dimensions, summary norms and counts. Both systems use BAGEL's aug-cc-pVDZ and aug-cc-pVDZ-JKFIT. The constructed tetraphenylethene monomer has 26 carbon and 20 hydrogen atoms. The original oxazole test covers the matrix product.
* **columns.csv** contains the three deterministic strata for 32 anchors per molecule. AO indices start at zero. For anchor a = 1,...,32, nu = floor((n-1)a/32) and mu equals nu, nu-1 or floor(nu/2). Within a molecule all methods act on the same two binary64 operands. The reference R is the host binary128 product rounded to binary64. Each row retains the full column norms of R, the absolute product |M||b|, each result and its difference from R. The two original over_limit columns are dimensionless ratios, not binary flags. The article recalculates all decisions from norms.
* **runs.json** stores 30 complete TPE runs. Energy is the reported binary64 total in Hartree, residual is the final commutator RMS and iterations includes the first occupied evaluation. Read scalar energies as binary64 before subtraction to recover the stored differences. The last digits of differences formed from truncated decimal strings can differ. The archived module comparison uses only the HF timer. The occupied-build timer already includes the verification work.
* **controls.json** retains the printed SCF trajectories as eight-decimal strings, the separate first-step probes and the high-resolution fixed-orbital electronic energies. Subtract the last pair using decimal arithmetic. The two raw-integral sources in order are CPU and GPU. In the first-step probes, tagpu and tam14 use FP64 whitening with 12 and 14 exchange moduli. taoz and taoz14 use 18-modulus whitening with the same respective exchange choices. tacpu and fix/tastable denote conventional and compensated CPU evaluations.
* **metric.json** retains the host Gram comparisons and independent whitening checks. cpuMM, gpuSYRK, gpu18 and gpu20 share fixed CPU eigenpairs. cpuVD and gpuVD use uncorrected CPU and GPU factors on CPU integrals. factors.bin denotes the two-step refined GPU factor on CPU integrals. device-residual is the corresponding check on GPU integrals. These are labels, not binary files in this collection.
* **setup.json** records hardware, settings, the nine interleaved panel timings and two scalar results from the archived reports. The approximate largest eigenvalue is from the spectral metric report. The frozen-orbital total energy is from the initial-energy investigation. GPU options describe the native run, while gpu_base gives the base options to which the spectral overrides were applied.
* **subspaces.json** contains the precomputed occupied-space diagnostics from separate orbital exports. For orthonormal bases X and Y of the occupied columns transformed by the same upper Cholesky factor Q of the overlap (S = Q^T Q), the diagnostic is the spectral norm of Y - X(X^T Y). The analysis checks the exported energies against the measured runs.
* **sources.json** lists the original input records and probes relative to the research directory. FILES.txt lists the packaged files.

## Five-system series

The new calculations are independent of the original measurements. The labels oxdz, ox, napdz, nap and tpe denote Ox/D, Ox/aD, Nap/aD, Nap/aT and TPE/aD in Table 1. Naphthalene coordinates are in bohr. The other coordinates are in angstrom. Each uses the matching JKFIT basis. The auxiliary cutoff is 1e-8 except for Nap/aT at 1e-10.

The files under **inputs/products** store seven measured panels as compressed text. The two complete oxazole panels count each pair once. The other panels use 32 anchors each. The four-thread data for the five systems are the primary comparison. The additional ox1 and ox4 panels use one and four threads, respectively, to prepare and evaluate a separate 96-column test. The analysis also selects the matching 96 rows directly from the complete ox panel as ox96. These controls are excluded from the pooled column count.

Each row includes the norm of the sequential binary128 sum H, its binary64 rounding R, their distance and the norm of the absolute product. Differences are formed in binary128 before accumulating squared norms in long double. The fields ending in _high_error and _error measure Euclidean distances to H and R, respectively. The two _vs_ozaki18 fields store the measured distances to the 18-modulus result. The analysis checks the pair order, finite norms, triangle inequalities and nearest-rounding condition. See the docstring of products.py for the output fields. In resolution.csv the gains are ratios of distances at 18 and 20 moduli. The estimated relative uncertainty of H uses Eq. (17) in Appendix A. The excess at 20 moduli is the ratio of its distance to H to the rounding distance, minus one.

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

## Where to find each result

| Paper item | Files and comparisons |
|---|---|
| Table 1 | Molecular inputs and dimensions in inputs/series.json, with column counts in results/products.csv |
| Figure 1 and Table 2 | results/benchmark.csv and benchmark.tex. The same GPU output is used on both sides of each comparison. |
| Figure 2 | results/whitening.csv for the nonzero columns and modulus_scan.csv for the five blocks |
| Table 3 | results/products.csv, products.tex and scales.csv, with the cancellation scale and the two native comparisons |
| Table 4 | results/comparisons.csv and crosscheck.tex from the separate TPE controls below |
| Section 4.4 and Table 5 | results/series.csv, series.tex, pairs.csv and steps.csv |
| Appendix A | results/resolution.csv, modulus_scan.csv and the H_bound_rel_est and min_ratio_est columns of whitening.csv |
| Appendices B and C | inputs/series.json, results/series.csv, defects.csv and steps.csv |

### Figure 1 and Table 2

For each system, take the record named by gpu_key in benchmark.csv. Subtract each of the CPU endpoints at the indicated CPU thread count from this same verified GPU energy. The native CPU uses symmetric whitening. The compensated spectral CPU uses the unrefined factor. The separate refined CPU serves as a sensitivity check. All residuals must be below 1e-10. A gap above 1e-10 Hartree fails the comparison. The ratio is the native gap divided by the spectral gap, computed before formatting. It measures the change in agreement between implementations. No reference energy has a known absolute error.

In pairs.csv, gpu_vs_cpu_fp64 and spectral are the two comparisons in Figure 1(a). The both_refined pair replaces only the CPU factor by the refined version. The native pair compares native CPU with native GPU and thus uses a different GPU result. The eight-thread Nap/aT checks use gpu_vs_cpu_fp64_8, spec_8_gpu and corr_8_gpu.

In Figure 1(b), keep the computed 18-modulus product O fixed. For each comparator Z, compute d = ||O - Z|| / max(1, ||O||, ||Z||) in the Frobenius norm. In benchmark.csv, d_native uses the directly measured distance to native CPU FP64 and d_high uses the distance to the unrounded binary128 sum H. The threshold is 1e-12. The script checks both decisions against the independently aggregated block tests from products.py.

### Figure 2 and Table 3

In whitening.csv, chi and the three column errors use the norm of H as the denominator. The scale is chi times the binary64 unit roundoff. The ratio estimate in Appendix A uses the smaller of the two native column errors in the numerator before subtracting the estimated accumulation bound. The modulus scan divides each block error by the native GPU block error for the same operands. Each primary AO pair enters once. There are 14,096 columns with three zeros, so the scatter plot has 14,093 rows.

In scales.csv each eta is the absolute error against H divided by 2^(-53) times absolute_product_norm. This cancels the shared column norm in Figure 2(a). The pooled rows summarize the individual nonzero columns, with no averaging of system medians. The within_factor_two column counts eta values in [0.5, 2]. The five block scales use chi_F from products.csv. The ratio eta_F divides H_rel by u_chi_F. The qu_chi_F column evaluates the classical worst-case estimate for native FP64 on the same operands. It is not an error bound for Ozaki II.

For the two native rows of each system, lower_reject and upper_accept use the absolute difference and sum of the two distances to H, respectively. The threshold is 1e-12 times the largest of one and the norms of the two outputs being compared. The script checks that each interval gives a definite decision and verifies it against the measured distance to the 18-modulus output. This test includes the three zero columns. For the worked TPE example select mu = nu = 509 in inputs/products/tpe.csv.gz.

The diagonal_error_share field reports the fraction of the squared Frobenius error from pairs with mu = nu. The script also recomputes the squared relative error from the weighted mean over the nonzero columns. Subtract H_diagonal_failed from H_failed in products.csv for the off-diagonal count. The TPE native GPU and 14-modulus rows give 13 and 18 such rejections, respectively.

The TPE block in Table 3 uses four host threads and directly measured distances. With O held fixed, native CPU and GPU references reject 46 and 45 columns, respectively. The script separately checks that the 45 rejected GPU indices coincide with those for native GPU against H. The earlier TPE sample in the archived reference plot has its own operands and counts.

### Modulus count and Appendix A

In modulus_scan.csv, group by moduli and sum smaller_both, larger_both, between and tied over the five systems. These four counts classify the nonzero columns by comparing their errors against H with both native errors. At 14 moduli they give 6,882, 6,335, 876 and 0. The separate H_failed field applies Eq. (13) to all columns, including zeros. For each block, min_ratio_est takes the minimum of the right-hand side of Eq. (18) over the two native products and all nonzero columns with the indicated modulus count substituted for O. The estimates use measured norms without directed interval rounding.

The ideal_T field gives the square root of (P - 1)/2 using the first s real INT8 moduli from [GEMMul8 3.5.7](https://github.com/RIKEN-RCCS/GEMMul8/blob/v3.5.7/src/oz2/common/table.hpp), listed in [Kawakami and Takahashi, Eq. (14)](https://arxiv.org/html/2606.29129v2#S3). For a step from s to s + 2, ideal_scale_gain is the next T divided by the current T and measured_block_gain is the current H_rel divided by the next H_rel. Both are blank at 20. The former gives the change in the ideal truncation bound. The measurements do not include the row and column exponents or operand norms needed to evaluate an implementation-specific bound.

### Table 4 source records

Each row uses one fixed GPU endpoint from the earlier TPE series in inputs/runs.json. In comparisons.csv select gpu or device in the gpu field for the symmetric or spectral row, respectively. The three CPU columns are cpu, compensated and spectral in that order. The first launch supplies the reported energy. The spectral GPU run in this control used eight host threads. Its difference of 6.82e-12 Hartree from the spectral CPU belongs to a separate experiment from the 5.46e-12 Hartree in Table 2.

The single reconstruction substitution uses the cpum to test-cplain entry of checks.json under shift. The eigenvectors and subsequent SCF procedure are fixed. The two matrix checks are cpuMM and gpu20 in gram.csv.

For Appendix B, cpu_internal_after in series.csv is the stopping value normalized by the square root of the rank. The fields cpu_before and cpu_after report the reversed association using the full product and the larger of its Frobenius norm and the square root of the rank. Both calculations use the same four-part routine. The device-residual row in defects.csv is the independent host check of the exported GPU metric and factor in the earlier TPE controls.

The fields exact_step1_est and exact_step2_est in series.csv evaluate Eq. (21) at the GPU defect measured immediately before each update. A blank second value means only one update was taken. These estimates exclude rounding in the correction and in the measurement of its defect.

## Additional diagnostics retained in the archive

The six additional plots are provided for comparison with earlier analyses and are excluded from the manuscript source archive. Each has PDF and PNG versions.

| Plot | Data in results |
|---|---|
| reference | sweep.csv, reference_bounds.csv, reference_counts.csv and comparisons.csv |
| cancellation | column_errors.csv, normalized.csv and rounding.csv |
| moduli | methods.csv and methods.tex |
| metric | defects.csv, paths.csv and gram.csv |
| trajectory | trajectories.csv and diagnostics.csv |
| series | series.csv, pairs.csv and steps.csv. The native CPU vs native GPU comparison here changes both implementations relative to the spectral pair. |

The earlier reference sweep uses columns.csv and the rounded reference R. For a native result N the distance from O to N lies between the absolute difference and sum of their distances to R. The decision is accepted only when these bounds determine the same outcome. In this earlier TPE sample both native comparators reject 45 columns at 1e-12. Zero distance to R alone cannot establish an exact product. The first-step probes, timing data and occupied-space comparisons remain in checks.json. The original SCF table is in calculations.csv and scf.tex.

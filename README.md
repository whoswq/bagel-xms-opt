# BAGEL for CPU XMS-CASPT2 and single-GPU electronic structure

This fork of BAGEL 1.2.0 accelerates XMS-CASPT2 on multicore CPUs and develops single-GPU support for closed-shell DF-RHF and state-averaged DF-CASSCF. The GPU path can prepare the CASSCF reference for a CPU XMS-CASPT2 calculation.

## CPU XMS-CASPT2

Start with the **[CPU XMS-CASPT2 optimization guide](docs/xms-opt/README.md)** for the implementation, build requirements, and performance overview. The CPU workflow covers energies, analytic nuclear gradients, nonadiabatic couplings, transition dipoles, and molecular dynamics.

| Task | Documentation |
| --- | --- |
| Build BAGEL and run a first calculation | [Quick start](docs/xms-opt/QUICKSTART.md) |
| Configure CASSCF, SMITH, and dynamics | [JSON parameter reference](docs/xms-opt/JSON_REFERENCE.md) |
| Choose a calculation or adapt an input | [XMS-CASPT2 examples](examples/xms_opt/README.md) · [Active orbital selection](examples/active_guess/README.md) |
| Compare CPU architectures and thread counts | [Benchmarks and scaling](docs/xms-opt/BENCHMARKS.md) |
| Trace an optimization to its implementation | [Release notes and development history](docs/xms-opt/CHANGELOG_AND_COMMITS.md) |

### Run the fulvene example

From the repository root, follow the [build instructions](docs/xms-opt/README.md#build-instructions) to set up MPI, Boost, and MKL. Set `BOOST_DIR` to your Boost installation. The following commands build the CPU version and run a [three-state fulvene calculation](examples/xms_opt/01_single_point_efn_det.json) with an excited-state gradient and a nonadiabatic coupling.

```bash
ENABLE_CUDA=0 bash scripts/build_local.sh
export LD_LIBRARY_PATH="$PWD/install/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_STACKSIZE=1G
install/bin/BAGEL examples/xms_opt/01_single_point_efn_det.json
```

## Single-GPU DF-RHF and DF-CASSCF

The [GPU developer guide](docs/gpu/README.md) covers [DF-RHF](docs/gpu/rhf/README.md) and [DF-CASSCF](docs/gpu/casscf/README.md). See the [build and test instructions](docs/gpu/DEVELOPMENT.md) and [current validation status](docs/gpu/STATUS.md) before running benchmarks.

For the same physical inputs, each converged RHF energy, state energy, and reported energy gap must agree with the CPU reference within **1e-9 Hartree**. The [validation rules](docs/gpu/VALIDATION.md) distinguish this comparison from solver convergence and intermediate iteration diagnostics.

- [Eight-system benchmark and inputs](tools/gpu/research/casscf/stable/README.md)
- [DF-RHF precision paper](papers/df-rhf-precision/README.md) and [reproduction package](papers/df-rhf-precision/reproduce/README.md)
- [Design decisions](docs/gpu/DECISION.md) and [roadmap](docs/gpu/ROADMAP.md)

## Upstream BAGEL

See the [original BAGEL manual](docs/origin/index.html) and [upstream README](README).

## Attribution, citation, and license

This work is a fork of **BAGEL** (Brilliantly Advanced General Electronic-structure Library, upstream 1.2.0 maintained by QSimulate, [http://www.nubakery.org](http://www.nubakery.org)) and is distributed under the **GNU General Public License v3.0 or later (`GPLv3+`)** — see [COPYING](COPYING) and upstream [README](README).

Please cite upstream BAGEL when publishing results obtained with this software.

> "BAGEL, Brilliantly Advanced General Electronic-structure Library. http://www.nubakery.org under the GNU General Public License."
>
> T. Shiozaki, *BAGEL: Brilliantly Advanced General Electronic-structure Library*, **WIREs Comput. Mol. Sci.** 8, e1331 (2018). DOI: [10.1002/wcms.1331](https://doi.org/10.1002/wcms.1331).

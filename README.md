# BAGEL for CPU XMS-CASPT2 and single-GPU electronic structure

This fork of BAGEL 1.2.0 accelerates XMS-CASPT2 on multicore CPUs and supports single-GPU DF-RHF and state-averaged DF-CASSCF. Standalone [open-shell ROHF and UHF](examples/gpu/li3/rohf.json) share the resident RHF solver, including GPU density fitting, DIIS and orbital updates. All three methods support the same [precision profiles](docs/gpu/rhf/FLOW.md). Selected integral transformations, perturbation solvers and analytic response operations also run on the GPU.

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

## Single-GPU electronic structure

The [GPU guide](docs/gpu/README.md) links to the [implementation matrix](docs/gpu/IMPLEMENTATIONS.md), [build and comparison rules](docs/gpu/DEVELOPMENT.md), [standard inputs](examples/gpu/PARAMETERS.md) and [confirmed measurements](docs/gpu/BENCHMARK.md).

Run `python3 -m tools.gpu.bench list` to inspect the suite. The default set contains eight cases. The two large GPU calculations require explicit selection.

## Upstream BAGEL

See the [original BAGEL manual](docs/origin/index.html) and [upstream README](README).

## Attribution, citation, and license

This work is a fork of **BAGEL** (Brilliantly Advanced General Electronic-structure Library, upstream 1.2.0 maintained by QSimulate, [http://www.nubakery.org](http://www.nubakery.org)) and is distributed under the **GNU General Public License v3.0 or later (`GPLv3+`)** — see [COPYING](COPYING) and upstream [README](README).

Please cite upstream BAGEL when publishing results obtained with this software.

> "BAGEL, Brilliantly Advanced General Electronic-structure Library. http://www.nubakery.org under the GNU General Public License."
>
> T. Shiozaki, *BAGEL: Brilliantly Advanced General Electronic-structure Library*, **WIREs Comput. Mol. Sci.** 8, e1331 (2018). DOI: [10.1002/wcms.1331](https://doi.org/10.1002/wcms.1331).

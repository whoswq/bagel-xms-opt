AUTOMAKE_OPTIONS = subdir-objects
SUBDIRS = util molecule integral df opt grad pt2 wfn scf multi smith prop ci response asd mat1e basis
AM_CXXFLAGS=-I$(top_srcdir)

INTLIBS = opt/libbagel_opt.la multi/zcasscf/libbagel_zcasscf.la ci/zfci/libbagel_zfci.la ci/fci/libbagel_fci.la ci/ras/libbagel_ras.la response/libbagel_response.la scf/libbagel_scf.la multi/casscf/libbagel_casscf.la pt2/libbagel_pt2.la grad/libbagel_grad.la wfn/libbagel_wfn.la df/libbagel_df.la smith/libbagel_smith.la prop/libbagel_prop.la asd/libbagel_asd.la asd/dmrg/libbagel_asd_dmrg.la asd/orbital/libbagel_asd_orbital.la asd/dimer/libbagel_dimer.la asd/multisite/libbagel_multisite.la ci/ciutil/libbagel_ciutil.la mat1e/libbagel_mat1e.la integral/libbagel_integral.la molecule/libbagel_molecule.la util/io/libbagel_io.la util/libbagel_util.la util/parallel/libbagel_parallel.la util/math/libbagel_math.la util/input/libbagel_input.la

lib_LTLIBRARIES = libbagel.la
libbagel_la_SOURCES = run_bagel.cc static.cc cc/driver.cc cc/wide_driver.cc cc/solver.cc cc/triples.cc adc/driver.cc adc/davidson.cc
libbagel_la_LIBADD = $(INTLIBS)
include_HEADERS = bagel.h

bin_PROGRAMS = BAGEL
BAGEL_SOURCES = main.cc
BAGEL_LDADD = libbagel.la $(INTLIBS)

check_PROGRAMS = TestSuite
TestSuite_SOURCES = test_main.cc
TestSuite_LDADD = libbagel.la $(INTLIBS)

# CUDA objects exchange plain descriptors and buffer pointers through host
# entry points. No device link step or CUDA headers in the CPU ABI.
cuda_common = util/cuda/runtime.cuh util/cuda/resources.h integral/cuda/integrals.cuh
cuda_basis = util/constants.h integral/cuda/basis.h integral/cuda/device_basis.cuh
cuda_ozaki_route = util/cuda/ozaki.cuh util/cuda/ozaki.h
cuda_ozaki = gpu/ozaki2.cuh gpu/packed_encode.cuh
cuda_df = util/cuda/ozaki.h df/cuda/df_jk.h df/cuda/resident_df.h df/cuda/cas_lease.h df/cuda/metric.cuh \
  df/cuda/metric_subspace.cuh df/cuda/storage.h df/cuda/pipeline.cuh
cas_cuda = multi/casscf/cuda
cuda_csf = pt2/cuda/csf.h pt2/cuda/csf_pairs.cuh $(cas_cuda)/ci/ci.h
cuda_cas = util/cuda/ozaki.h util/cuda/device_rates.h pt2/nevpt2/cuda/factors.h $(cas_cuda)/df/nevpt2.cuh df/cuda/cas_lease.h $(cas_cuda)/casscf.h $(cas_cuda)/resident.cuh $(cas_cuda)/plan.h \
  $(cas_cuda)/df/active.cuh $(cas_cuda)/df/raw.cuh $(cas_cuda)/df/raw_methods.cuh \
  $(cas_cuda)/df/reduce.cuh $(cas_cuda)/df/schedule.cuh $(cas_cuda)/df/trial.cuh $(cas_cuda)/df/trial_methods.cuh \
  $(cas_cuda)/orbital/hessian.cuh $(cas_cuda)/orbital/micro.cuh $(cas_cuda)/orbital/micro_methods.cuh \
  $(cas_cuda)/orbital/update.cuh gpu/int8_mma.cuh $(cas_cuda)/ozaki/mma.cuh \
  $(cas_cuda)/ozaki/orbital.cuh $(cas_cuda)/ozaki/project.cuh $(cas_cuda)/ozaki/project_mma.cuh \
  $(cas_cuda)/ozaki/reduce_fused.cuh $(cas_cuda)/ozaki/reduce_streamed.cuh $(cas_cuda)/ozaki/source.cuh
cuda_tiled = $(cas_cuda)/ci/paths.h $(cas_cuda)/ci/tiled/walk.cuh $(cas_cuda)/ci/tiled/budget.h \
  $(cas_cuda)/ci/tiled/gram.cuh $(cas_cuda)/ci/tiled/schedule.h
cuda_tiled_rdm = smith/caspt2/cuda/table_free_rdm.cuh smith/caspt2/cuda/table_free_rdm.h
cuda_ci = $(cuda_tiled) $(cuda_ozaki_route) $(cas_cuda)/ci/table_free.h $(cas_cuda)/ci/table_free.cuh \
  $(cas_cuda)/ci/tiled/stream.cuh $(cas_cuda)/ci/tiled/storage.cuh \
  casopt/projected_rfo.h $(cas_cuda)/plan.h $(cas_cuda)/ci/ci.h $(cas_cuda)/ci/plan.h $(cas_cuda)/ci/tuning.h \
  $(cas_cuda)/ci/davidson.cuh $(cas_cuda)/ci/precondition.h $(cas_cuda)/ci/denominator.h $(cas_cuda)/ci/denominator.cuh \
  $(cas_cuda)/ci/graph_base.cuh $(cas_cuda)/ci/wide.cuh \
  $(cas_cuda)/ci/blocks.h $(cas_cuda)/ci/blocks.cuh $(cas_cuda)/ci/history.cuh \
  $(cas_cuda)/ci/gram.cuh $(cas_cuda)/ci/gram_kernels.cuh $(cas_cuda)/ci/matrix.cuh $(cas_cuda)/ci/schur.h $(cas_cuda)/ci/schur.cuh \
  $(cas_cuda)/ci/sigma.cuh $(cas_cuda)/ci/spin.h $(cas_cuda)/ci/spin.cuh $(cas_cuda)/ci/spmm.cuh \
  $(cas_cuda)/ci/trust_region.h $(cas_cuda)/ci/trust_region.cuh

cuda_response_headers = grad/cas_shells.h grad/cas_shells.cuh grad/y_density.h grad/y_density.cuh \
  grad/z_ci.h grad/z_ci.cuh grad/ci_projection.h grad/ci_projection.cuh \
  grad/z_gram.cuh grad/z_operator.cuh grad/z_orbital.cuh util/math/cas_response.h

if BAGEL_CUDA
AM_CXXFLAGS += -DBAGEL_CUDA
libbagel_la_LIBADD += libbagel_cuda.a
cuda_objects = cuda_adc.o cuda_cc.o cuda_wide.o cuda_triples.o cuda_integrals.o cuda_df_gradient.o cuda_df.o cuda_scf.o cuda_backend.o cuda_ci.o cuda_nevpt2.o cuda_nevpt2_gram.o \
  cuda_caspt2.o cuda_caspt2_residual.o cuda_caspt2_denominator.o cuda_caspt2_k2ext.o cuda_caspt2_fock.o cuda_caspt2_rdm.o cuda_caspt2_deci.o cuda_response.o
cuda_compile = $(NVCC) -O3 -Xcompiler=-fPIC -I$(top_srcdir) -I. $(NVCCFLAGS)

libbagel_cuda.a: $(cuda_objects)
	$(AR) rcs $@ $^

cuda_adc.o: $(srcdir)/adc/solver.cu adc/solver.h adc/action.h adc/search.cuh adc/transform.cuh adc/fold.cuh adc/accelerate.cuh $(cuda_ozaki_route) df/cuda/cas_lease.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) -c $< -o $@
cuda_cc.o: $(srcdir)/cc/cuda/solver.cu cc/cc3.h cc/cuda/cc3.cuh cc/cuda/cc3_gemm.cuh cc/cuda/cc3_tensor.cuh cc/cuda/cc3_search.cuh cc/eom.h cc/eom_sigma.h cc/eom_fold.h cc/solver.h cc/cuda/precision.cuh $(cuda_ozaki_route) cc/cuda/z.cuh cc/paired.h cc/ccsd.h cc/iterate.h cc/ladder.h cc/triples_plan.h cc/triples_spin.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) -c $< -o $@
cuda_wide.o: $(srcdir)/cc/cuda/wide.cu cc/cuda/wide_device.cuh cc/wide_pairs.h cc/wide.h cc/ladder.h cc/solver.h cc/cuda/z.cuh cc/paired.h cc/ccsd.h $(cuda_ozaki_route) util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) -I.. -c $< -o $@
cuda_triples.o: $(srcdir)/cc/cuda/triples.cu cc/cuda/panels.cuh $(cuda_ozaki_route) cc/triples.h cc/triples_spin.h cc/triples_plan.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) -c $< -o $@
cuda_response.o: $(srcdir)/grad/cas_response.cu $(cas_cuda)/plan.h $(cas_cuda)/ci/plan.h $(cas_cuda)/ci/gram_kernels.cuh $(cuda_response_headers) \
  integral/cuda/df_gradient.h integral/cuda/basis.h util/cuda/runtime.cuh util/cuda/resources.h $(cuda_ozaki_route) $(cuda_csf)
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_df_gradient.o: $(srcdir)/integral/cuda/df_gradient.cu integral/cuda/df_gradient.h $(cuda_common) $(cuda_basis) integral/cuda/rys.cuh integral/cuda/high_rys.cuh rys_tables.inc
	$(cuda_compile) -Xcompiler=-fopenmp --default-stream per-thread -c $< -o $@
cuda_integrals.o: $(srcdir)/integral/cuda/integrals.cu $(cuda_common) $(cuda_basis) integral/cuda/rys.cuh integral/cuda/high_rys.cuh rys_tables.inc
	$(cuda_compile) -c $< -o $@
cuda_df.o: $(srcdir)/df/cuda/df_jk.cu $(cuda_common) $(cuda_basis) $(cuda_df) $(cuda_ozaki)
	$(cuda_compile) -c $< -o $@
cuda_scf.o: $(srcdir)/scf/hf/cuda/resident.cu scf/hf/cuda/resident.h $(cuda_ozaki_route) util/cuda/runtime.cuh util/cuda/resources.h \
  df/cuda/df_jk.h df/cuda/storage.h integral/cuda/basis.h
	$(cuda_compile) -c $< -o $@
cuda_caspt2.o: $(srcdir)/smith/caspt2/cuda/subspace.cu smith/caspt2/cuda/device.h smith/caspt2/cuda/subspace.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_residual.o: $(srcdir)/smith/caspt2/cuda/residual.cu smith/caspt2/cuda/residual.h smith/caspt2/cuda/subspace.h \
  smith/caspt2/cuda/device.h util/cuda/device_rates.h \
  smith/caspt2/cuda/msmr.h smith/caspt2/cuda/msmr.cuh smith/caspt2/cuda/msmr_transform.cuh \
  smith/caspt2/cuda/schur.cuh smith/caspt2/cuda/pairs.cuh smith/caspt2/cuda/triples.cuh util/cuda/runtime.cuh util/cuda/resources.h $(cuda_ozaki_route)
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_denominator.o: $(srcdir)/smith/caspt2/cuda/denominator.cu smith/caspt2/cuda/denominator.h smith/caspt2/cuda/device.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_fock.o: $(srcdir)/smith/caspt2/cuda/fock.cu smith/caspt2/cuda/fock.h smith/caspt2/cuda/device.h util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_k2ext.o: $(srcdir)/smith/caspt2/cuda/k2ext.cu smith/caspt2/cuda/k2ext.h smith/caspt2/cuda/device.h util/cuda/runtime.cuh util/cuda/resources.h \
  $(cuda_ozaki_route)
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_deci.o: $(srcdir)/smith/caspt2/cuda/deci.cu smith/caspt2/cuda/deci.h smith/caspt2/cuda/deci_graph.h smith/caspt2/generated_v2/deci_opaque.cuh smith/caspt2/cuda/device.h util/cuda/runtime.cuh util/cuda/resources.h \
  smith/caspt2/cuda/contract_plan.h util/cuda/device_rates.h $(cuda_ozaki_route)
	$(cuda_compile) --default-stream per-thread -c $< -o $@
cuda_caspt2_rdm.o: $(srcdir)/smith/caspt2/cuda/rdm.cu $(cuda_tiled) $(cuda_tiled_rdm) $(cuda_ozaki_route) \
  smith/caspt2/cuda/rdm.h smith/caspt2/cuda/device.h $(cuda_csf) util/cuda/runtime.cuh util/cuda/resources.h
	$(cuda_compile) -c $< -o $@
cuda_nevpt2_gram.o: $(srcdir)/pt2/nevpt2/cuda/gram.cu pt2/nevpt2/cuda/gram.h $(cuda_csf) util/cuda/runtime.cuh util/cuda/resources.h \
  pt2/nevpt2/cuda/ozaki.cuh pt2/nevpt2/cuda/external.h $(cuda_ozaki_route)
	$(cuda_compile) -c $< -o $@
cuda_nevpt2.o: $(srcdir)/pt2/nevpt2/cuda/external.cu pt2/nevpt2/cuda/ozaki.cuh pt2/nevpt2/cuda/external.h \
  util/cuda/runtime.cuh util/cuda/resources.h $(cuda_ozaki_route)
	$(cuda_compile) -c $< -o $@
cuda_ci.o: $(srcdir)/$(cas_cuda)/ci/ci.cu util/cuda/runtime.cuh util/cuda/resources.h $(cuda_ci)
	$(cuda_compile) -c $< -o $@
cuda_backend.o: $(srcdir)/$(cas_cuda)/casscf.cu $(cuda_common) $(cuda_ozaki) $(cuda_cas)
	$(cuda_compile) -c $< -o $@

rys_tables.inc: $(srcdir)/integral/cuda/tables.py integral/rys/_eriroot_1.cc integral/rys/_eriroot_2.cc \
  integral/rys/_eriroot_3.cc integral/rys/_eriroot_4.cc integral/rys/_eriroot_5.cc integral/rys/_eriroot_6.cc \
  integral/rys/_eriroot_7.cc integral/rys/_eriroot_8.cc integral/_carsph_20.cc integral/_carsph_30.cc \
  integral/_carsph_40.cc integral/_carsph_50.cc integral/_carsph_60.cc
	$(PYTHON) $< >$@.tmp && mv $@.tmp $@
CLEANFILES = $(cuda_objects) libbagel_cuda.a rys_tables.inc rys_tables.inc.tmp
endif

EXTRA_DIST = $(cuda_tiled_rdm) ci/fci/native_csf/table_free.h ci/fci/native_csf/canonical_rdm.h \
  multi/casscf/table_free_fci.h $(cas_cuda)/ci/capacity.h $(cas_cuda)/ci/table_free_guess.h $(cas_cuda)/ci/table_free_model.h \
  integral/cuda/df_gradient.cu integral/cuda/df_gradient.h grad/cas_response.cu $(cuda_response_headers) $(cuda_ozaki_route) \
  smith/caspt2/cuda/fock.cu smith/caspt2/cuda/fock.h \
  smith/caspt2/cuda/k2ext.cu smith/caspt2/cuda/k2ext.h \
  smith/caspt2/cuda/denominator.cu smith/caspt2/cuda/denominator.h \
  smith/caspt2/cuda/residual.cu smith/caspt2/cuda/residual.h smith/caspt2/cuda/device.h \
  smith/caspt2/cuda/schur.cuh smith/caspt2/cuda/pairs.cuh smith/caspt2/cuda/triples.cuh \
  smith/caspt2/gradient_cache.h smith/caspt2/host_schur.h smith/caspt2/solver_vectors.h smith/caspt2/solver_recycling.h \
  smith/caspt2/cuda/msmr.h smith/caspt2/cuda/msmr.cuh smith/caspt2/cuda/msmr_transform.cuh \
  smith/caspt2/msmr_residual.h \
  smith/caspt2/resident_layout.h smith/caspt2/resident_solver.h smith/caspt2/solver_budget.h smith/caspt2/ci_projection.h \
  smith/caspt2/cuda/contract_plan.h smith/caspt2/gradient_df.h \
  smith/caspt2/cuda/subspace.cu smith/caspt2/cuda/subspace.h \
  smith/caspt2/deci_schedule.h smith/caspt2/deci_join.h smith/caspt2/density_pairs.h \
  smith/caspt2/generated_v2/deci_plan.h smith/caspt2/generated_v2/deci_opaque.cuh \
  smith/caspt2/generated_v2/auto_v2_mscaspt2_deci2q.h smith/caspt2/cuda/deci_graph.h \
  smith/caspt2/cuda/deci.cu smith/caspt2/cuda/deci.h \
  smith/caspt2/cuda/rdm.cu smith/caspt2/cuda/rdm.h pt2/cuda/csf.h pt2/cuda/csf_pairs.cuh \
  casopt/pt2_handoff.h pt2/nevpt2/cuda/ozaki.cuh pt2/nevpt2/cuda/gram.cu pt2/nevpt2/cuda/gram.h \
  pt2/nevpt2/cuda/external.cu pt2/nevpt2/cuda/external.h ci/fci/projected.h \
  pt2/nevpt2/blocked.h pt2/nevpt2/projected.h pt2/mrpt/generated.h \
  $(cuda_common) $(cuda_basis) $(cuda_ozaki) $(cuda_df) $(cuda_cas) \
  $(cuda_ci) $(cas_cuda)/ci/ci.cu $(cas_cuda)/casscf.cu df/cuda/df_jk.cu integral/cuda/integrals.cu integral/cuda/rys.cuh integral/cuda/high_rys.cuh \
  integral/cuda/tables.py df/deferred_df.h scf/hf/cuda/resident.cu scf/hf/cuda/resident.h \
  $(cas_cuda)/options.h util/cuda/options.h casopt/orbital_extrapolation.h

AUTOMAKE_OPTIONS = subdir-objects
noinst_LTLIBRARIES = libbagel_wfn.la
libbagel_wfn_la_SOURCES = reference.cc zreference.cc relreference.cc rdm.cc geometry.cc localization.cc \
                          coeff.cc zcoeff.cc contractmat.cc get_energy.cc hcoreinfo.cc fmminfo.cc dyson.cc \
                          active_guess/active_guess.cc active_guess/targets.cc active_guess/select.cc
noinst_HEADERS = active_guess/active_guess.h active_guess/targets.h active_guess/select.h
EXTRA_DIST = active_guess/minao.inc active_guess/LICENSE.minao active_guess/NOTICE.minao
AM_CXXFLAGS=-I$(top_srcdir)

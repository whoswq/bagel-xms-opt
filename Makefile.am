SUBDIRS = src
ACLOCAL_AMFLAGS = -I m4

EXTRA_DIST = README.md AGENTS.md scripts/build_local.sh scripts/dist_sources.py tools/gpu/research/gpu4pyscf/requirements.txt
dist-hook:
	$(PYTHON) "$(srcdir)/scripts/dist_sources.py" "$(srcdir)" "$(distdir)"

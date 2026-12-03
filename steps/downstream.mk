# steps/downstream.mk — run YAML build tests, here or from another repository.
#
# WHAT IT IS FOR
#   A step's build tests are fixtures: a directory holding a buildtest.yaml (and
#   usually a build.yaml). A fixture with no pytest wrapper (no test_*.py in the
#   mirrored test/<name>/ dir) is "YAML-only". This fragment runs each YAML-only
#   fixture as one make target, through pytest and the YAML-only runner
#   (test/libgbtest/buildrunner/yaml_only_runner.py): per-fixture timeouts from
#   timeout_minutes, the spec's markers, JUnit output, and requirement skips.
#
#   steps/common.mk includes it, so every step here has these targets. It is also
#   meant to be included from ANOTHER repository that has granite.build as a git
#   submodule, to run granite.build's step fixtures against that repository's own
#   environment. It never assumes it sits inside granite.build's steps/ tree and
#   uses none of common.mk's variables, so it works from any directory.
#
# DOWNSTREAM LAYOUT (another repo, granite.build checked out as a submodule)
#   granite.build/                         the submodule
#   steps/aux/byoc/skypilot/Makefile       a per-step Makefile (below)
#   steps/aux/byoc/skypilot/test-data/<name>/
#     build.yaml                           copied from an upstream fixture, then owned
#                                          here; environment_uri: file:.
#     environment.yaml                     this repo's environment
#     buildtest.yaml                       see below
#
#   Each test is a complete fixture of its own. Its buildtest.yaml points at the
#   step under test in the submodule:
#     space_uri:  ${GB_CHECKOUT}/configurations/spaces/local
#     requires: {secrets: [MY_CLUSTER_SSH_KEY]}
#     target_expectations: [...]            this environment's expected counts
#   (fields: docs/cli/gbtest-cli-reference.md; walkthrough: steps/README.md,
#   "Running a step's build tests from another repository").
#
# MINIMAL PER-STEP MAKEFILE (downstream)
#   GB_ROOT := $(abspath ../../../../granite.build)   # the submodule
#   export GB_CHECKOUT := $(GB_ROOT)                   # for ${GB_CHECKOUT} in specs
#   include $(GB_ROOT)/steps/downstream.mk
#
# TARGETS
#   buildtests          run every YAML-only fixture under $(BUILDTEST_DIR)/, one
#                       target each. `make buildtests` stops at the first failure;
#                       `make -k buildtests` runs them all. Either way the exit
#                       status is non-zero if any failed. Do not use -j for
#                       SkyPilot fixtures: parallel launches on one cluster race.
#   buildtests-<name>   run the fixture $(BUILDTEST_DIR)/<name>/ only; <name> is its
#                       path there, so a nested fixture is e.g. buildtests-slurm/cpu
#   buildtests-list     print the fixtures found, those a wrapper owns, and those
#                       excluded
#
# VARIABLES (override on the command line or before the include)
#   GB_ROOT               granite.build checkout (default: this file's parent dir)
#   BUILDTEST_DIR         where the fixtures are, relative to the current dir
#                         (default: test-data)
#   BUILDTEST_WRAPPER_DIR where pytest wrappers are; a fixture with
#                         <dir>/<name>/test_*.py is left to its wrapper
#                         (default: test)
#   BUILDTEST_EXCLUDE     fixture names to skip, here and in common.mk's `make test`
#                         (default: none)
#   BUILDTEST_ARGS        extra pytest args, e.g. --junitxml=report.xml or
#                         --keep-build-dir=/tmp/builds (default: none)
#   BUILDTEST_ALLOW_SKIPS `true` accepts a run in which every test skipped (an
#                         unmet `requires`); by default it fails (default: false)
#   VENV_DIR              virtualenv with granite.build installed
#                         (default: $(GB_ROOT)/.venv)
#   BUILDTEST_PYTEST      the pytest command (default: $(VENV_DIR)/bin/python -m pytest)
#   GB_ENVIRONMENT        defaulted to STANDALONE (and GBTEST_STANDALONE_ENVIRONMENT
#                         to STAGING) only when unset, as `make test` does
#
# NOT AVAILABLE DOWNSTREAM
#   common.mk's targets (space, image, publish-step, check-published, test) need a
#   step's source tree and work only inside granite.build's steps/.

# Must be first: names this file while it is the last one read.
DOWNSTREAM_MK_DIR := $(dir $(lastword $(MAKEFILE_LIST)))

GB_ROOT               ?= $(abspath $(DOWNSTREAM_MK_DIR)..)
BUILDTEST_DIR         ?= test-data
BUILDTEST_WRAPPER_DIR ?= test
BUILDTEST_EXCLUDE     ?=
BUILDTEST_ARGS        ?=
BUILDTEST_ALLOW_SKIPS ?= false
VENV_DIR              ?= $(GB_ROOT)/.venv
BUILDTEST_PYTEST      ?= $(VENV_DIR)/bin/python -m pytest
BUILDTEST_RUNNER      := $(GB_ROOT)/test/libgbtest/buildrunner/yaml_only_runner.py
BUILDTEST_TEST_CLASS  := TestYamlOnlyFixture

# Fixture names: the path of each buildtest.yaml's directory under
# $(BUILDTEST_DIR)/, at any depth (e.g. slurm-cpu, or slurm/cpu), but not one in
# $(BUILDTEST_DIR)/ itself nor under a site-env, __pycache__ or dot directory --
# the rule of yaml_only_runner.yaml_only_fixtures, which a unit test
# (test/unit/asset/test_downstream_mk.py) keeps in step with this one. Then minus
# those a wrapper owns (yaml_only_runner.has_wrapper) and the excluded.
_BUILDTEST_FOUND := $(sort $(shell [ -d '$(BUILDTEST_DIR)' ] && cd '$(BUILDTEST_DIR)' && \
	find . -mindepth 2 -name buildtest.yaml -not -path '*/.*/*' \
		-not -path '*/site-env/*' -not -path '*/__pycache__/*' | \
	sed -e 's|^\./||' -e 's|/buildtest\.yaml$$||'))
_BUILDTEST_OWNED := $(strip $(foreach n,$(_BUILDTEST_FOUND),$(if $(wildcard $(BUILDTEST_WRAPPER_DIR)/$(n)/test_*.py),$(n))))
BUILDTEST_NAMES  := $(filter-out $(BUILDTEST_EXCLUDE) $(_BUILDTEST_OWNED),$(_BUILDTEST_FOUND))
BUILDTEST_TARGETS := $(addprefix buildtests-,$(BUILDTEST_NAMES))

# The two generated tests of fixture <name>, by node id (exact, unlike -k).
buildtest-node-ids = '$(BUILDTEST_RUNNER)::$(BUILDTEST_TEST_CLASS)::test_runner[$(1)]' \
	'$(BUILDTEST_RUNNER)::$(BUILDTEST_TEST_CLASS)::test_runner_cancellation[$(1)]'

.PHONY: buildtests buildtests-list $(BUILDTEST_TARGETS)

buildtests: $(BUILDTEST_TARGETS)
	@$(if $(BUILDTEST_NAMES),true,echo "[buildtests] no YAML-only fixtures under $(BUILDTEST_DIR)/; nothing to run.")

buildtests-list:
	@echo "YAML-only fixtures (make buildtests-<name>): $(or $(BUILDTEST_NAMES),none)"
	@echo "owned by a pytest wrapper in $(BUILDTEST_WRAPPER_DIR)/: $(or $(_BUILDTEST_OWNED),none)"
	@echo "excluded (BUILDTEST_EXCLUDE): $(or $(filter $(BUILDTEST_EXCLUDE),$(_BUILDTEST_FOUND)),none)"

# -s: SkyPilot build tests need uncaptured stdout (see PYTEST_CAPTURE in common.mk).
$(BUILDTEST_TARGETS): buildtests-%:
	@echo "[buildtests] $(BUILDTEST_DIR)/$*"
	@GB_ENVIRONMENT="$${GB_ENVIRONMENT:-STANDALONE}" \
	GBTEST_STANDALONE_ENVIRONMENT="$${GBTEST_STANDALONE_ENVIRONMENT:-STAGING}" \
	$(BUILDTEST_PYTEST) -s $(call buildtest-node-ids,$*) \
		--yaml-fixture-root=$(BUILDTEST_DIR) \
		--yaml-fixture-wrapper-root=$(BUILDTEST_WRAPPER_DIR) \
		$(if $(filter true,$(BUILDTEST_ALLOW_SKIPS)),,--fail-if-all-skipped) \
		$(BUILDTEST_ARGS)

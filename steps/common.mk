# steps/common.mk — shared conventions for generating Granite.build step directories.
#
# Each step's environment dir (e.g. steps/aux/byoc/skypilot) has a thin Makefile that
# sets a few variables and then `include`s this file. It provides the canonical
# targets used across all steps:
#
#   image         build the custom image from ./Dockerfile for $(PLATFORM)
#                 (custom image steps only; cross-builds on an Apple Silicon host)
#   publish-image push the image to $(REGISTRY)                  (custom image steps only)
#   space         render step-template.yaml + a generated space.yaml into a
#                 self-contained Space directory ($(SPACE_DIR)/) and bundle src/
#   publish-step  render the step into the committed assets tree
#                 (configurations/assets/environments/<env>/steps/<name>/) and copy
#                 its per-cluster build tests into the parallel top-level trees
#                 test/steps/<name>/<env>/<cluster>/ (tests) and
#                 test-data/steps/<name>/<env>/<cluster>/ (fixtures, with their
#                 space_uri repointed at the published step). NOT part of all.
#   check-published verify the committed generated artifacts still match a fresh
#                 render of the current source (re-renders to a temp dir with the
#                 already-committed image ref, so it is immune to the image-tag
#                 SHA and flags only genuine content drift); exit 1 on drift
#   all           end-to-end: image + publish-image + space (image steps),
#                 or just space (non-custom-image steps)
#   test          render the Space (via `space`) and build the image locally
#                 (via `image`; no-op/no publish for non-custom-image steps), then run
#                 the step's Python tests in $(TEST_DIR)/ (adjacent to src/,
#                 organised in per-cluster subdirs; not bundled)
#   test-setup    OPTIONAL per-step hook: stand up any infrastructure the step's
#                 tests need (e.g. a local Docker SLURM cluster). Run it once
#                 before `make test`; it is deliberately NOT a prerequisite of
#                 `test`. common.mk supplies a no-op default; a step overrides it
#                 (see HAS_TEST_SETUP below)
#   clean         remove the generated Space directory
#   help          list the targets and point at the shared steps/README.md
#
# Variables an includer MUST/MAY set BEFORE the include:
#   STEP_NAME    (required) logical step name, e.g. "byoc"
#   REGISTRY     (required for image steps) image registry+namespace, e.g.
#                quay.io/my-org — no default; error if unset for an image step
#   HAS_TEST_SETUP  (optional) set to `true` when the step defines its OWN
#                `test-setup` target (below the include). common.mk then skips its
#                no-op default so there is no "overriding recipe" warning. A step
#                with test infrastructure sets this and delegates to the repo-root
#                Makefile, e.g.  test-setup:  $(MAKE) -C $(REPO_ROOT) slurm-setup
#   STEP_PUBLISHABLE  (optional, default `true`) set to `false` for a step that must
#                never be promoted into the committed assets tree (e.g. an exemplar
#                kept only as a template). `publish-step` runs only when the value is
#                exactly `true`; any other value (`false`, `False`, `no`, `0`, empty)
#                makes it refuse. `space`, `image` and `test` are unaffected. Use
#                `override STEP_PUBLISHABLE := false` so a command-line or environment
#                value cannot re-enable it.
#
# Whether a step builds a custom image is auto-detected: if a Dockerfile sits
# next to the including Makefile, `image`/`publish-image` are real and the
# generated step.yaml gets an image_id; otherwise they are no-ops (the byoc
# case, which runs in a public image). No flag to keep in sync.
#
# Variables a caller may override on the command line or in the environment:
#   DOCKER      container tool          (default: podman)
#   DOCKERFILE  Dockerfile to detect/build (default: Dockerfile)
#   PLATFORM    target build platform   (default: linux/amd64)
#   IMAGE_NAME     image repository          (default: steps/<step path>/<env>, one per step)
#   IMAGE_VERSION  version part of the tag   (default: git short SHA, else "latest")
#   IMAGE_TAG      image tag                 (default: $(IMAGE_VERSION))
#   IMAGE_REVISION the image's org.opencontainers.image.revision label (default:
#                  the git HEAD sha, with -dirty when this step's dir has changes)
#   QUAY_API_TOKEN quay.io OAuth token in the ENVIRONMENT; publish-image creates a new
#                  repository public with it (default: unset, no API call)
#   STEP_ENV    step's environment segment      (default: this Makefile's dir name)
#   PUBLISH_STEP_DIR  where `publish-step` renders the step (default: the env-nested
#                     assets path configurations/assets/environments/<env>/steps/<path>)
#   PUBLISH_TEST_DIR  where `publish-step` copies build tests (default: test/steps/<path>/<env>)
#   PUBLISH_TESTDATA_DIR  where `publish-step` copies fixtures (default: test-data/steps/<path>/<env>)
# where <path> is STEP_PATH — the step's dir relative to the enclosing steps/,
# minus the trailing <env> segment. For a flat step (steps/<name>/<env>) it equals
# STEP_NAME; for a nested step (steps/<a>/<b>/<env>) it is <a>/<b>, preserving the
# authoring nesting end-to-end (published tree, tests, and the step URI). See the
# STEP_PATH derivation below.
#
# The rendered $(SPACE_DIR)/ directory (named "space" by default) is a
# self-contained Granite.build Space. Point a build test / build.yaml at it via
#   space_uri: <path to steps/aux/byoc/skypilot/space>
# and reference the step by the stable URI  step_uri: space://steps/$(STEP_PATH)
# — everything else (environments, monitors, other steps) resolves through the
# generated space.yaml's base_uris chain to $(SPACE_BASE_URI).

# ---- Required / defaulted inputs -------------------------------------------

ifndef STEP_NAME
$(error STEP_NAME must be set by the including Makefile before its 'include .../common.mk' line)
endif

# A step builds a custom image iff a Dockerfile is present next to its Makefile.
# STEP_USES_IMAGE is derived from that presence, so an includer never sets it.
DOCKERFILE      ?= Dockerfile
STEP_USES_IMAGE := $(if $(wildcard $(DOCKERFILE)),true,false)

DOCKER     ?= podman

# Target platform for the image build. Defaults to linux/amd64 because SkyPilot
# provisions x86 nodes; on an Apple Silicon host this cross-builds. Both
# `podman build` and `docker build` (BuildKit) accept --platform and keep the
# result in the local image store.
PLATFORM   ?= linux/amd64

# steps/scripts/image-support, passed to the image build as the named build context
# `image-support`: a Dockerfile's last root step bind-mounts it to write /licenses
# (see steps/README.md, "Licenses in images"). Needs podman 4.3+ or
# docker with BuildKit.
IMAGE_SUPPORT_DIR ?= $(abspath $(COMMON_MK_DIR)scripts/image-support)

# Image registry + namespace (e.g. quay.io/my-org). This has NO default: an image
# step must declare where its image is published. The including Makefile is
# expected to set it (e.g. 'REGISTRY := quay.io/my-org'); it can still be
# overridden on the command line (make ... REGISTRY=quay.io/my-org). Enforced for
# custom image steps only — byoc-style steps build no image and need no registry.
ifeq ($(STEP_USES_IMAGE),true)
ifeq ($(strip $(REGISTRY)),)
$(error REGISTRY is not set. Define it in the including Makefile (e.g. 'REGISTRY := quay.io/my-org') or pass it on the command line: make ... REGISTRY=quay.io/my-org)
endif
endif

# Every custom step image gets its own repository, named after the step's
# directory, and the tag is the version (#229): steps/train/openinstruct-sft/skypilot
# builds $(REGISTRY)/steps/train/openinstruct-sft/skypilot:<IMAGE_VERSION>. Override
# IMAGE_NAME for another repository, or IMAGE_TAG to set the whole tag yourself.
# `?=` keeps them recursive: STEP_PATH and STEP_ENV are assigned further down
# this file.
IMAGE_NAME    ?= steps/$(STEP_PATH)/$(STEP_ENV)
# The version part of the tag. Defaults to the git short SHA (else "latest") so
# iterative builds get a unique, traceable tag; a step pins a release in its
# Makefile, e.g. IMAGE_VERSION ?= 0.1.0.
IMAGE_VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo latest)
IMAGE_TAG     ?= $(IMAGE_VERSION)
# The commit an image was built from, as its OCI revision label, so a pinned tag
# can be traced back to its sources (`podman image inspect --format
# '{{ index .Labels "org.opencontainers.image.revision" }}'`). -dirty: the step's
# directory had uncommitted changes, so the commit alone does not reproduce it.
IMAGE_REVISION ?= $(shell git rev-parse HEAD 2>/dev/null || echo unknown)$(if $(shell git status --porcelain -- . 2>/dev/null),-dirty)

# Registry host (e.g. quay.io) parsed from REGISTRY (quay.io/my-org) — this is
# what `docker login` authenticates against. Used only by publish-image's
# optional non-interactive login below.
REGISTRY_HOST := $(firstword $(subst /, ,$(REGISTRY)))
# podman can scope a login to the namespace (quay.io/my-org), which leaves the
# user's other logins on that host alone; docker logs in per host only.
REGISTRY_LOGIN = $(if $(filter podman,$(notdir $(firstword $(DOCKER)))),$(REGISTRY),$(REGISTRY_HOST))

# publish-image refuses to push a tag that already exists on the registry: a tag
# pins an image (and SLURM's image cache keys its .sqsh by tag, so a re-pushed
# tag never reaches it). Bump IMAGE_VERSION instead, or set PUBLISH_OVERWRITE=true
# (exactly `true`) to replace the tag on purpose.
PUBLISH_OVERWRITE ?= false

# After the push, publish-image attaches an SPDX 2.3 SBOM of the image to its
# registry digest (#948): scripts/publish-sbom.sh scans the image with syft and
# attaches the result as an OCI referrer with oras, keeping a copy under SBOM_DIR.
# If that fails, publish-image fails with the image already pushed; `make sbom`
# then retries just the SBOM. SKIP_SBOM=true (exactly `true`) pushes without one.
# SYFT_IMAGE, ORAS_IMAGE and SBOM_DIR are empty here so the script's own pins and
# default apply; set them to override.
SKIP_SBOM  ?= false
SYFT_IMAGE ?=
ORAS_IMAGE ?=
SBOM_DIR   ?=

# `make test` for a custom-image step WARNS (and still runs the tests) when IMAGE_REF
# is already published as a DIFFERENT image than the one it just built, or when it
# cannot compare them: SkyPilot build tests (aws, SLURM, k8s) pull the published
# image, not the local build, so with a pinned IMAGE_VERSION a Dockerfile edit would
# otherwise pass silently against the old image. The comparison uses podman image
# IDs; with another DOCKER it is skipped with a note. TEST_PUBLISHED=true (exactly
# `true`) skips the check, and its registry query, entirely.
TEST_PUBLISHED ?= false

# quay.io only: with QUAY_API_TOKEN (an OAuth token with the "Create Repositories"
# scope) in the ENVIRONMENT, publish-image creates a repository that does not exist
# yet as PUBLIC through quay's API before the first push. A repository created by
# a push is private, and SkyPilot pulls the image anonymously. Without the token,
# publish-image refuses a new repository rather than create a private one; create
# it as Public in the quay UI first, then publish.
QUAY_API ?= https://quay.io/api/v1

# IMAGE_REF is the fully qualified image reference (e.g. quay.io/org/img:tag)
# that `make space` substitutes into the template's ${IMAGE_REF} token. The
# template wraps it as SkyPilot `docker:${IMAGE_REF}`. It is empty for non-custom-image
# steps, whose templates carry no ${IMAGE_REF} token and select their image via
# runtime Jinja instead. Both the image/publish-image recipes and the render use
# this same value, so there is one source of truth.
ifeq ($(STEP_USES_IMAGE),true)
IMAGE_REF = $(REGISTRY)/$(IMAGE_NAME):$(IMAGE_TAG)
else
IMAGE_REF =
endif

# Name of the generated Space directory, created as ./$(SPACE_DIR) next to the
# Makefile and referenced from a build test/build.yaml by `space_uri` plus
# `space://steps/$(STEP_PATH)`. It is a self-contained Space: a generated
# space.yaml (whose base_uris chain to $(SPACE_BASE_URI)) plus
# steps/$(STEP_PATH)/step.yaml and the bundled src/. Overridable on the command
# line or in the including Makefile.
SPACE_DIR  ?= space
# `name:` written into the generated space.yaml. Defaults to `public`, the name of
# the shared configurations/spaces/local that Mode-2 tests resolve through, because
# an hf:// push derives its HF Enterprise resource group from the space name
# (gbspace-<space>[-<env>]): a space named after the step would look for a
# gbspace-<step> group that does not exist. Override it to push to another group.
SPACE_NAME ?= public
# When non-empty, a variables.DEFAULT_ENVIRONMENT entry is written into the
# generated space.yaml (e.g. DEFAULT_ENVIRONMENT=skypilot/slurm/local). Empty by
# default — builds that set environment_uri explicitly do not need it.
DEFAULT_ENVIRONMENT ?=
SRC_DIR  = src
TEMPLATE = step-template.yaml

# Test directory (adjacent to src/, NOT bundled into the deployable step) and the
# interpreter used to run its Python tests via `make test`. Overridable.
TEST_DIR ?= test
PYTHON   ?= python3

# Output capture flag for `make test`, matching the repo-root Makefile's
# PYTEST_CAPTURE default. `-s` (no capture) is REQUIRED for the SkyPilot build
# tests, not merely convenient for reading logs: under pytest's capture, the
# SkyPilot SDK's `click.secho(cluster_name)` flushes a stdout fd that has been
# replaced, and a SECOND `sky launch` in the same pytest process then dies with
# `OSError: [Errno 9] Bad file descriptor` during provisioning. A single-launch
# test happens to survive, so the failure only shows up in multi-target fixtures
# (e.g. dpk's tokenize -> validate handoff), which made it look intermittent.
# Override empty (`make test PYTEST_CAPTURE=`) to let pytest capture output when
# debugging a test that does not launch SkyPilot.
PYTEST_CAPTURE ?= -s

# Which tests `make test` runs. TESTS is a space-separated list of pytest paths or
# node ids, relative to the step env dir (default: all of $(TEST_DIR)); PYTEST_ARGS
# is passed to pytest as is (e.g. -k, -m, -x). For example:
#   make test TESTS=test/slurm                          # one cluster's build tests
#   make test TESTS=test/slurm/test_skypilot_byoc.py    # one file
#   make test PYTEST_ARGS='-k "not cancellation"'
TESTS       ?= $(TEST_DIR)
PYTEST_ARGS ?=
# Bare pytest marker expression (no `-m`), e.g. STEP_PYTEST_MARK_EXPR ?= not templated_cluster
# to keep `make test` offline even when PYTEST_ARGS is overridden. The test
# target below passes it as `-m "$(STEP_PYTEST_MARK_EXPR)"` ahead of PYTEST_ARGS
# only when non-empty, so steps that do not set it are unaffected. Named
# STEP_PYTEST_MARK_EXPR rather than PYTEST_MARKERS because the root Makefile
# already gives PYTEST_MARKERS a different meaning (a bare expression for the
# repo-root suites, often exported); `?=` here would inherit such a value and
# pytest would treat its bare words as test paths.
# An explicit -m in PYTEST_ARGS replaces STEP_PYTEST_MARK_EXPR (pytest keeps the last -m); combine filters in STEP_PYTEST_MARK_EXPR instead.
STEP_PYTEST_MARK_EXPR ?=

# Repo-root virtualenv that `make test` activates before running pytest. The step
# tests import gbserver/libgbtest (and their deps), which live in the repo's
# shared .venv created by `make venv` at the repo root — not in a per-step env.
# REPO_ROOT is defined below; VENV_DIR is deferred (`?=`) so it expands at use.
# Override VENV_DIR if your virtualenv lives elsewhere.
VENV_DIR ?= $(REPO_ROOT)/.venv

# Location of this common.mk (and the shared README beside it), resolved from
# MAKEFILE_LIST at parse time. common.mk is the last-included file when a step
# Makefile pulls it in, so `lastword` names it regardless of the caller's cwd.
COMMON_MK_DIR := $(dir $(lastword $(MAKEFILE_LIST)))
README        := $(COMMON_MK_DIR)README.md
# Prints present / absent / unknown for an image ref (exit 0 / 1 / 2); used by
# publish-image's overwrite guard and publish-step's image check.
TAG_STATUS    := sh $(COMMON_MK_DIR)scripts/registry-tag-status.sh
# Generates and attaches the SBOM of a pushed image ref; used by publish-image and sbom.
PUBLISH_SBOM   = DOCKER='$(DOCKER)' PLATFORM='$(PLATFORM)' SYFT_IMAGE='$(SYFT_IMAGE)' ORAS_IMAGE='$(ORAS_IMAGE)' SBOM_DIR='$(SBOM_DIR)' \
	sh $(COMMON_MK_DIR)scripts/publish-sbom.sh

# Relative file:// base_uri written into the generated space.yaml so space://
# URIs (environments, monitors, other steps) resolve into the shared assets
# directory. A relative base_uri resolves against the space.yaml's OWN directory
# (see build/space.py), which keeps the generated Space portable — it does not
# bake in an absolute checkout path.
#
# The space.yaml sits at $(SPACE_DIR)/space.yaml under the step env dir
# (steps/<step>/<env>), and configurations/assets is at the repo root. So the
# path back is: one `..` for $(SPACE_DIR) (a single-level dir by default), then
# STEP_TO_ROOT to climb from the step env dir to the repo root. common.mk is
# included as ../../common.mk, so $(COMMON_MK_DIR) is that ../../ and
# $(COMMON_MK_DIR).. is the repo root relative to the step env dir.
# For the default layout this yields file://../../../../configurations/assets.
# Override SPACE_BASE_URI if you nest SPACE_DIR or move the assets tree.
STEP_TO_ROOT := $(COMMON_MK_DIR)..
SPACE_BASE_URI ?= file://../$(STEP_TO_ROOT)/configurations/assets
# Second base_uri, after SPACE_BASE_URI: the developer's templated environments
# (make templated-envs), as in configurations/spaces/local. gbserver expands the
# $GB_HOME token; a missing directory is skipped. Set it empty to leave it out.
SPACE_HOME_URI ?= file://$$GB_HOME/configurations/assets

# ---- Publish (render into the committed assets tree + copy build tests) ------
# `make publish-step` promotes a step from this authoring dir into the repo's shared,
# committed assets so builds can reference it by space://steps/$(STEP_PATH), and
# copies the step's per-cluster build tests into the top-level test/steps/ tree so
# they are discoverable/runnable from VSCode (Mode 2 — against the published step).
#
# STEP_ENV is the step's environment segment, taken from the Makefile's own dir
# name (steps/<step>/<env> -> <env>, e.g. skypilot). The step is published
# env-nested (the dominant assets convention) so its space://steps/<name> URI
# resolves for that environment family; ASSETS_DIR/PUBLISH_TEST_DIR are absolute
# repo paths derived from COMMON_MK_DIR (= steps/), so `..` is the repo root.
STEP_ENV         ?= $(notdir $(CURDIR))
# Repo root as an absolute path (COMMON_MK_DIR = steps/, so `..` is the root),
# reused below and by the publish guard that refuses to rm -rf broad paths.
REPO_ROOT        := $(abspath $(COMMON_MK_DIR)..)

# STEP_PATH is the step's identity path RELATIVE to the enclosing steps/ dir,
# with the trailing environment segment dropped: it preserves any authoring
# nesting so a step at steps/<a>/<b>/<env> publishes to .../steps/<a>/<b> and is
# referenced by space://steps/<a>/<b>. For the common flat layout
# (steps/<name>/<env>) STEP_PATH == STEP_NAME, so output is byte-identical.
#   STEP_ROOT = the enclosing steps/ dir (COMMON_MK_DIR points at it: it is the
#               `../..`-style include path, one `..` per authoring level, so
#               $(abspath) lands on steps/ regardless of nesting depth).
#   STEP_REL  = CURDIR relative to steps/  (e.g. foo/skypilot | aux/byoc/skypilot).
#   STEP_PATH = STEP_REL with the final <env> segment removed (foo | aux/byoc).
# STEP_PATH is structural — derived from CURDIR, independent of any STEP_ENV
# override — so it stays correct when check-published re-invokes publish-step.
STEP_ROOT        := $(abspath $(COMMON_MK_DIR))
STEP_REL         := $(patsubst $(STEP_ROOT)/%,%,$(CURDIR))
STEP_PATH        := $(patsubst %/,%,$(dir $(STEP_REL)))

ASSETS_DIR       ?= $(REPO_ROOT)/configurations/assets
PUBLISH_STEP_DIR ?= $(ASSETS_DIR)/environments/$(STEP_ENV)/steps/$(STEP_PATH)
# The copied build tests and their fixtures follow the repo's parallel
# test/ <-> test-data/ convention (resolved by libgbtest.get_test_data_dir_for):
# the per-cluster test dir lands under test/steps/<path>/<env>/<cluster>/ and its
# fixtures under the mirrored test-data/steps/<path>/<env>/<cluster>/. The step's
# own `test/<cluster>/` nesting is flattened away on copy so the published layout
# matches the top-level convention (test/<path> mirrors test-data/<path>).
PUBLISH_TEST_DIR     ?= $(REPO_ROOT)/test/steps/$(STEP_PATH)/$(STEP_ENV)
PUBLISH_TESTDATA_DIR ?= $(REPO_ROOT)/test-data/steps/$(STEP_PATH)/$(STEP_ENV)
# The three trees publish-step writes, as one list for the guards and checks that
# walk them. Recursive (=) so a command-line override of any of the three (as the
# check-published re-render passes) is honored. An empty member drops out of the
# list, which guard-publish-paths detects by counting.
PUBLISH_DIRS = $(PUBLISH_STEP_DIR) $(PUBLISH_TEST_DIR) $(PUBLISH_TESTDATA_DIR)
# space_uri written into each copied buildtest.yaml so the Mode-2 (published) test
# resolves the step through the shared space configurations/spaces/local (which
# chains to configurations/assets). It is RELATIVE to the copied file's own dir,
# test-data/steps/<path>/<env>/<cluster>/, and must climb back to the repo root
# before descending into configurations/. That depth tracks STEP_PATH's nesting:
# N segments in STEP_PATH -> N+4 dirs deep (test-data, steps, <path…>, <env>,
# <cluster>), so the `../` count is derived rather than hardcoded. A flat step
# (STEP_PATH == one segment) yields the historical 5×`../`; distill/foo yields 6.
# from_yaml resolves it against the yaml's directory (see build/space.py).
empty :=
space := $(empty) $(empty)
MODE2_PARENTS := test-data steps $(subst /, ,$(STEP_PATH)) $(STEP_ENV) cluster
MODE2_DOTDOT  := $(subst $(space),,$(foreach s,$(MODE2_PARENTS),../))
MODE2_SPACE_URI  ?= $(MODE2_DOTDOT)configurations/spaces/local
# Which buildtest.yaml space_uris publish-step rewrites. LOCAL means a bare path or
# a file:// URI, as libgbtest's _resolve_space_uri reads them; it is rewritten.
# REMOTE means any other <scheme>:// URI (git://, git+ssh://, https://, ...) or the
# scp-like user@host:path form; it is copied unchanged. An ERE can't say "any scheme
# except file", so file:// lines are rewritten first (FILE_...), then every line
# not matching REMOTE_... is. Both anchor the URI right after blanks and at most one
# opening quote, so a local path containing `@`, `:` or `://` (../../a@b:c/space)
# stays local. The RE is pasted into a single-quoted sed program, so the `'` in the
# quote class is written as the shell's '"'"'.
SPACE_URI_VALUE_RE  := ^space_uri:[[:space:]]*["'"'"']?
FILE_SPACE_URI_RE   := $(SPACE_URI_VALUE_RE)file://
REMOTE_SPACE_URI_RE := $(SPACE_URI_VALUE_RE)([a-zA-Z][a-zA-Z0-9+.-]*://|[a-zA-Z0-9_][a-zA-Z0-9._-]*@[a-zA-Z0-9.-]+:)

# publish-step refuses to publish a custom-image step until its IMAGE_REF exists on
# the registry — a step.yaml/build test referencing an unpublished image is broken
# (the Mode-2 skypilot test's remote node cannot pull it). Set PUBLISH_REQUIRE_IMAGE=false
# to bypass (offline publish, or the check-published re-render below). No effect on
# non-custom-image steps, whose IMAGE_REF is empty (see require-image-published).
PUBLISH_REQUIRE_IMAGE ?= true

# STEP_PUBLISHABLE gates `publish-step` (see the includer variables above).
STEP_PUBLISHABLE ?= true

.PHONY: all help image publish-image sbom space publish-step check-published test test-setup clean

# ---- Default goal ----------------------------------------------------------
# `space` deliberately does NOT depend on image/publish-image so it stays a cheap,
# offline render during iteration. `all` runs the full pipeline for image steps.
ifeq ($(STEP_USES_IMAGE),true)
all: image publish-image space
else
all: space
endif

# ---- Help ------------------------------------------------------------------
# List the available targets with a one-line description and point at the shared
# README for full documentation (rather than rendering it here).
help:
	@echo "Step '$(STEP_NAME)'"
	@echo
	@echo "Targets:"
	@echo "  space          render step.yaml + a space.yaml into the Space $(SPACE_DIR)/ (offline)"
	@echo "  publish-step   $(if $(filter-out true,$(STEP_PUBLISHABLE)),[DISABLED for this step: STEP_PUBLISHABLE=$(STEP_PUBLISHABLE)] ,)render the step into the assets tree (+ USAGE.md as README.md) + copy build tests into test/steps/ (not in all; image steps: image must be published first, override with PUBLISH_REQUIRE_IMAGE=false)"
	@echo "  check-published  re-render to a temp dir and diff against the committed artifacts; exit 1 on drift"
	@echo "  image          build the image from $(DOCKERFILE) for $(PLATFORM)  (no-op when no Dockerfile is present)"
	@echo "  publish-image  push the image to the registry, then attach its SPDX SBOM (no-op when no Dockerfile is present; SKIP_SBOM=true: no SBOM)"
	@echo "  sbom           generate the published image's SPDX SBOM and attach it to its digest (retries publish-image's last step)"
	@echo "  all            $(if $(filter true,$(STEP_USES_IMAGE)),image + publish-image + space,space (this step builds no image))"
	@echo "  test           render the Space + build the image locally, then run the step's tests in $(TEST_DIR)/ (no-op when absent)"
	@echo "                 narrow with TESTS=<paths|node ids> (e.g. TESTS=test/slurm) and/or PYTEST_ARGS='-k ...'"
	@echo "  test-setup     stand up infra the step's tests need (run once before 'make test'; no-op unless the step defines it)"
	@echo "  clean          remove the generated Space $(SPACE_DIR)/"
	@echo "  help           show this message"
	@echo
	@echo "Common overrides: make all REGISTRY=quay.io/myorg IMAGE_VERSION=0.1.0"
	@echo "Full documentation: $(README)"

# ---- Image build / publish (custom image steps only) ------------------------------

image:
ifeq ($(STEP_USES_IMAGE),true)
	$(call require-image-tag)
	$(DOCKER) build --platform $(PLATFORM) --label org.opencontainers.image.revision=$(IMAGE_REVISION) --build-context image-support=$(IMAGE_SUPPORT_DIR) -f $(DOCKERFILE) . -t $(IMAGE_REF)
else
	@echo "[$(STEP_NAME)] no $(DOCKERFILE) found; no custom image to build."
endif

# By default this assumes you have already logged in to the registry out of
# band (`podman login $(REGISTRY)` / `docker login`), so no credentials live in
# this Makefile. For non-interactive use (CI), export REGISTRY_USER and
# REGISTRY_PASSWORD (a robot-account token) in the ENVIRONMENT — not as make
# variables — and publish-image logs in to $(REGISTRY_LOGIN) first, piping the
# secret via --password-stdin so it never appears in `ps`, make's echo, or shell
# history.
#
# Then it refuses to overwrite a tag (see PUBLISH_OVERWRITE): it pushes only
# when the registry reports the tag absent. A tag it cannot check (network,
# auth, an unexpected answer) is refused too, so a broken check never turns
# into a silent overwrite.
#
# On quay.io it first makes sure the step's repository exists and is public
# (see QUAY_API_TOKEN above): a repository the registry reports absent is
# created public through quay's API when the token is set, and refused (before
# any push) otherwise. The token reaches curl as config on stdin, never on its argv.
publish-image:
ifeq ($(STEP_USES_IMAGE),true)
	$(call require-image-tag)
	@if [ -n "$${REGISTRY_USER:-}" ] && [ -n "$${REGISTRY_PASSWORD:-}" ]; then \
		echo "[$(STEP_NAME)] logging in to $(REGISTRY_LOGIN) as $$REGISTRY_USER"; \
		printf '%s' "$$REGISTRY_PASSWORD" | $(DOCKER) login "$(REGISTRY_LOGIN)" -u "$$REGISTRY_USER" --password-stdin; \
	fi
	@if [ "$(REGISTRY_HOST)" = "quay.io" ]; then \
		ns='$(word 2,$(subst /, ,$(REGISTRY)))'; \
		repo='$(patsubst $(REGISTRY_HOST)/%,%,$(REGISTRY))/$(IMAGE_NAME)'; repo="$${repo#*/}"; \
		rstatus=$$($(TAG_STATUS) --repository "$(IMAGE_REF)"); \
		case "$$rstatus" in \
			present) ;; \
			absent) \
				if [ -z "$${QUAY_API_TOKEN:-}" ]; then \
					echo "[$(STEP_NAME)] ERROR: quay.io repository $$ns/$$repo does not exist yet, and a push would create it PRIVATE (SkyPilot pulls anonymously). Set QUAY_API_TOKEN to have publish-image create it public, or create it as Public in the quay UI first." >&2; \
					exit 1; \
				else \
					body=$$(mktemp) || exit 1; \
					printf '{"namespace":"%s","repository":"%s","visibility":"public","description":"granite.build step image (%s)","repo_kind":"image"}' "$$ns" "$$repo" "$$repo" > "$$body"; \
					code=$$(printf 'header = "Authorization: Bearer %s"\n' "$$QUAY_API_TOKEN" | curl -s -g -o /dev/null -w '%{http_code}' --max-time 30 --config - \
						-X POST -H 'Content-Type: application/json' --data-binary "@$$body" --url "$(QUAY_API)/repository"); \
					rm -f "$$body"; \
					if [ "$$code" = "201" ]; then \
						echo "[$(STEP_NAME)] created public repository quay.io/$$ns/$$repo"; \
					else \
						echo "[$(STEP_NAME)] ERROR: could not create public repository quay.io/$$ns/$$repo (HTTP $$code). Check QUAY_API_TOKEN's scopes (Create Repositories), or create it in the quay UI." >&2; \
						exit 1; \
					fi; \
				fi ;; \
			*) echo "[$(STEP_NAME)] ERROR: could not determine whether repository quay.io/$$ns/$$repo exists. quay.io answers an anonymous check of a repository that does not exist yet with 401, so this needs credentials: run 'podman login $(REGISTRY)' (a login kept in a credential helper is not read), or export REGISTRY_USER and REGISTRY_PASSWORD." >&2; exit 1 ;; \
		esac; \
	fi
	@if [ "$(PUBLISH_OVERWRITE)" = "true" ]; then \
		echo "[$(STEP_NAME)] PUBLISH_OVERWRITE=true: pushing $(IMAGE_REF) without checking for an existing tag."; \
	else \
		status=$$($(TAG_STATUS) "$(IMAGE_REF)"); \
		case "$$status" in \
			absent) echo "[$(STEP_NAME)] $(IMAGE_REF) is a new tag." ;; \
			present) echo "[$(STEP_NAME)] ERROR: $(IMAGE_REF) already exists on the registry; a tag must keep pointing at one image. Bump IMAGE_VERSION, or pass PUBLISH_OVERWRITE=true to replace it on purpose." >&2; exit 1 ;; \
			*) echo "[$(STEP_NAME)] ERROR: could not determine whether $(IMAGE_REF) already exists (registry unreachable, or it refused the check). Fix access and retry, or pass PUBLISH_OVERWRITE=true to push without the check." >&2; exit 1 ;; \
		esac; \
	fi
	$(DOCKER) push $(IMAGE_REF)
	@if [ "$(SKIP_SBOM)" = "true" ]; then \
		echo "[$(STEP_NAME)] SKIP_SBOM=true: $(IMAGE_REF) is published WITHOUT an SBOM; attach one later with 'make sbom'."; \
	else \
		$(PUBLISH_SBOM) '$(IMAGE_REF)' || { echo "[$(STEP_NAME)] ERROR: $(IMAGE_REF) is pushed, but its SBOM was not attached (see above); retry with 'make sbom' (with the same REGISTRY / IMAGE_VERSION / DOCKER)." >&2; exit 1; }; \
	fi
else
	@echo "[$(STEP_NAME)] no $(DOCKERFILE) found; nothing to publish."
endif

# sbom: generate the SBOM of the published IMAGE_REF and attach it to its digest,
# as publish-image does after its push; run it to retry that step alone.
sbom:
ifeq ($(STEP_USES_IMAGE),true)
	$(call require-image-tag)
	@$(PUBLISH_SBOM) '$(IMAGE_REF)'
else
	@echo "[$(STEP_NAME)] no $(DOCKERFILE) found; no custom image, so no SBOM."
endif

# ---- Rendering helper -------------------------------------------------------

# render-step-template — render step-template.yaml to the file named by $(1) with
# scripts/render_step_template.py: each `{#- gb-include <path> -#}` line is replaced
# by the file it names (see steps/README.md, "Sharing Jinja between templates"),
# then ONLY the literal ${IMAGE_REF} token is substituted (empty for
# non-custom-image steps). Everything else passes through verbatim: runtime Jinja
# ({{ ... }}) and shell expansions (${VAR}, $(cmd)) in run:/setup: blocks. The
# script is standard-library Python (no install), inserts the image ref as is (a
# value containing #, & or \ cannot corrupt the output), and writes $(1) only when
# the render succeeds.
RENDER_STEP_TEMPLATE = $(PYTHON) $(COMMON_MK_DIR)scripts/render_step_template.py
define render-step-template
	@$(RENDER_STEP_TEMPLATE) "$(TEMPLATE)" "$(1)" --image-ref='$(IMAGE_REF)'
endef

# copy-gbignore — copy the step's own .gbignore next to the rendered step.yaml, so
# the g.b build process ships the listed files verbatim instead of Jinja-rendering
# them. Every step carries one next to its Makefile (the create-framework-step
# skill writes it for new steps); common.mk generates nothing, so the file in the
# step source is exactly what is tested and published. Both `space` (so `make
# test`) and `publish-step` use this macro, so a step renders the same way when
# tested and when published. The usual list is `**/*.md` (docs may show {{ ... }}
# examples) and `src/**` (scripts ship as is). The .gbignore is an ADDITIVE glob
# list (no gitignore-style "!" negation; see
# utils/filesystem.py:_get_matching_ignored_files), so it names what to SKIP
# rather than "ignore all but step.yaml". It is a dotfile, so the renderer's glob
# never picks it up itself. $(1) is the target dir.
define copy-gbignore
	@cp .gbignore "$(1)/.gbignore"
	@echo "[$(STEP_NAME)] copied .gbignore to $(1)/"
endef

# require-gbignore — fail before anything is written when the step has no
# .gbignore. Shipping a step without one would Jinja-render its docs and scripts,
# which fails silently on a cluster rather than here.
define require-gbignore
	@test -f .gbignore || { \
		echo "[$(STEP_NAME)] ERROR: no .gbignore next to this Makefile." >&2; \
		echo "[$(STEP_NAME)] Add one listing the files to ship without Jinja rendering, usually:" >&2; \
		echo "[$(STEP_NAME)]   **/*.md" >&2; \
		echo "[$(STEP_NAME)]   src/**" >&2; \
		echo "[$(STEP_NAME)] (see steps/README.md, .gbignore)." >&2; \
		exit 1; }
endef

# require-image-tag — fail before building/pushing when the derived tag is not a
# valid OCI tag (at most 128 chars of [A-Za-z0-9_.-], not starting with . or -).
define require-image-tag
	@tag='$(IMAGE_TAG)'; \
	if [ "$${#tag}" -gt 128 ] || ! printf '%s' "$$tag" | grep -Eq '^[A-Za-z0-9_][A-Za-z0-9_.-]*$$'; then \
		echo "[$(STEP_NAME)] ERROR: image tag '$$tag' is not a valid OCI tag (max 128 chars of [A-Za-z0-9_.-])." >&2; \
		echo "[$(STEP_NAME)] Shorten IMAGE_VERSION, or set IMAGE_TAG in this step's Makefile." >&2; \
		exit 1; \
	fi; \
	name='$(IMAGE_NAME)'; \
	if ! printf '%s' "$$name" | grep -Eq '^[a-z0-9]+([._-][a-z0-9]+)*(/[a-z0-9]+([._-][a-z0-9]+)*)*$$'; then \
		echo "[$(STEP_NAME)] ERROR: image repository '$$name' is not a valid repository name (lowercase [a-z0-9], components separated by '/', '.', '_' or '-' only between characters)." >&2; \
		echo "[$(STEP_NAME)] Rename the step directory, or set IMAGE_NAME in this step's Makefile." >&2; \
		exit 1; \
	fi
endef

# guard-publish-paths — fail fast before `publish-step` runs any rm -rf. The publish
# destinations are absolute paths built from STEP_PATH/STEP_ENV; a stray empty
# override (e.g. `make publish-step STEP_ENV=`) or a mis-derived STEP_PATH would
# collapse one to a broad path like the repo root. Refuse unless STEP_NAME,
# STEP_PATH and STEP_ENV are set and each of the three publish dirs is non-empty
# and neither `/` nor the repo root itself.
define guard-publish-paths
	@test -n "$(strip $(STEP_NAME))" || { echo "[publish-step] refusing: STEP_NAME is empty"; exit 1; }
	@test -n "$(strip $(STEP_PATH))" || { echo "[publish-step] refusing: STEP_PATH is empty"; exit 1; }
	@test -n "$(strip $(STEP_ENV))"  || { echo "[publish-step] refusing: STEP_ENV is empty"; exit 1; }
	@test $(words $(PUBLISH_DIRS)) -eq 3 || { echo "[publish-step] refusing: a publish path is empty ($(PUBLISH_DIRS))"; exit 1; }
	@for d in $(PUBLISH_DIRS); do \
		case "$$d" in \
			"/" | "$(REPO_ROOT)" | "$(REPO_ROOT)/") \
				echo "[publish-step] refusing: publish path resolves to '$$d' (too broad to rm -rf)"; exit 1;; \
		esac; \
	done
endef

# require-publishable — fail publish-step before it writes anything when the step has
# opted out of publishing, so an exemplar/template step can never land in the committed
# assets tree. It fails closed: only the exact value `true` publishes, so a typo or a
# variant spelling (`False`, `no`, `0`) blocks rather than slipping through.
define require-publishable
	@if [ "$(STEP_PUBLISHABLE)" != "true" ]; then \
		echo "[publish-step] refusing: step '$(STEP_NAME)' is not publishable (STEP_PUBLISHABLE='$(STEP_PUBLISHABLE)'; only 'true' publishes)."; \
		exit 1; \
	fi
endef

# require-image-published — for custom-image steps, fail publish-step unless the step's
# IMAGE_REF is present on its registry, so a step's step.yaml + build tests are only
# published once the image they reference is pullable. No-op for non-custom-image steps (empty
# IMAGE_REF) and when PUBLISH_REQUIRE_IMAGE is not "true". Asks the registry for the
# manifest only, no layer pull (scripts/registry-tag-status.sh: skopeo when installed, else
# the registry's v2 API). Not `$(DOCKER) manifest inspect`, which fails on a
# single-platform image under podman (#568). A public image needs no credentials.
define require-image-published
	@if [ -n "$(IMAGE_REF)" ] && [ "$(PUBLISH_REQUIRE_IMAGE)" = "true" ]; then \
		echo "[$(STEP_NAME)] verifying image is published: $(IMAGE_REF)"; \
		status=$$($(TAG_STATUS) "$(IMAGE_REF)"); \
		case "$$status" in \
			present) echo "[$(STEP_NAME)] image present on registry." ;; \
			absent) \
				echo "[publish-step] refusing: image '$(IMAGE_REF)' not found on its registry."; \
				echo "[publish-step] run 'make publish-image' (and ensure the repo is public) before 'make publish-step', or pass PUBLISH_REQUIRE_IMAGE=false to override."; \
				exit 1 ;; \
			*) \
				echo "[publish-step] refusing: could not check whether '$(IMAGE_REF)' is on its registry (unreachable, or a private repo)."; \
				echo "[publish-step] retry, or pass PUBLISH_REQUIRE_IMAGE=false to override."; \
				exit 1 ;; \
		esac; \
	fi
endef

# ---- Render Space ----------------------------------------------------------

# Render a self-contained Space into $(SPACE_DIR)/:
#   $(SPACE_DIR)/steps/$(STEP_PATH)/step.yaml   (+ bundled src/)
#   $(SPACE_DIR)/steps/$(STEP_PATH)/.gbignore   (the step's own, copied)
#   $(SPACE_DIR)/space.yaml                       (base_uris -> $(SPACE_BASE_URI),
#                                                  then $(SPACE_HOME_URI))
# step-template.yaml is rendered by render-step-template above (gb-include lines
# expanded, then ONLY ${IMAGE_REF} substituted), so runtime Jinja ({{ ... }}) and
# shell expansions (${VAR}, $(cmd)) in the run/setup blocks pass through
# untouched. The generated space.yaml's
# own directory is the first base_uri, so `space://steps/$(STEP_PATH)` resolves
# here and everything else falls through to $(SPACE_BASE_URI). STEP_PATH (not the
# slash-free STEP_NAME) is used for the steps/ tree so a nested step's identity is
# preserved locally exactly as it will be once published.
space:
	$(call require-gbignore)
	@mkdir -p $(SPACE_DIR)/steps/$(STEP_PATH)
	$(call render-step-template,$(SPACE_DIR)/steps/$(STEP_PATH)/step.yaml)
	@if [ -d "$(SRC_DIR)" ] && [ -n "$$(ls -A $(SRC_DIR) 2>/dev/null)" ]; then \
		rm -rf "$(SPACE_DIR)/steps/$(STEP_PATH)/$(SRC_DIR)"; \
		cp -R "$(SRC_DIR)" "$(SPACE_DIR)/steps/$(STEP_PATH)/$(SRC_DIR)"; \
		echo "[$(STEP_NAME)] bundled $(SRC_DIR)/ into $(SPACE_DIR)/steps/$(STEP_PATH)/"; \
	fi
	$(call copy-gbignore,$(SPACE_DIR)/steps/$(STEP_PATH))
	@printf 'name: %s\nsecret_manager:\n  type: local\n  config: {}\nbase_uris:\n  - %s\n' \
		"$(SPACE_NAME)" "$(SPACE_BASE_URI)" > $(SPACE_DIR)/space.yaml
	@if [ -n '$(SPACE_HOME_URI)' ]; then \
		printf '  - %s\n' '$(SPACE_HOME_URI)' >> $(SPACE_DIR)/space.yaml; \
	fi
	@if [ -n "$(DEFAULT_ENVIRONMENT)" ]; then \
		printf 'variables:\n  DEFAULT_ENVIRONMENT: %s\n' "$(DEFAULT_ENVIRONMENT)" >> $(SPACE_DIR)/space.yaml; \
	fi
	@echo "[$(STEP_NAME)] wrote Space $(SPACE_DIR)/ (step space://steps/$(STEP_PATH); base_uri $(SPACE_BASE_URI); image_ref='$(IMAGE_REF)')"

# ---- Publish ---------------------------------------------------------------

# Promote the step into the committed assets tree and copy its build tests into
# the repo's parallel top-level test/ <-> test-data/ trees:
#   $(PUBLISH_STEP_DIR)/step.yaml               (+ bundled src/)   — the published step
#   $(PUBLISH_STEP_DIR)/README.md               (from USAGE.md)    — user-facing usage doc
#   $(PUBLISH_STEP_DIR)/.gbignore                                  — the step's own, copied
#   $(PUBLISH_TEST_DIR)/<cluster>/              — per-cluster build tests (copied)
#   $(PUBLISH_TESTDATA_DIR)/<cluster>/          — their fixtures, with space_uri rewritten
#
# The step's own README.md (development-oriented) is NOT published; only USAGE.md is,
# renamed to README.md so a user browsing the released assets tree finds usage docs.
# The step's .gbignore is copied beside step.yaml so the g.b build process ships the
# files it lists (usually the docs and src/) verbatim instead of Jinja-rendering
# them (see copy-gbignore). A step without one is refused (require-gbignore).
#
# The step's own `test/<cluster>/` nesting is flattened on copy (the inner `test`
# segment is dropped) so the published test lands at test/steps/<path>/<env>/<cluster>/
# and its fixtures at the mirrored test-data/steps/<path>/<env>/<cluster>/ (<path> is
# STEP_PATH, preserving any authoring nesting — flat steps keep <path> == <name>). The test
# locates its fixtures with libgbtest.get_test_data_dir_for(__file__), which maps a
# `test/`-rooted path to the parallel `test-data/` one — so the SAME test file
# resolves in both homes (Mode 1 co-located beside the step, Mode 2 here).
#
# step.yaml is rendered exactly as `space` does (render-step-template expands
# gb-include lines and substitutes ONLY ${IMAGE_REF}, so runtime Jinja/${VAR} pass
# through). Only the per-cluster
# SUBDIRS of $(TEST_DIR) are copied — the step's build/integration tests — so
# loose payload/unit tests in $(TEST_DIR)/ (which import from src/) and src/
# itself are intentionally NOT copied; those stay Mode-1 only (run via `make
# test`). The copied buildtest.yaml files have their space_uri rewritten to
# $(MODE2_SPACE_URI) so the Mode-2 tests resolve the PUBLISHED step via
# configurations/spaces/local instead of the local space/. Only LOCAL space_uris
# are rewritten. A REMOTE one (see REMOTE_SPACE_URI_RE, e.g. a private
# git+ssh:// space used by tests marked `templated_cluster`) is copied unchanged:
# it already resolves the step from that remote space in both modes. Deliberately NOT part
# of `all`: publish-step writes the committed assets tree.
publish-step:
	$(call require-publishable)
	$(call require-gbignore)
	$(call require-image-published)
	$(call guard-publish-paths)
	@mkdir -p $(PUBLISH_STEP_DIR)
	$(call render-step-template,$(PUBLISH_STEP_DIR)/step.yaml)
	@if [ -d "$(SRC_DIR)" ] && [ -n "$$(ls -A $(SRC_DIR) 2>/dev/null)" ]; then \
		rm -rf "$(PUBLISH_STEP_DIR)/$(SRC_DIR)"; \
		cp -R "$(SRC_DIR)" "$(PUBLISH_STEP_DIR)/$(SRC_DIR)"; \
	fi
	@if [ -f USAGE.md ]; then \
		cp USAGE.md "$(PUBLISH_STEP_DIR)/README.md"; \
		echo "[$(STEP_NAME)] published USAGE.md -> $(PUBLISH_STEP_DIR)/README.md"; \
	else \
		echo "[$(STEP_NAME)] WARNING: no USAGE.md to publish as README.md"; \
	fi
	$(call copy-gbignore,$(PUBLISH_STEP_DIR))
	@rm -rf "$(PUBLISH_TEST_DIR)" "$(PUBLISH_TESTDATA_DIR)"
	@mkdir -p "$(PUBLISH_TEST_DIR)" "$(PUBLISH_TESTDATA_DIR)"
	@copied=0; for d in $(TEST_DIR)/*/; do \
		[ -d "$$d" ] || continue; \
		cp -R "$${d%/}" "$(PUBLISH_TEST_DIR)/"; copied=1; \
	done; \
	if [ "$$copied" = 0 ]; then \
		echo "[$(STEP_NAME)] WARNING: no per-cluster build-test subdirs in $(TEST_DIR)/ to publish"; \
	fi
	@if [ -d test-data ]; then \
		for d in test-data/*/; do \
			[ -d "$$d" ] || continue; \
			cp -R "$${d%/}" "$(PUBLISH_TESTDATA_DIR)/"; \
		done; \
	fi
	@find "$(PUBLISH_STEP_DIR)" "$(PUBLISH_TEST_DIR)" "$(PUBLISH_TESTDATA_DIR)" \
		-name __pycache__ -type d -prune -exec rm -rf {} +
	@find "$(PUBLISH_TESTDATA_DIR)" -name buildtest.yaml -exec \
		sed -E -i.bak \
			-e '\#$(FILE_SPACE_URI_RE)#s#^space_uri:.*#space_uri: $(MODE2_SPACE_URI)#' \
			-e '\#$(REMOTE_SPACE_URI_RE)#!s#^space_uri:.*#space_uri: $(MODE2_SPACE_URI)#' \
			{} \; -exec rm -f {}.bak \;
	@echo "[$(STEP_NAME)] published step -> $(PUBLISH_STEP_DIR)"
	@echo "[$(STEP_NAME)] copied build tests -> $(PUBLISH_TEST_DIR)"
	@echo "[$(STEP_NAME)] copied fixtures   -> $(PUBLISH_TESTDATA_DIR) (space_uri -> $(MODE2_SPACE_URI))"

# ---- Drift check -----------------------------------------------------------

# check-published — verify the committed generated artifacts still match a fresh
# render of the current source. `publish-step` writes three trees derived from
# steps/<step>/<env>/ (the assets step.yaml + src/, the test/steps/ copy, and the
# test-data/steps/ fixtures) and nothing else keeps them in sync, so this
# re-publishes into a temp dir and diffs it against the committed trees. It is
# immune to the image-tag SHA: for image steps it re-renders with the SAME image
# reference already committed (extracted from the published step.yaml via
# IMAGE_REF), so only genuine content drift — an edited template/src/test that
# was never re-published — is reported, not the per-commit IMAGE_VERSION churn (see
# the "keep the published image tag and your local build in sync" note under "Two
# test modes" in steps/README.md). It also passes PUBLISH_REQUIRE_IMAGE=false to
# the re-render so drift-checking stays offline (it never queries the registry — the
# image-existence guard applies only to a real `make publish-step`). It succeeds when the
# committed trees are in sync, or when none of the three published locations exists
# (nothing published yet). Otherwise it fails, and the first line says why: DRIFT
# (re-run `make publish-step` and commit it), STALE or ERROR (below). Go by that
# message, not the exit status: make exits 2 whenever a recipe fails, so a caller
# cannot tell the three cases apart by status.
#
# Two failures are reported as themselves rather than as drift. Both used to surface as
# "every file drifted, re-run publish-step": the re-render's output went to /dev/null,
# so a failed render left the temp trees empty and the diff blamed the committed files.
#   * STALE — the step is not publishable (STEP_PUBLISHABLE is not `true`) yet a
#     published copy is still committed in ANY of the three locations (a leftover
#     test/steps/ copy counts, even after the assets copy is deleted). Re-publishing
#     is impossible (publish-step refuses), so the fix is to remove the copies (or
#     make the step publishable again).
#   * ERROR — any other publish-step failure. Its captured output is printed and the
#     check stops instead of diffing against a half-written temp tree.
#
# A MISSING side is compared against an empty directory, not /dev/null. Git cannot hold an
# empty directory, so a step with no per-cluster build tests has no committed test/steps/
# or test-data/steps/ tree at all — while `publish-step` always mkdir -p's those two. The
# obvious `diff -r /dev/null <dir>` does not mean "compare against nothing": diff looks for
# a file named `null` INSIDE the directory, fails to find it, and exits 2. That read as
# DRIFT for every such step, telling the developer to re-publish artifacts that were already
# in sync and cannot be committed (measured on distill-logit-precompute, whose test/ has no
# per-cluster subdir: `diff: .../test/null: No such file or directory` -> DRIFT). An empty
# scratch dir compares correctly in both directions: silent when both sides are empty, and a
# real added-files report when only one side has content.
check-published:
	@$(call exit-if-nothing-published); \
	$(call fail-if-stale); \
	$(call diff-published)

# The check-published stages below are SHELL FRAGMENTS: each continues the caller's
# single command (no leading @, `\`-joined), so they share one shell — an `exit` in a
# stage ends the whole check, and diff-published's $$tmp is visible to
# rerender-published. The existence tests run in the shell at check time, not via a
# parse-time $(wildcard), so `make publish-step check-published` sees fresh state.

# exit-if-nothing-published — succeed early when none of the three published
# locations exists (nothing has been published, so there is nothing to compare).
define exit-if-nothing-published
	found=; for d in $(PUBLISH_DIRS); do [ -e "$$d" ] && found=1; done; \
	[ -n "$$found" ] || { \
		echo "[$(STEP_NAME)] nothing published at $(PUBLISH_STEP_DIR) (or its test/steps/, test-data/steps/ copies); nothing to check."; \
		exit 0; \
	}
endef

# fail-if-stale — a step that is not publishable must have no committed published
# copy in any location; list each one that exists and fail (STALE).
define fail-if-stale
	[ "$(STEP_PUBLISHABLE)" = "true" ] || { \
		echo "[$(STEP_NAME)] STALE: step is not publishable (STEP_PUBLISHABLE='$(STEP_PUBLISHABLE)'; only 'true' publishes) but a published copy is committed:"; \
		for d in $(PUBLISH_DIRS); do [ -e "$$d" ] && echo "  $$d"; done; \
		echo "[$(STEP_NAME)] remove it with 'git rm -r' on the paths above, or make the step publishable again."; \
		exit 1; \
	}
endef

# rerender-published — re-run publish-step into $$tmp with the committed image ref $$ref,
# capturing its output; on failure print it as ERROR and exit, so nothing is diffed
# against a half-written temp tree.
define rerender-published
	$(MAKE) --no-print-directory publish-step \
		PUBLISH_STEP_DIR="$$tmp/step" PUBLISH_TEST_DIR="$$tmp/test" \
		PUBLISH_TESTDATA_DIR="$$tmp/testdata" PUBLISH_REQUIRE_IMAGE=false \
		$${ref:+IMAGE_REF="$$ref"} >"$$tmp/render.log" 2>&1 || { \
		echo "[$(STEP_NAME)] ERROR: re-rendering the step failed, so nothing was compared:"; \
		sed 's/^/  /' "$$tmp/render.log"; \
		exit 1; \
	}
endef

# diff-published — re-render into a temp dir and diff each committed tree against its
# fresh counterpart (a missing side compares as an empty dir; see the check-published
# comment above); report OK or DRIFT.
define diff-published
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	empty="$$tmp/.empty"; mkdir -p "$$empty"; \
	ref=$$(sed -n 's#.*image_id: *"docker:\(.*\)".*#\1#p' "$(PUBLISH_STEP_DIR)/step.yaml" 2>/dev/null | head -1); \
	$(call rerender-published); \
	rc=0; \
	for pair in "$(PUBLISH_STEP_DIR):$$tmp/step" "$(PUBLISH_TEST_DIR):$$tmp/test" "$(PUBLISH_TESTDATA_DIR):$$tmp/testdata"; do \
		committed=$${pair%:*}; fresh=$${pair##*:}; \
		[ -e "$$committed" ] || committed="$$empty"; \
		[ -e "$$fresh" ] || fresh="$$empty"; \
		diff -r -x '__pycache__' -x '*.pyc' "$$committed" "$$fresh" || rc=1; \
	done; \
	if [ $$rc = 0 ]; then echo "[$(STEP_NAME)] OK: committed artifacts match current source."; \
	else echo "[$(STEP_NAME)] DRIFT: re-run 'make publish-step' and commit the regenerated files."; fi; \
	exit $$rc
endef

# ---- Tests -----------------------------------------------------------------

# Run the step's Python tests with pytest. Tests live in $(TEST_DIR)/ next to
# src/ and are NOT bundled into the deployable step. Organise them in per-cluster
# subdirs (e.g. $(TEST_DIR)/slurm, $(TEST_DIR)/docker) — pytest recurses, so the
# whole tree runs. $(SRC_DIR) is placed on PYTHONPATH so tests can import the
# step's modules directly. No-op (with a note) when $(TEST_DIR) is absent/empty.
#
# Prerequisites make `make test` the single entry point that guarantees a
# ready-to-run step:
#   * `space` renders the Space ($(SPACE_DIR)/) so a build test can reference it
#     (space_uri) instead of rendering it itself.
#   * `image` builds the custom image LOCALLY for image steps (no-op otherwise,
#     no publish) so a local-Docker build test finds it in the local image store
#     (the docker environment's pull_policy is if-not-present). Cross-builds for
#     $(PLATFORM); layer-cached, so repeat runs are cheap.
# Both are cheap/offline and harmless for steps whose tests don't touch them.
#
# The tests import gbserver/libgbtest, so they must run under the repo-root
# virtualenv ($(VENV_DIR)). This recipe fails fast with a pointer to `make venv`
# if that venv is absent, then activates it (sourced in the same shell as pytest,
# since each recipe line is its own shell) before running the tests.
#
# The step tests get the repo's test/conftest.py (secrets from the environment,
# .env.test or a pytest_gbtest_load_test_env plugin; env restore, mock fixtures) via
# steps/conftest.py.
# GBTEST_STANDALONE_ENVIRONMENT=STAGING is defaulted here (only when the caller
# hasn't set it): it sends a standalone hf:// push to the staging resource group,
# not the production one (test/conftest.py also defaults it).
# GBTEST_MODE is left alone: libgbtest already defaults it to live.
test: space image
	@if [ ! -d "$(TEST_DIR)" ] || [ -z "$$(ls -A $(TEST_DIR) 2>/dev/null)" ]; then \
		echo "[$(STEP_NAME)] no tests in $(TEST_DIR)/; nothing to run."; \
		exit 0; \
	fi; \
	if [ "$(STEP_USES_IMAGE)" = "true" ] && [ "$(TEST_PUBLISHED)" != "true" ]; then \
		if [ "$(notdir $(firstword $(DOCKER)))" != "podman" ]; then \
			echo "[$(STEP_NAME)] note: not comparing the local build with the published $(IMAGE_REF) (the check relies on podman image IDs; DOCKER=$(DOCKER))."; \
		else \
			published=$$($(TAG_STATUS) --config-digest "$(IMAGE_REF)"); \
			case "$$published" in \
				absent) ;; \
				sha256:*) \
					local_id=$$($(DOCKER) image inspect --format '{{.Id}}' "$(IMAGE_REF)" 2>/dev/null); \
					if [ "sha256:$${local_id#sha256:}" != "$$published" ]; then \
						echo "[$(STEP_NAME)] WARNING: $(IMAGE_REF) is already published as a different image than the one just built." >&2; \
						echo "[$(STEP_NAME)] WARNING: SkyPilot build tests pull the PUBLISHED image, so they will not test your local changes." >&2; \
						echo "[$(STEP_NAME)] WARNING: to test a change on a cluster, bump IMAGE_VERSION (or use a scratch one, e.g. IMAGE_VERSION=dev-<name>) and 'make image publish-image' first. Pass TEST_PUBLISHED=true to silence this when testing the published image on purpose." >&2; \
					fi ;; \
				*) \
					echo "[$(STEP_NAME)] WARNING: could not compare the local build with the published $(IMAGE_REF) (not published yet, offline, or a private repository). SkyPilot build tests will use whatever the registry serves under that tag." >&2 ;; \
			esac; \
		fi; \
	fi; \
	if [ ! -f "$(VENV_DIR)/bin/activate" ]; then \
		echo "[$(STEP_NAME)] ERROR: no virtualenv at $(VENV_DIR)."; \
		echo "[$(STEP_NAME)] The step tests need the repo-root .venv — create it with 'make -C $(REPO_ROOT) venv' (or set VENV_DIR)."; \
		exit 1; \
	fi; \
	echo "[$(STEP_NAME)] activating venv $(VENV_DIR)"; \
	. "$(VENV_DIR)/bin/activate"; \
	export GBTEST_STANDALONE_ENVIRONMENT="$${GBTEST_STANDALONE_ENVIRONMENT:-STAGING}"; \
	echo "[$(STEP_NAME)] GBTEST_STANDALONE_ENVIRONMENT=$$GBTEST_STANDALONE_ENVIRONMENT"; \
	PYTHONPATH="$(SRC_DIR)$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m pytest $(PYTEST_CAPTURE) $(if $(STEP_PYTEST_MARK_EXPR),-m "$(STEP_PYTEST_MARK_EXPR)") $(PYTEST_ARGS) $(TESTS)

# ---- Optional pre-test setup hook ------------------------------------------
# `test-setup` is where a step brings up the infrastructure its tests need (a
# local Docker SLURM cluster, a mock service, seed data, ...). It is a SEPARATE
# target — deliberately NOT a prerequisite of `test` — so the (often slow) infra
# bring-up runs only when you ask for it: run `make test-setup` once, then iterate
# with `make test`.
#
# A step opts in by setting `HAS_TEST_SETUP := true` BEFORE the include and
# defining its own `test-setup` target after it (typically delegating to the
# repo-root Makefile, e.g. `$(MAKE) -C $(REPO_ROOT) slurm-setup`).
# When HAS_TEST_SETUP is not `true`, common.mk supplies the no-op default below
# so `make test-setup` is always a valid, harmless target; the guard also avoids
# a "overriding recipe for target 'test-setup'" warning when a step defines one.
ifneq ($(strip $(HAS_TEST_SETUP)),true)
test-setup:
	@echo "[$(STEP_NAME)] no test-setup defined for this step; nothing to do."
endif

clean:
	rm -rf $(SPACE_DIR)

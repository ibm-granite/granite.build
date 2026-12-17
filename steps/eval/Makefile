# Copyright 2026 Granite.Build Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Build the granite-evals images shared by the benchmark steps in steps/eval/<family>/.
# One image per benchmark family (the harnesses' dependencies conflict, so they
# cannot share an environment). The build context is this directory; each
# family's recipe is <family>/Dockerfile.gpu and, for the CPU_FAMILIES,
# <family>/Dockerfile.cpu, with any extra system setup in <family>/extras.sh
# and the family's benchmark modules in <family>/src/ (which the Dockerfiles
# overlay onto the core's granite_evals/benchmarks/ package directory).
#
#   make images REGISTRY=quay.io/myorg            build every family's GPU and CPU images
#   make image-nemoskills REGISTRY=...            build one (image-cpu-<family>: its CPU image)
#   make scan-image-nemoskills REGISTRY=...       the image gate on a built image (scan-image-cpu-<family>)
#   make publish-image-nemoskills REGISTRY=...    scan, then push one, refusing an existing tag, then attach its SBOM
#   make sbom-image-nemoskills REGISTRY=...       attach the SBOM of a published image (retry; sbom-image-cpu-<family>)
#   make publish-images REGISTRY=...              scan every image, check every tag, then push them all (needs `podman login`)
#   make images-base REGISTRY=...                 build the shared base images (image-base-gpu/cpu; scan-image-base-*, publish-image-base-* (scan, push, attach SBOM), sbom-image-base-gpu|cpu, and publish-images-base gate and push them; not part of images)
#   make scan-images REGISTRY=...                 the image gate on every built image (scan-images-cpu: the CPU ones)
#   make test-src                                 run the vendored unit tests (no GPU, no network)
#   make prefetch HF_HOME=/path/to/hf-cache       download the pinned HF datasets into a cache
#   make check-pins                               verify the dataset pins against the source
#
# Every family image builds FROM the shared base images: EVAL_BASE_GPU /
# EVAL_BASE_CPU (images/base/digests.mk, by digest) name them, must be set, and
# are checked against this tree's lock hash. Override one on the command line
# (make image-bird EVAL_BASE_GPU=<ref>) for a trial build against a local base.
#
# Image references are the ones the recipes pin (recipes/evals/<family>/...):
# ${REGISTRY}/steps/eval/<family>/images/gpu:${IMAGE_VERSION} and .../images/cpu:...
# The shared base images live at ${REGISTRY}/steps/eval/images/base/{gpu,cpu}:${IMAGE_VERSION}.

FAMILIES := bfcl bird ifbench judged lmeval mcpmark nemoskills officeqa olmes swebench tau tbench
# Families whose benchmarks split into GPU generate + CPU score (--phase); lmeval and tbench score inside generation.
CPU_FAMILIES := bfcl bird ifbench judged nemoskills officeqa swebench tau

REGISTRY  ?=
PLATFORM  ?= linux/amd64
DOCKER    ?= podman
IMAGE_VERSION ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo latest)
HF_HOME   ?=
PYTHON    ?= python
# The `image-support` build context every image's last step mounts: the /licenses
# generator (see ../scripts/image-support/finalize-image.sh).
IMAGE_SUPPORT_DIR ?= $(abspath ../scripts/image-support)

gpu_ref = $(REGISTRY)/steps/eval/$(1)/images/gpu:$(IMAGE_VERSION)
cpu_ref = $(REGISTRY)/steps/eval/$(1)/images/cpu:$(IMAGE_VERSION)

# The shared base images (images/base/{gpu,cpu}; see the base targets below and
# images/base/README.md): the stack every family image installs anyway -- the core's
# dependencies, plus on GPU the torch stack and vLLM in a virtualenv of its
# own (images/base/vllm) -- resolved once from the same locks, so a family rebuild
# does not reinstall it. Built, gated and published on their own; deliberately not in
# FAMILIES / CPU_FAMILIES, so images / scan-images / publish-images leave them alone.
# Every family Dockerfile builds FROM them, through the ARG EVAL_BASE the image
# targets below pass: EVAL_BASE_GPU / EVAL_BASE_CPU (images/base/digests.mk, by
# digest, filled after the bases are published; overridable on the command line
# for a trial build against a local base).
base_gpu_ref = $(REGISTRY)/steps/eval/images/base/gpu:$(IMAGE_VERSION)
base_cpu_ref = $(REGISTRY)/steps/eval/images/base/cpu:$(IMAGE_VERSION)
BASE_REFS := $(base_gpu_ref) $(base_cpu_ref)
# -include: the file is filled in after the bases are published, so a tree
# without it must still parse (every make run reads this Makefile, `help`
# included). Safe: the image targets refuse an empty EVAL_BASE_GPU / _CPU
# (require-eval-base below), so nothing builds against an unset base.
-include images/base/digests.mk
# sha256 over the lock files each base resolves from, concatenated in order, passed
# to the Dockerfiles as a build arg and written into the image as LABEL
# org.granitebuild.eval-lock-sha256: a family build will refuse a base whose label
# differs from its own tree's files, so a base resolved from a different lock cannot
# be mistaken for this one's. The two labels cover different file sets (README.md,
# The lock-hash label): the CPU base resolves from the two src/core files, the GPU
# base from those two plus the vLLM env's pair (its harness venv and its vLLM venv
# come from different locks). GNU coreutils' sha256sum on the Linux build hosts;
# shasum where that is all there is (macOS).
EVAL_LOCK_FILES_CPU := src/core/pyproject.toml src/core/uv.lock
EVAL_LOCK_FILES_GPU := src/core/pyproject.toml src/core/uv.lock images/base/vllm/pyproject.toml images/base/vllm/uv.lock
EVAL_LOCK_SHA256_CPU := $(shell cat $(EVAL_LOCK_FILES_CPU) 2>/dev/null | if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1)
EVAL_LOCK_SHA256_GPU := $(shell cat $(EVAL_LOCK_FILES_GPU) 2>/dev/null | if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1)
# An empty or wrong lock hash must never reach a build. Empty: `cat` with no
# hashing tool on the host (no sha256sum, no shasum) or a variable overridden
# empty on the command line. Wrong: `cat` on a missing lock file fails without
# failing the make (the `cat:` errors are silenced above, so they do not print
# on every run), and the pipeline then hashes whatever it did read, so
# the files are checked for readability too. The Dockerfiles fail the build as
# well (RUN test -n "$EVAL_LOCK_SHA256"); this refuses earlier, at the make
# level. $(call require-lock-sha,<variable>,<value>,<the files it hashes>)
define require-lock-sha
	@test -n "$(2)" || { echo "make $@: $(1) is empty -- no sha256 tool on the host, or overridden empty?" >&2; exit 1; }; \
	for f in $(3); do test -r "$$f" || { echo "make $@: $$f, hashed into $(1), is missing or unreadable" >&2; exit 1; }; done
endef

# ---- The base a family image builds FROM ---------------------------------------
# A family Dockerfile's FROM is the ARG EVAL_BASE, and the build must refuse to
# run without one (docker's own error for an empty FROM is far less helpful)
# and against a base resolved from a different lock than this tree's. The
# references live in images/base/digests.mk, by digest, filled after a
# publish-images-base lands; a command-line override
# (`make image-bird EVAL_BASE_GPU=<ref>`) builds against a local or trial base.
#
# require-eval-base <value> <variable>: refuse an empty base reference.
define require-eval-base
	@test -n "$(1)" || { echo "make $@: $(2) is empty -- the family Dockerfiles build FROM it. Fill it in images/base/digests.mk (after make publish-images-base), or pass one on the command line: make $@ $(2)=<base-image-ref>" >&2; exit 1; }
endef

# check-eval-base <base ref> <base variable> <sha variable> <this tree's sha>: the
# base image must label itself with this tree's EVAL_LOCK_SHA256
# (org.granitebuild.eval-lock-sha256; the base targets compute it from the same
# files). A base whose label differs was resolved from a different lock, so a
# family image built on it would disagree with it on the shared set; a missing
# label is a mismatch. The image is pulled first when it is not in local storage
# (a digest reference has no tag to have built locally).
define check-eval-base
	@$(DOCKER) image inspect "$(1)" >/dev/null 2>&1 || $(DOCKER) pull --platform $(PLATFORM) "$(1)" \
		|| { echo "make $@: cannot find or pull the base image $(1)" >&2; exit 1; }; \
	label=$$($(DOCKER) image inspect --format '{{ index .Config.Labels "org.granitebuild.eval-lock-sha256" }}' "$(1)" 2>/dev/null); \
	if [ "$$label" != "$(4)" ]; then \
		echo "make $@: $(1) was built from a different lock: its org.granitebuild.eval-lock-sha256 label is '$$label', this tree's $(3) is '$(4)'. Rebuild and publish the bases from this tree (make images-base REGISTRY=... IMAGE_VERSION=...), update images/base/digests.mk, or point $(2) at the matching base." >&2; \
		exit 1; \
	fi
endef

# ---- Image gate ---------------------------------------------------------------
# scan-image-<family> / scan-image-cpu-<family>: scan-deps (below), then trivy on the
# built image (saved to a tar under SCAN_CACHE), the fleet's rule: no fixable
# SCAN_SEVERITY finding, with scan-ignore as the documented exception list. trivy's
# --severity is a set, not a floor (`--severity HIGH` drops CRITICAL), so the gate is
# given SCAN_SEVERITY AND ABOVE, plus UNKNOWN so an unscored advisory is not skipped; a
# report pass prints HIGH and above (fixed and unfixed) first. publish-image-* runs the
# gate first, so an unscanned tag is never pushed; SKIP_SCAN=true (exactly `true`)
# skips it.
# HIGH, not CRITICAL: a fixable HIGH ships only if it is recorded in scan-ignore;
# silence is not acceptance. Same rule as steps/train/distill.
# trivy runs as the container TRIVY_IMAGE, pinned by digest (the same pin as
# steps/train/distill and steps/aux/hf-export), so a gate's verdict does not depend on
# whichever trivy a host has installed; its database is cached under SCAN_CACHE.
# Then the CVSS half: some environments are resolved while the image builds, not from
# the lock (mcpmark's harness venv and its warmed postgres-mcp, nemoskills' SciCode
# sandbox and COMET env). Each records its set as granite-freeze.txt under /opt. The
# gate reads every such file out of the image and runs it through osv-scanner and
# osv-gate.py, as scan-deps does for the lock, with the same scan-ignore. trivy alone
# would rate those packages by GHSA only.
SCAN_SEVERITY ?= HIGH
SCAN_CACHE    ?= $(HOME)/.cache/gb-image-scan
SCAN_IGNORE   ?= scan-ignore
SKIP_SCAN     ?= false
TRIVY_IMAGE   ?= ghcr.io/aquasecurity/trivy:0.76.2@sha256:8f6bb947dbc528902e11f2f5be52f7b519f6a39d5d148f41166f2040499768fb
# Longer than distill's 30m: the eval GPU images are larger.
TRIVY_TIMEOUT ?= 60m
SEVERITY_UP_CRITICAL := CRITICAL
SEVERITY_UP_HIGH     := HIGH,CRITICAL
SEVERITY_UP_MEDIUM   := MEDIUM,HIGH,CRITICAL
SEVERITY_UP_LOW      := LOW,MEDIUM,HIGH,CRITICAL
TRIVY_GATE_SEVERITY   = UNKNOWN,$(SEVERITY_UP_$(SCAN_SEVERITY))
TRIVY_REPORT_SEVERITY = UNKNOWN,$(SEVERITY_UP_$(if $(filter CRITICAL,$(SCAN_SEVERITY)),HIGH,$(SCAN_SEVERITY)))
check-severity = $(if $(SEVERITY_UP_$(SCAN_SEVERITY)),,$(error SCAN_SEVERITY=$(SCAN_SEVERITY) is not one of CRITICAL HIGH MEDIUM LOW))
# Does a tag exist on its registry (present / absent / unknown)? Manifest only, no pull.
TAG_STATUS    := sh "$(CURDIR)/../scripts/registry-tag-status.sh"

# The overlay whiteout gate's script (see the scan-image macro): fails when any
# layer of the saved image carries a whiteout entry -- a path component starting
# `.wh.` -- which SLURM's unprivileged image import (Pyxis, unsquashfs) cannot
# apply, so the container would not start. A family layer may only ADD to its
# base (images/base/README.md, "What the families add").
WHITEOUT_CHECK := $(CURDIR)/scripts/image-whiteouts.sh

# scan-ignore scopes each accepted id to the packages (purls) it names, and trivy's
# plain-text ignore format cannot say that: it would accept the id in every package.
# So trivy gets the YAML ignore file scripts/trivy-ignore.py writes from scan-ignore at
# gate time (its `purls` field), and scan-ignore stays the one hand-kept list.
PYTHON3          ?= python3
TRIVY_IGNORE_GEN := $(CURDIR)/scripts/trivy-ignore.py

# Shell, $(call gen-ignore,<label>): set ignsrc to scan-ignore's absolute path and ign to
# the trivy YAML generated from it under SCAN_CACHE, or both to empty when there is no
# scan-ignore. The recipes pass both quoted, so a path may hold spaces.
gen-ignore = ignsrc=""; ign=""; case "$(SCAN_IGNORE)" in /*) ignsrc="$(SCAN_IGNORE)";; *) ignsrc="$(CURDIR)/$(SCAN_IGNORE)";; esac; \
	if [ -f "$$ignsrc" ]; then ign="$(SCAN_CACHE)/trivy-ignore-$(1).yaml"; \
	$(PYTHON3) "$(TRIVY_IGNORE_GEN)" "$$ignsrc" "$$ign" || exit 1; \
	echo "[scan] accepting the advisories listed in $$ignsrc, each only in the packages it names"; else ignsrc=""; fi

# scan-image <image-ref> <label>
define scan-image
	$(check-severity)
	@$(DOCKER) image exists $(1) 2>/dev/null || $(DOCKER) image inspect $(1) >/dev/null 2>&1 || { echo "[scan] $(1) is not in local storage: build it first" >&2; exit 1; }
	@mkdir -p "$(SCAN_CACHE)/trivy"
	@$(call gen-ignore,$(2)); \
	tar="$(SCAN_CACHE)/$(2)-$(IMAGE_VERSION).tar"; rm -f "$$tar"; \
	echo "[scan] saving $(1)"; \
	$(DOCKER) save -o "$$tar" $(1) || { rm -f "$$tar"; exit 1; }; \
	echo "[scan] overlay whiteout gate for $(1)"; \
	PYTHON3="$(PYTHON3)" sh "$(WHITEOUT_CHECK)" "$$tar"; wrc=$$?; \
	case $$wrc in \
		0) ;; \
		1) rm -f "$$tar"; echo "[scan] FAILED: $(1) has overlay whiteout entries (above); an unprivileged unsquashfs (Pyxis) cannot apply them, so the container would not start on SLURM. A family layer may only ADD to its base." >&2; exit 1 ;; \
		*) rm -f "$$tar"; echo "[scan] FAILED: the whiteout gate could not read $(1)'s layers (exit $$wrc, above)" >&2; exit 1 ;; \
	esac; \
	t() { $(DOCKER) run --rm -v "$$tar:/scan/image.tar:ro,Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" \
		$${ign:+-v "$$ign:/scan/ignore.yaml:ro,Z"} $(TRIVY_IMAGE) image --quiet --input /scan/image.tar --scanners vuln --timeout $(TRIVY_TIMEOUT) \
		$${ign:+--ignorefile /scan/ignore.yaml} "$$@"; }; \
	echo "[scan] trivy report ($(TRIVY_REPORT_SEVERITY), fixed and unfixed) for $(1)"; \
	t --severity $(TRIVY_REPORT_SEVERITY) --format table; rc=$$?; \
	if [ $$rc -ne 0 ]; then rm -f "$$tar"; echo "[scan] trivy did not run (exit $$rc)" >&2; exit $$rc; fi; \
	echo "[scan] trivy gate (fixable $(TRIVY_GATE_SEVERITY)) for $(1)"; \
	t --severity $(TRIVY_GATE_SEVERITY) --ignore-unfixed --exit-code 3 --format table --skip-db-update; rc=$$?; \
	rm -f "$$tar"; \
	case $$rc in \
		0) ;; \
		3) echo "[scan] FAILED: $(1) has fixable $(SCAN_SEVERITY) vulnerabilities" >&2; exit 1 ;; \
		*) echo "[scan] trivy did not run (exit $$rc)" >&2; exit $$rc ;; \
	esac; \
	echo "[scan] osv-scanner over the environments $(1) resolved at build time (granite-freeze.txt)"; \
	d=$$(mktemp -d "$(SCAN_CACHE)/envs.XXXXXX") || exit 1; \
	$(DOCKER) run --rm --network=none $(1) sh -c 'find /opt -maxdepth 4 -name granite-freeze.txt -type f' > "$$d/list" \
		|| { rm -rf "$$d"; echo "[scan] could not list the environments in $(1)" >&2; exit 1; }; \
	orc=0; n=0; \
	for f in $$(cat "$$d/list"); do \
		n=$$((n + 1)); mkdir -p "$$d/$$n"; \
		echo "== $$f"; \
		$(DOCKER) run --rm --network=none $(1) cat "$$f" > "$$d/$$n/requirements.txt" || { echo "[scan] could not read $$f" >&2; orc=1; continue; }; \
		$(DOCKER) run --rm -v "$$d/$$n:/scan/src:ro,Z" $(OSV_IMAGE) \
			scan source --no-resolve --lockfile requirements.txt:/scan/src/requirements.txt --format json > "$$d/$$n/osv.json"; r=$$?; \
		if [ $$r -ne 0 ] && [ $$r -ne 1 ]; then echo "[scan] osv-scanner did not run on $$f (exit $$r)" >&2; orc=1; \
		elif ! $(PYTHON3) "$(OSV_GATE)" $(SCAN_SEVERITY) --summarise-stale $${ignsrc:+--ignore "$$ignsrc"} < "$$d/$$n/osv.json"; then \
			echo "[scan] FAILED: $$f in $(1) has fixable $(SCAN_SEVERITY) vulnerabilities by CVSS (above)" >&2; orc=1; fi; \
	done; \
	rm -rf "$$d"; \
	[ $$n -eq 0 ] && echo "[scan] $(1) has no build-time environments besides the locked venv"; \
	[ $$orc -eq 0 ] || exit 1; \
	echo "[scan] $(1): no fixable $(SCAN_SEVERITY) vulnerabilities"
endef

# push-image <image-ref>: only a tag the registry reports absent; `unknown` is refused
# too, so a broken check never turns into an overwrite.
define push-image
	@$(if $(filter true,$(SKIP_SCAN)),echo "[publish] SKIP_SCAN=true: pushing $(1) without scanning it",true)
	@status=$$($(TAG_STATUS) "$(1)"); \
	case "$$status" in \
		absent) echo "[publish] $(1) is a new tag." ;; \
		present) echo "[publish] ERROR: $(1) already exists on the registry; a tag must keep pointing at one image. Commit, so IMAGE_VERSION moves on." >&2; exit 1 ;; \
		*) echo "[publish] ERROR: could not determine whether $(1) already exists (registry unreachable, or it refused the check)." >&2; exit 1 ;; \
	esac
	$(DOCKER) push $(1)
	@[ -z "$(SBOM_PUSHED)" ] || printf '%s\n' '$(1)' >> "$(SBOM_PUSHED)"
	$(call attach-sbom,$(1),$(2))
endef

# ---- SBOM ----------------------------------------------------------------------------
# After each push, the image's SPDX 2.3 SBOM is attached to its registry digest (#948):
# ../scripts/publish-sbom.sh scans the image with syft and attaches the result as an OCI
# referrer with oras, keeping a copy under SBOM_DIR. A failure fails the publish with the
# image already pushed; sbom-image-<family> / sbom-image-cpu-<family> / sbom-image-base-gpu / sbom-image-base-cpu retry just the SBOM.
# SKIP_SBOM=true (exactly `true`) pushes without one. SYFT_IMAGE, ORAS_IMAGE and SBOM_DIR
# are empty here so the script's own pins and default apply; set them to override.
# publish-images / publish-images-cpu / publish-images-base push every image first and attach the SBOMs after
# (DEFER_SBOM=1 and SBOM_PUSHED, internal), so one failed SBOM cannot leave the fleet
# half pushed: a rerun would refuse the tags already pushed. If a PUSH fails partway,
# the images pushed before it still get their SBOMs. Each failure is reported (a failed
# SBOM with its retry target), and the run fails.
SKIP_SBOM  ?= false
SYFT_IMAGE ?=
ORAS_IMAGE ?=
SBOM_DIR   ?=
PUBLISH_SBOM = DOCKER='$(DOCKER)' PLATFORM='$(PLATFORM)' SYFT_IMAGE='$(SYFT_IMAGE)' ORAS_IMAGE='$(ORAS_IMAGE)' SBOM_DIR='$(SBOM_DIR)' \
	SCAN_CACHE='$(SCAN_CACHE)' sh "$(CURDIR)/../scripts/publish-sbom.sh"

# attach-sbom <image-ref> <retry target>
define attach-sbom
	@if [ "$(DEFER_SBOM)" = 1 ]; then :; \
	elif [ "$(SKIP_SBOM)" = "true" ]; then \
		echo "[publish] SKIP_SBOM=true: $(1) is published WITHOUT an SBOM; attach one later with 'make $(2)'."; \
	else \
		$(PUBLISH_SBOM) '$(1)' || { echo "[publish] ERROR: $(1) is pushed, but its SBOM was not attached (see above); retry with 'make $(2) REGISTRY=$(REGISTRY) IMAGE_VERSION=$(IMAGE_VERSION)'." >&2; exit 1; }; \
	fi
endef

# fleet-push <push targets> <ref=retry-target ...>: push every image in a sub-make with
# the SBOMs deferred, recording each ref pushed, then attach the SBOM of every image that
# WAS pushed, also when a later push failed. Fails if a push or an SBOM did. Interrupted,
# it lists the images pushed whose SBOM is not attached yet.
define fleet-push
	@pushed=$$(mktemp) || exit 1; \
	trap 'rm -f "$$pushed" "$$attached"' EXIT; \
	attached=$$(mktemp) || exit 1; \
	trap 'echo "[publish] interrupted. These images are pushed WITHOUT SBOMs; attach them with make sbom-image-<family> / sbom-image-cpu-<family> / sbom-image-base-gpu / sbom-image-base-cpu:" >&2; grep -vxF -f "$$attached" "$$pushed" >&2; exit 130' INT TERM; \
	$(MAKE) --no-print-directory IMAGE_VERSION=$(IMAGE_VERSION) PUSH_AFTER_SCAN=1 DEFER_SBOM=1 SBOM_PUSHED="$$pushed" $(1); push_rc=$$?; \
	failed=""; \
	if [ "$(SKIP_SBOM)" = "true" ]; then \
		echo "[publish] SKIP_SBOM=true: the images are published WITHOUT SBOMs; attach them later with make sbom-image-<family> / sbom-image-cpu-<family> / sbom-image-base-gpu / sbom-image-base-cpu."; \
	else \
		for job in $(2); do \
			ref="$${job%=*}"; target="$${job##*=}"; \
			grep -qxF "$$ref" "$$pushed" || continue; \
			if $(PUBLISH_SBOM) "$$ref"; then printf '%s\n' "$$ref" >> "$$attached"; else failed="$$failed $$target"; fi; \
		done; \
	fi; \
	if [ -n "$$failed" ]; then \
		echo "[publish] ERROR: these images are pushed, but their SBOMs were not attached (see above). Retry each with make <target> REGISTRY=$(REGISTRY) IMAGE_VERSION=$(IMAGE_VERSION):$$failed" >&2; \
	fi; \
	if [ "$$push_rc" -ne 0 ]; then \
		sboms="$(if $(filter true,$(SKIP_SBOM)),, with their SBOMs)"; \
		[ -z "$$failed" ] || sboms=" (with their SBOMs, except the ones listed above)"; \
		echo "[publish] ERROR: a push failed (see above). The images pushed before it are published$$sboms; publish the rest one at a time (publish-image-<family>), since publish-images refuses tags already pushed." >&2; \
		exit "$$push_rc"; \
	fi; \
	[ -z "$$failed" ]
endef
SBOM_JOBS     := $(foreach f,$(FAMILIES),$(call gpu_ref,$(f))=sbom-image-$(f)) $(foreach f,$(CPU_FAMILIES),$(call cpu_ref,$(f))=sbom-image-cpu-$(f))
SBOM_JOBS_CPU := $(foreach f,$(CPU_FAMILIES),$(call cpu_ref,$(f))=sbom-image-cpu-$(f))
SBOM_JOBS_BASE := $(base_gpu_ref)=sbom-image-base-gpu $(base_cpu_ref)=sbom-image-base-cpu

.PHONY: help $(addprefix sbom-image-,$(FAMILIES)) $(addprefix sbom-image-cpu-,$(CPU_FAMILIES)) sbom-image-base-gpu sbom-image-base-cpu $(addprefix push-image-,$(FAMILIES)) $(addprefix push-image-cpu-,$(CPU_FAMILIES)) push-image-base-gpu push-image-base-cpu scan-deps scan-images scan-images-cpu images-cpu publish-images-cpu $(addprefix image-cpu-,$(CPU_FAMILIES)) $(addprefix publish-image-cpu-,$(CPU_FAMILIES)) images publish-images test-src prefetch check-pins $(addprefix image-,$(FAMILIES)) $(addprefix publish-image-,$(FAMILIES)) $(addprefix scan-image-,$(FAMILIES)) $(addprefix scan-image-cpu-,$(CPU_FAMILIES)) images-base publish-images-base image-base-gpu image-base-cpu scan-image-base-gpu scan-image-base-cpu publish-image-base-gpu publish-image-base-cpu

help:
	@echo "Targets: images, scan-images, publish-images (all scans, then all pushes), image-<family>, scan-image-<family>, publish-image-<family> (scan, push, attach the SBOM), sbom-image-<family> (retry the SBOM alone) (and the -cpu- forms; push-image-<family> is publish-images' push step and refuses on its own), images-base, image-base-gpu, image-base-cpu, scan-image-base-gpu, scan-image-base-cpu, publish-image-base-gpu, publish-image-base-cpu, publish-images-base (the shared base images, built on their own, not part of images), sbom-image-base-gpu, sbom-image-base-cpu, test-src, prefetch, check-pins, scan-deps"
	@echo "Families: $(FAMILIES)"
	@echo "Set REGISTRY (e.g. quay.io/myorg); IMAGE_VERSION defaults to the git short SHA ($(IMAGE_VERSION))."
	@echo "Family images build FROM the bases in images/base/digests.mk: EVAL_BASE_GPU / EVAL_BASE_CPU must be set (empty refuses); override one on the command line for a trial build against a local base."

define require_registry
	@test -n "$(REGISTRY)" || { echo "REGISTRY is not set: make $@ REGISTRY=quay.io/myorg" >&2; exit 1; }
endef

images: $(addprefix image-,$(FAMILIES)) $(addprefix image-cpu-,$(CPU_FAMILIES))
images-cpu: $(addprefix image-cpu-,$(CPU_FAMILIES))
scan-images: $(addprefix scan-image-,$(FAMILIES)) $(addprefix scan-image-cpu-,$(CPU_FAMILIES))
scan-images-cpu: $(addprefix scan-image-cpu-,$(CPU_FAMILIES))

# publish-images / publish-images-cpu are all or nothing: every image is scanned, and
# every tag checked absent on the registry, before the first push. One failing scan
# or one existing tag stops them with nothing pushed. (Each push still re-checks its
# own tag, so a tag published meanwhile is refused too.)
ALL_REFS := $(foreach f,$(FAMILIES),$(call gpu_ref,$(f))) $(foreach f,$(CPU_FAMILIES),$(call cpu_ref,$(f)))
CPU_REFS := $(foreach f,$(CPU_FAMILIES),$(call cpu_ref,$(f)))
define check-all-absent
	@for ref in $(1); do \
		status=$$($(TAG_STATUS) "$$ref"); \
		[ "$$status" = absent ] || { echo "[publish] refusing: $$ref is $$status on the registry; nothing was pushed" >&2; exit 1; }; \
	done; echo "[publish] every tag is absent on the registry"
endef
publish-images: $(if $(filter true,$(SKIP_SCAN)),,scan-images)
	$(require_registry)
	$(call check-all-absent,$(ALL_REFS))
	$(call fleet-push,$(addprefix push-image-,$(FAMILIES)) $(addprefix push-image-cpu-,$(CPU_FAMILIES)),$(SBOM_JOBS))
publish-images-cpu: $(if $(filter true,$(SKIP_SCAN)),,scan-images-cpu)
	$(require_registry)
	$(call check-all-absent,$(CPU_REFS))
	$(call fleet-push,$(addprefix push-image-cpu-,$(CPU_FAMILIES)),$(SBOM_JOBS_CPU))

# push-image-<family> / push-image-cpu-<family>: the push alone, tag guard included, for
# publish-images after its scans. Run directly, they would push an unscanned image, so
# they refuse unless publish-images calls them (PUSH_AFTER_SCAN=1, internal: do not
# pass it yourself) or SKIP_SCAN=true is given, in which case each push says it is
# unscanned. Use publish-image-<family> to scan and push one image.
define require-scanned-push
	@[ "$(PUSH_AFTER_SCAN)" = 1 ] || [ "$(SKIP_SCAN)" = true ] || { echo "[publish] refusing: $@ pushes without scanning. Run publish-image-$(patsubst push-image-%,%,$@) (scan, then push), publish-images, or pass SKIP_SCAN=true to push unscanned on purpose." >&2; exit 1; }
endef
$(addprefix push-image-,$(FAMILIES)): push-image-%:
	$(require_registry)
	$(require-scanned-push)
	$(call push-image,$(call gpu_ref,$*),sbom-image-$*)
$(addprefix push-image-cpu-,$(CPU_FAMILIES)): push-image-cpu-%:
	$(require_registry)
	$(require-scanned-push)
	$(call push-image,$(call cpu_ref,$*),sbom-image-cpu-$*)

$(addprefix image-cpu-,$(CPU_FAMILIES)): image-cpu-%:
	$(require_registry)
	$(call require-eval-base,$(EVAL_BASE_CPU),EVAL_BASE_CPU)
	$(call require-lock-sha,EVAL_LOCK_SHA256_CPU,$(EVAL_LOCK_SHA256_CPU),$(EVAL_LOCK_FILES_CPU))
	$(call check-eval-base,$(EVAL_BASE_CPU),EVAL_BASE_CPU,EVAL_LOCK_SHA256_CPU,$(EVAL_LOCK_SHA256_CPU))
	$(DOCKER) build --platform $(PLATFORM) --build-context image-support=$(IMAGE_SUPPORT_DIR) --build-arg EVAL_BASE=$(EVAL_BASE_CPU) -f $*/Dockerfile.cpu . -t $(call cpu_ref,$*)

$(addprefix scan-image-cpu-,$(CPU_FAMILIES)): scan-image-cpu-%: scan-deps
	$(require_registry)
	$(call scan-image,$(call cpu_ref,$*),$*-cpu)

$(addprefix publish-image-cpu-,$(CPU_FAMILIES)): publish-image-cpu-%: $(if $(filter true,$(SKIP_SCAN)),,scan-image-cpu-%)
	$(require_registry)
	$(call push-image,$(call cpu_ref,$*),sbom-image-cpu-$*)

# mcpmark flattens its own system layer on top of the base (its Dockerfile): the
# FROM scratch stage drops the base's LABELs, so it re-declares the lock-hash one
# from the EVAL_LOCK_SHA256 build arg, which no other family Dockerfile needs
# (they inherit the base's label with its layers). The target-specific variable
# adds that build arg to mcpmark's image builds alone.
image-mcpmark: FAMILY_BUILD_ARGS = --build-arg EVAL_LOCK_SHA256=$(EVAL_LOCK_SHA256_GPU)

$(addprefix image-,$(FAMILIES)): image-%:
	$(require_registry)
	$(call require-eval-base,$(EVAL_BASE_GPU),EVAL_BASE_GPU)
	$(call require-lock-sha,EVAL_LOCK_SHA256_GPU,$(EVAL_LOCK_SHA256_GPU),$(EVAL_LOCK_FILES_GPU))
	$(call check-eval-base,$(EVAL_BASE_GPU),EVAL_BASE_GPU,EVAL_LOCK_SHA256_GPU,$(EVAL_LOCK_SHA256_GPU))
	$(DOCKER) build --platform $(PLATFORM) --build-context image-support=$(IMAGE_SUPPORT_DIR) --build-arg EVAL_BASE=$(EVAL_BASE_GPU) $(FAMILY_BUILD_ARGS) -f $*/Dockerfile.gpu . -t $(call gpu_ref,$*)

$(addprefix scan-image-,$(FAMILIES)): scan-image-%: scan-deps
	$(require_registry)
	$(call scan-image,$(call gpu_ref,$*),$*-gpu)

$(addprefix publish-image-,$(FAMILIES)): publish-image-%: $(if $(filter true,$(SKIP_SCAN)),,scan-image-%)
	$(require_registry)
	$(call push-image,$(call gpu_ref,$*),sbom-image-$*)

# sbom-image-<family> / sbom-image-cpu-<family>: attach the SBOM of an already published
# image to its digest, as the publish targets do after their push (a retry of that step).
$(addprefix sbom-image-,$(FAMILIES)): sbom-image-%:
	$(require_registry)
	@$(PUBLISH_SBOM) '$(call gpu_ref,$*)'
$(addprefix sbom-image-cpu-,$(CPU_FAMILIES)): sbom-image-cpu-%:
	$(require_registry)
	@$(PUBLISH_SBOM) '$(call cpu_ref,$*)'

# ---- The shared base images ----------------------------------------------------
# images/base/{gpu,cpu} carry the stack every family image installs anyway, resolved
# once from the shared locks (images/base/README.md). The GPU base carries TWO
# venvs: the harness venv (/opt/granite-evals/.venv -- the core's dependencies) and
# vLLM's own (/opt/vllm/.venv, from images/base/vllm's lock), because vLLM >= 0.32 cannot share
# an environment with the harnesses (mcp, filelock). The CPU base carries the harness
# venv alone. They are built, gated and published on their own -- the same gate and
# the same push rules as a family image: scan-deps (both locks below), then trivy on
# the saved image (scan-ignore as the documented exception list, generated per image
# as for the families), and a push only of a tag the registry reports absent.
# publish-images-base is all or nothing, as publish-images: both images scanned and
# both tags checked absent before the first push (each push still re-checks its own
# tag, so a tag published meanwhile is refused too).
images-base: image-base-gpu image-base-cpu

image-base-gpu:
	$(require_registry)
	$(call require-lock-sha,EVAL_LOCK_SHA256_GPU,$(EVAL_LOCK_SHA256_GPU),$(EVAL_LOCK_FILES_GPU))
	$(DOCKER) build --platform $(PLATFORM) --build-context image-support=$(IMAGE_SUPPORT_DIR) --build-arg EVAL_LOCK_SHA256=$(EVAL_LOCK_SHA256_GPU) -f images/base/gpu/Dockerfile . -t $(base_gpu_ref)

image-base-cpu:
	$(require_registry)
	$(call require-lock-sha,EVAL_LOCK_SHA256_CPU,$(EVAL_LOCK_SHA256_CPU),$(EVAL_LOCK_FILES_CPU))
	$(DOCKER) build --platform $(PLATFORM) --build-context image-support=$(IMAGE_SUPPORT_DIR) --build-arg EVAL_LOCK_SHA256=$(EVAL_LOCK_SHA256_CPU) -f images/base/cpu/Dockerfile . -t $(base_cpu_ref)

scan-image-base-gpu: scan-deps
	$(require_registry)
	$(call scan-image,$(base_gpu_ref),base-gpu)

scan-image-base-cpu: scan-deps
	$(require_registry)
	$(call scan-image,$(base_cpu_ref),base-cpu)

publish-image-base-gpu: $(if $(filter true,$(SKIP_SCAN)),,scan-image-base-gpu)
	$(require_registry)
	$(call push-image,$(base_gpu_ref),sbom-image-base-gpu)

publish-image-base-cpu: $(if $(filter true,$(SKIP_SCAN)),,scan-image-base-cpu)
	$(require_registry)
	$(call push-image,$(base_cpu_ref),sbom-image-base-cpu)

# sbom-image-base-gpu / sbom-image-base-cpu: attach the SBOM of an already published
# base image to its digest, as the publish targets do after their push (a retry of that step).
sbom-image-base-gpu:
	$(require_registry)
	@$(PUBLISH_SBOM) '$(base_gpu_ref)'
sbom-image-base-cpu:
	$(require_registry)
	@$(PUBLISH_SBOM) '$(base_cpu_ref)'

# push-image-base-gpu / push-image-base-cpu: the push alone, tag guard included, for
# publish-images-base after its scans. Run directly, they would push an unscanned image, so
# they refuse unless publish-images-base calls them (PUSH_AFTER_SCAN=1) or SKIP_SCAN=true.
push-image-base-gpu:
	$(require_registry)
	$(require-scanned-push)
	$(call push-image,$(base_gpu_ref),sbom-image-base-gpu)
push-image-base-cpu:
	$(require_registry)
	$(require-scanned-push)
	$(call push-image,$(base_cpu_ref),sbom-image-base-cpu)

publish-images-base: $(if $(filter true,$(SKIP_SCAN)),,scan-image-base-gpu scan-image-base-cpu)
	$(require_registry)
	$(call check-all-absent,$(BASE_REFS))
	$(call fleet-push,push-image-base-gpu push-image-base-cpu,$(SBOM_JOBS_BASE))

# The vendored tests import granite_evals, which the images assemble from the shared
# core plus one family's modules. Do the same in a temp dir, one family at a time.
# The family's side-venv inputs (*.in, *-overrides.txt, *-requirements.txt) land in
# the temp root, one directory up from the tests as in the family's own directory,
# so the tests that check them against their compiled file run here too (the image
# does not carry them; those skip there).
test-src:
	@set -e; for f in $(FAMILIES); do \
	  echo "== $$f"; \
	  d=$$(mktemp -d); \
	  mkdir -p $$d/src $$d/tests; \
	  cp -R src/core/granite_evals $$d/src/; cp -R $$f/src/. $$d/src/granite_evals/benchmarks/; \
	  cp -R src/core/tests/. $$d/tests/; cp -R $$f/tests/. $$d/tests/ 2>/dev/null || true; \
	  cp $$f/*.in $$f/*-overrides.txt $$f/*-requirements.txt $$d/ 2>/dev/null || true; \
	  for x in harness patches; do [ ! -d $$f/$$x ] || cp -R $$f/$$x $$d/; done; \
	  (cd $$d && PYTHONPATH=$$d/src $(PYTHON) -m pytest -q -p no:cacheprovider tests); rc=$$?; \
	  rm -rf $$d; [ $$rc -eq 0 ] || exit $$rc; \
	done

prefetch:
	@test -n "$(HF_HOME)" || { echo "HF_HOME is not set: make prefetch HF_HOME=/path/to/hf-cache" >&2; exit 1; }
	$(PYTHON) scripts/prefetch_datasets.py --hf-home "$(HF_HOME)"

check-pins:
	$(PYTHON) scripts/prefetch_datasets.py --check

# Pre-build dependency gate: trivy and osv-scanner over the resolved dependency sets -- the
# shared uv.lock (every family's forks resolve in it), the vLLM env's lock (images/base/vllm,
# the GPU base image's second venv) and every family's nested requirement files (e.g.
# nemoskills' comet-requirements.txt). Catches the lock-level CVE class (a pinned
# dependency with a fix available) in seconds, before any image build; the image gate
# stays the backstop for what the lock cannot see: apt packages, vendored harnesses,
# and bits vendored inside tools (npm's own dependencies, setuptools' _vendor). Same
# rule as the image gate (fixable TRIVY_GATE_SEVERITY, scan-ignore the documented
# exception list), and scan-image-* runs it first. trivy recognises a pip requirements
# file only by the name requirements.txt (any other name is "no supported files", i.e.
# a silent pass), so each one is scanned from a temp dir under that name. Each lock is
# scanned whole, so a package one fork pins below its fix fails here even when no
# image installs that fork (trivy reads no markers).
#
# Each file is copied alone into a temp dir under SCAN_CACHE (which a podman machine
# shares with its VM, unlike /tmp on macOS) and scanned there by the pinned TRIVY_IMAGE.
# --include-dev-deps: trivy's uv.lock parser marks every package it cannot reach from
# the project's default dependencies as dev and leaves it out, which skipped
# diskcache 5.6.3 (bird, ifbench and nemoskills install it through an extra) and
# pytest's set. With the flag, trivy reads all 460 packages, as osv-scanner does.
#
# Each file then goes through osv-scanner (OSV_IMAGE, pinned) and distill's
# osv-gate.py, as steps/train/distill's scan-lock-* does. trivy rates a Python
# advisory by its GHSA severity, and several that GHSA rates MODERATE, or not at all,
# carry a CVSS of 7 and above in their OSV record. osv-gate.py rates each advisory
# group by its highest CVSS, fails closed on an unscored fixable one, and reads
# scan-ignore with its package scopes, so a finding passes only if both gates pass.
OSV_IMAGE ?= ghcr.io/google/osv-scanner:v2.7.1@sha256:a70ffffc2bfd33482953e5d6b64c6fcdb30239717a07b0f0d3ab2859ce3e4cde
OSV_GATE  ?= $(CURDIR)/../train/distill/images/osv-gate.py
scan-deps:
	$(check-severity)
	@mkdir -p "$(SCAN_CACHE)/trivy"
	@rc=0; \
	$(call gen-ignore,deps); \
	for f in src/core/uv.lock images/base/vllm/uv.lock $$(ls */*requirements*.txt 2>/dev/null); do \
	  echo "== $$f (fixable $(TRIVY_GATE_SEVERITY))"; \
	  d=$$(mktemp -d "$(SCAN_CACHE)/deps.XXXXXX") || exit 1; \
	  case "$$f" in *.txt) cp "$$f" "$$d/requirements.txt";; *) cp "$$f" "$$d/";; esac || { rm -rf "$$d"; exit 1; }; \
	  $(DOCKER) run --rm -v "$$d:/scan/src:ro,Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" \
	    $${ign:+-v "$$ign:/scan/ignore.yaml:ro,Z"} $(TRIVY_IMAGE) fs --quiet --scanners vuln --timeout $(TRIVY_TIMEOUT) \
	    --severity $(TRIVY_GATE_SEVERITY) --ignore-unfixed --include-dev-deps $${ign:+--ignorefile /scan/ignore.yaml} \
	    --exit-code 3 --format table /scan/src; frc=$$?; \
	  case $$frc in \
	    0) echo "OK: $$f has no fixable $(TRIVY_GATE_SEVERITY) vulnerabilities" ;; \
	    3) echo "SCAN-DEPS FAILED: $$f has fixable $(TRIVY_GATE_SEVERITY) vulnerabilities (above); raise them or record them in $(SCAN_IGNORE)" >&2; rc=1 ;; \
	    *) echo "SCAN-DEPS FAILED: trivy did not run on $$f (exit $$frc)" >&2; rc=1 ;; \
	  esac; \
	  case "$$f" in *.txt) lf="requirements.txt:/scan/src/requirements.txt";; *) lf="/scan/src/uv.lock";; esac; \
	  echo "== $$f (osv-scanner; gate: fixable $(SCAN_SEVERITY) by the advisory group's highest CVSS)"; \
	  $(DOCKER) run --rm -v "$$d:/scan/src:ro,Z" $(OSV_IMAGE) scan source --lockfile "$$lf" --format json > "$$d/osv.json"; orc=$$?; \
	  if [ $$orc -ne 0 ] && [ $$orc -ne 1 ]; then \
	    echo "SCAN-DEPS FAILED: osv-scanner did not run on $$f (exit $$orc)" >&2; rc=1; \
	  elif $(PYTHON3) "$(OSV_GATE)" $(SCAN_SEVERITY) --summarise-stale $${ignsrc:+--ignore "$$ignsrc"} < "$$d/osv.json"; then \
	    echo "OK: $$f has no fixable $(SCAN_SEVERITY) vulnerabilities by CVSS"; \
	  else \
	    echo "SCAN-DEPS FAILED: $$f has fixable $(SCAN_SEVERITY) vulnerabilities by CVSS (above); raise them or record them in $(SCAN_IGNORE)" >&2; rc=1; \
	  fi; \
	  rm -rf "$$d"; \
	done; \
	[ $$rc -eq 0 ] && echo "OK: dependencies clean" || exit 1

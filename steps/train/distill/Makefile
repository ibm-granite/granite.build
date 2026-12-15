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
# Build the two images every distillation step runs on. The steps themselves build
# nothing (their Makefiles have no Dockerfile, so they build no image); their templates pin
# these images by tag. The build context is this directory: both Dockerfiles COPY the
# shared src/ package and each step's skypilot/src/ from here.
#
#   make images REGISTRY=quay.io/granitebuild             build both
#   make image-gpu REGISTRY=...  /  make image-cpu ...    build one
#   make fix-locks                                        raise vulnerable lock packages to their fix
#   make scan-images REGISTRY=...                         scan both built images (run before publishing)
#   make publish-images REGISTRY=...                      scan, then push both (needs a prior login)
#
# scan-images catches before the push most of what quay.io's own scan reports, so an
# image is not rejected at quay and then rebuilt. It runs, for each image:
#   - osv-scanner on images/<x>/uv.lock: the exact Python set `uv sync --locked`
#     installs, against OSV (quay's source for Python advisories);
#   - trivy on the built image (OS packages from the base and apt, the Python venv,
#     the uv binary), saved to a tar so no registry or daemon socket is needed.
# Each FAILS on a fixable vulnerability at SCAN_SEVERITY (default HIGH; CVSS >= 7
# for OSV) and prints the fixable HIGH and above findings as a report.
#
# publish-image-<x> runs scan-image-<x> first and pushes only if it passes, so an image
# is never pushed unscanned. SKIP_SCAN=true (exactly `true`) skips it, e.g. to push an
# image you scanned in this shell a minute ago. Accepted exceptions live in
# images/<x>/scan-ignore, one advisory id per line with the reason and the issue that
# removes it: both gates (and fix-locks) read it, a listed finding is printed as
# IGNORED, and an entry that matches nothing is reported so it gets deleted. Unfixable findings (e.g. linux-libc-dev in the CUDA devel base) never fail
# it. quay (Clair) can still flag a package neither tool does, so check quay's scan
# of the pushed tag too. Both scanners run as pinned containers (no local install);
# trivy's database is cached under SCAN_CACHE. scan-locks alone needs no build.
#
# fix-locks (images/fix-locks.py) automates the lock half: for each fixable finding at
# SCAN_SEVERITY it adds `<pkg>>=<fixed version>` to [tool.uv] constraint-dependencies in
# images/<x>/pyproject.toml, runs `uv lock` (which moves only what a constraint forces),
# rescans and repeats. It never edits [project] dependencies: a package pinned there
# EXACTLY below its fix (vllm==0.11.0 in the GPU image) is reported BLOCKED, and a fix
# a transitive pin rules out is reported UNSATISFIABLE and left out. It needs `uv` on
# PATH. Review `git diff images/`, then rebuild and test: a fix can be a major version.
#
# The images are $(REGISTRY)/$(IMAGE_PREFIX)/<gpu|cpu>:$(IMAGE_VERSION). IMAGE_PREFIX
# defaults to this directory's path from the repo root plus images/, matching the
# Dockerfiles' location (steps/train/distill/images/<gpu|cpu>/), the way every other
# quay.io/granitebuild repository is named after the folder it is built from. On
# quay.io the repository must exist and be PUBLIC before the first push (a push
# creates it private, and SkyPilot pulls anonymously).
#
# IMAGE_VERSION defaults to the git short SHA, so a tag names the commit it was built
# from. publish-* refuses to overwrite a tag already on the registry: a published tag
# must keep meaning one image. Pass PUBLISH_OVERWRITE=true to replace it on purpose.
# After publishing, `make repin REGISTRY=... IMAGE_VERSION=<the published tag>` points
# every step at the new images and re-publishes them (see the target below). Do not
# repin with a search-and-replace on the bare tag: that also rewrites provenance notes
# ("measured on image <tag>") that must keep naming the image they were measured on.

IMAGES := gpu cpu

REGISTRY          ?=
PLATFORM          ?= linux/amd64
# The `image-support` build context every image's last step mounts: the /licenses
# generator (see ../../scripts/image-support/finalize-image.sh).
IMAGE_SUPPORT_DIR ?= $(abspath ../../scripts/image-support)
DOCKER            ?= podman
IMAGE_VERSION     ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo latest)
IMAGE_PREFIX      ?= steps/train/distill/images
PUBLISH_OVERWRITE ?= false
TAG_STATUS        := sh ../../scripts/registry-tag-status.sh

# HIGH, not CRITICAL: a fixable HIGH ships only if it is recorded in the
# image's scan-ignore; silence is not acceptance.
SCAN_SEVERITY     ?= HIGH
# trivy's --severity is a set, not a floor: `--severity HIGH` drops CRITICAL. The gate
# therefore passes SCAN_SEVERITY and above, plus UNKNOWN, so an unscored fixable finding
# fails closed as it does in osv-gate.py. Same as steps/aux/hf-export.
SEVERITY_UP_CRITICAL := CRITICAL
SEVERITY_UP_HIGH     := HIGH,CRITICAL
SEVERITY_UP_MEDIUM   := MEDIUM,HIGH,CRITICAL
SEVERITY_UP_LOW      := LOW,MEDIUM,HIGH,CRITICAL
TRIVY_GATE_SEVERITY   = UNKNOWN,$(SEVERITY_UP_$(SCAN_SEVERITY))
check-severity = $(if $(SEVERITY_UP_$(SCAN_SEVERITY)),,$(error SCAN_SEVERITY=$(SCAN_SEVERITY) is not one of CRITICAL HIGH MEDIUM LOW))
SCAN_CACHE        ?= $(HOME)/.cache/gb-image-scan
# trivy's own default (5m) is too short for the multi-GB GPU images and fails the scan
# (closed) with "context deadline exceeded".
TRIVY_TIMEOUT     ?= 30m
TRIVY_IMAGE       ?= ghcr.io/aquasecurity/trivy:0.76.2@sha256:8f6bb947dbc528902e11f2f5be52f7b519f6a39d5d148f41166f2040499768fb
SKIP_SCAN         ?= false
# After each push, the image's SPDX 2.3 SBOM is attached to its registry digest (#948):
# ../../scripts/publish-sbom.sh scans the image with syft and attaches the result as an
# OCI referrer with oras, keeping a copy under SBOM_DIR. A failure fails the publish with
# the image already pushed; sbom-image-<x> retries just the SBOM. SKIP_SBOM=true (exactly
# `true`) pushes without one. SYFT_IMAGE, ORAS_IMAGE and SBOM_DIR are empty here so the
# script's own pins and default apply; set them to override.
SKIP_SBOM         ?= false
SYFT_IMAGE        ?=
ORAS_IMAGE        ?=
SBOM_DIR          ?=
PUBLISH_SBOM       = DOCKER='$(DOCKER)' PLATFORM='$(PLATFORM)' SYFT_IMAGE='$(SYFT_IMAGE)' ORAS_IMAGE='$(ORAS_IMAGE)' SBOM_DIR='$(SBOM_DIR)' \
	SCAN_CACHE='$(SCAN_CACHE)' sh ../../scripts/publish-sbom.sh
OSV_IMAGE         ?= ghcr.io/google/osv-scanner:v2.7.1@sha256:a70ffffc2bfd33482953e5d6b64c6fcdb30239717a07b0f0d3ab2859ce3e4cde

image_ref = $(REGISTRY)/$(IMAGE_PREFIX)/$(1):$(IMAGE_VERSION)

.PHONY: repin help test-in-image images publish-images scan-images scan-locks fix-locks $(addprefix fix-lock-,$(IMAGES)) $(addprefix image-,$(IMAGES)) $(addprefix publish-image-,$(IMAGES)) $(addprefix sbom-image-,$(IMAGES)) $(addprefix scan-image-,$(IMAGES)) $(addprefix scan-lock-,$(IMAGES))

help:
	@echo "Targets: images, scan-locks, fix-locks, scan-images, publish-images, repin, test-in-image, image-<x>, sbom-image-<x>, scan-lock-<x>, fix-lock-<x>, scan-image-<x>, publish-image-<x> (x: $(IMAGES))"
	@echo "Set REGISTRY (e.g. quay.io/granitebuild); IMAGE_VERSION defaults to the git short SHA ($(IMAGE_VERSION))."

define require_registry
	@test -n "$(REGISTRY)" || { echo "REGISTRY is not set: make $@ REGISTRY=quay.io/granitebuild" >&2; exit 1; }
endef

images: $(addprefix image-,$(IMAGES))
publish-images: $(addprefix publish-image-,$(IMAGES))
scan-images: $(addprefix scan-image-,$(IMAGES))
scan-locks: $(addprefix scan-lock-,$(IMAGES))
fix-locks: $(addprefix fix-lock-,$(IMAGES))

# repin -- point every distill step at the published $(IMAGE_VERSION) images.
# Refuses unless every image is present on the registry, then rewrites only FULL image
# references ($(REGISTRY)/$(IMAGE_PREFIX)/<gpu|cpu>:<tag>) in the step templates and USAGE
# docs, so a bare tag in prose is never touched. Re-publishes each step and fails if
# any published copy still differs from its source.
repin:
	$(require_registry)
	@for i in $(IMAGES); do \
		ref="$(REGISTRY)/$(IMAGE_PREFIX)/$$i:$(IMAGE_VERSION)"; status=$$($(TAG_STATUS) "$$ref"); \
		[ "$$status" = present ] || { echo "repin: refusing, $$ref is $$status on the registry; publish it first" >&2; exit 1; }; \
	done
	@files=$$(ls */skypilot/step-template.yaml */skypilot/USAGE.md); \
	sed -i.repin-bak -E 's#($(subst .,\.,$(REGISTRY))/$(IMAGE_PREFIX)/(gpu|cpu)):[0-9a-f]{7,40}#\1:$(IMAGE_VERSION)#g' $$files; \
	rc=$$?; for f in $$files; do rm -f "$$f.repin-bak"; done; [ $$rc -eq 0 ] || exit $$rc
	@for d in */skypilot; do $(MAKE) -s -C $$d publish-step check-published || exit 1; done
	@echo "repin: every step now pins $(REGISTRY)/$(IMAGE_PREFIX)/<gpu|cpu>:$(IMAGE_VERSION); review 'git diff' and commit."

$(addprefix image-,$(IMAGES)): image-%:
	$(require_registry)
	$(DOCKER) build --platform $(PLATFORM) --build-context image-support=$(IMAGE_SUPPORT_DIR) -f images/$*/Dockerfile . -t $(call image_ref,$*)

$(addprefix publish-image-,$(IMAGES)): publish-image-%: $(if $(filter true,$(SKIP_SCAN)),,scan-image-%)
	$(require_registry)
	@$(if $(filter true,$(SKIP_SCAN)),echo "[publish] SKIP_SCAN=true: pushing $(call image_ref,$*) without scanning it",true)
	@if [ "$(PUBLISH_OVERWRITE)" != "true" ]; then \
		status=$$($(TAG_STATUS) "$(call image_ref,$*)"); \
		case "$$status" in \
			absent) ;; \
			present) echo "refusing: $(call image_ref,$*) is already published; bump IMAGE_VERSION or pass PUBLISH_OVERWRITE=true" >&2; exit 1 ;; \
			*) echo "refusing: could not check whether $(call image_ref,$*) is published (registry unreachable or not logged in)" >&2; exit 1 ;; \
		esac; \
	fi
	$(DOCKER) push $(call image_ref,$*)
	@if [ "$(SKIP_SBOM)" = "true" ]; then \
		echo "[publish] SKIP_SBOM=true: $(call image_ref,$*) is published WITHOUT an SBOM; attach one later with 'make sbom-image-$*'."; \
	else \
		$(PUBLISH_SBOM) '$(call image_ref,$*)' || { echo "[publish] ERROR: $(call image_ref,$*) is pushed, but its SBOM was not attached (see above); retry with 'make sbom-image-$* REGISTRY=$(REGISTRY) IMAGE_VERSION=$(IMAGE_VERSION)'." >&2; exit 1; }; \
	fi

# sbom-image-<x>: attach the SBOM of an already published image to its digest, as
# publish-image-<x> does after its push (a retry of that step).
$(addprefix sbom-image-,$(IMAGES)): sbom-image-%:
	$(require_registry)
	@$(PUBLISH_SBOM) '$(call image_ref,$*)'

# osv-scanner exits 1 on ANY finding (0 clean, 128 nothing scanned) and has no
# severity filter, so its JSON goes through images/osv-gate.py, which prints the HIGH
# and above findings with their fix version and fails only on a fixable one at
# SCAN_SEVERITY, like trivy's gate below. Exit codes other than 0/1 (no lock, network)
# fail as themselves.
$(addprefix scan-lock-,$(IMAGES)): scan-lock-%:
	@echo "[scan] osv-scanner images/$*/uv.lock (gate: fixable $(SCAN_SEVERITY))"
	@json=$$(mktemp) || exit 1; \
	$(DOCKER) run --rm -v "$(CURDIR)/images/$*:/src:ro,Z" $(OSV_IMAGE) \
		scan source --lockfile /src/uv.lock --format json > "$$json"; rc=$$?; \
	if [ $$rc -ne 0 ] && [ $$rc -ne 1 ]; then rm -f "$$json"; echo "[scan] osv-scanner failed (exit $$rc) on images/$*/uv.lock" >&2; exit $$rc; fi; \
	python3 images/osv-gate.py $(SCAN_SEVERITY) --ignore images/$*/scan-ignore < "$$json"; rc=$$?; rm -f "$$json"; \
	if [ $$rc -ne 0 ]; then echo "[scan] FAILED: images/$*/uv.lock has fixable $(SCAN_SEVERITY) vulnerabilities; raise those pins and run uv lock" >&2; exit $$rc; fi

# scan-image-<x> also runs scan-lock-<x>. The image is saved to a tar under SCAN_CACHE,
# scanned from there and the tar removed, so trivy needs neither the registry nor
# podman's socket. The report pass (HIGH and above, fixable) fails only if trivy
# itself cannot run; the gate pass exits 3 on a fixable finding at SCAN_SEVERITY, so
# a finding is told apart from trivy failing (pull, database download).
$(addprefix scan-image-,$(IMAGES)): scan-image-%: scan-lock-%
	$(check-severity)
	$(require_registry)
	@$(DOCKER) image exists $(call image_ref,$*) 2>/dev/null || $(DOCKER) image inspect $(call image_ref,$*) >/dev/null 2>&1 || \
		{ echo "[scan] $(call image_ref,$*) is not built: run make image-$* REGISTRY=$(REGISTRY) first" >&2; exit 1; }
	@mkdir -p "$(SCAN_CACHE)/trivy"
	@tar="$(SCAN_CACHE)/$*-$(IMAGE_VERSION).tar"; rm -f "$$tar"; \
	echo "[scan] saving $(call image_ref,$*)"; \
	$(DOCKER) save -o "$$tar" $(call image_ref,$*) || { rm -f "$$tar"; exit 1; }; \
	ign=""; if [ -f images/$*/scan-ignore ]; then \
		ign="-v $(CURDIR)/images/$*/scan-ignore:/scan/ignore:ro,Z"; \
		echo "[scan] accepting the advisories listed in images/$*/scan-ignore"; fi; \
	trivy() { $(DOCKER) run --rm -v "$$tar:/scan/image.tar:ro,Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" $$ign \
		$(TRIVY_IMAGE) image --input /scan/image.tar --timeout $(TRIVY_TIMEOUT) --scanners vuln --ignore-unfixed --quiet \
		$${ign:+--ignorefile /scan/ignore} "$$@"; }; \
	trivy_all() { $(DOCKER) run --rm -v "$$tar:/scan/image.tar:ro,Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" $$ign \
		$(TRIVY_IMAGE) image --input /scan/image.tar --timeout $(TRIVY_TIMEOUT) --scanners vuln --quiet \
		$${ign:+--ignorefile /scan/ignore} "$$@"; }; \
	echo "[scan] trivy report (HIGH,CRITICAL, fixed and unfixed) for $(call image_ref,$*)"; \
	trivy_all --severity HIGH,CRITICAL --format table; rc=$$?; \
	if [ $$rc -ne 0 ]; then rm -f "$$tar"; echo "[scan] trivy did not run (exit $$rc); see the error above" >&2; exit $$rc; fi; \
	echo "[scan] trivy gate (fixable $(TRIVY_GATE_SEVERITY)) for $(call image_ref,$*)"; \
	trivy --severity $(TRIVY_GATE_SEVERITY) --exit-code 3 --format table --skip-db-update; rc=$$?; \
	rm -f "$$tar"; \
	case $$rc in \
		0) ;; \
		3) echo "[scan] FAILED: $(call image_ref,$*) has fixable $(TRIVY_GATE_SEVERITY) vulnerabilities; fix them before publish-image-$*" >&2; exit 1 ;; \
		*) echo "[scan] trivy did not run (exit $$rc); see the error above" >&2; exit $$rc ;; \
	esac; \
	echo "[scan] $(call image_ref,$*): no fixable $(TRIVY_GATE_SEVERITY) vulnerabilities"

# ---- the step unit suites, inside the GPU image ----------------------------------------
# Most of the trainer's tests (trl 1.x, the loss numerics, the label and cache paths) skip in
# a step's `make test`, because the repo venv has no torch or trl. This runs every GPU step's
# unit suites inside a GPU image instead, on the CPU (CUDA_VISIBLE_DEVICES empty): the
# image's own venv and its baked trainer package (/opt/distill/src), with the tests read
# from this checkout. test_step_template.py is left out, and conftest.py with it
# (--noconftest): both need gbserver's test helpers, which only the repo venv has, and the
# step's `make test` runs them. The image has neither uv nor pip, so pytest is installed on
# this host, with uv (from the network), into TEST_IN_IMAGE_PT, which is mounted at /tmp/pt.
# Its wheels are pure Python, picked for the image's Python (TEST_IN_IMAGE_PYTHON); the
# directory is kept and reused. MOUNT_SRC=1 mounts this checkout's src/ over the baked
# package, to test changed trainer code against an existing image.
#   make test-in-image IMAGE=quay.io/granitebuild/steps/train/distill/images/gpu:<tag>
TEST_IN_IMAGE_STEPS  ?= logit-distill student-sft teacher-logits teacher-divergence repetition-check preflight-check
TEST_IN_IMAGE_PYTEST ?= pytest==9.1.1
TEST_IN_IMAGE_PYTHON ?= 3.12
TEST_IN_IMAGE_PT     ?= $(or $(XDG_CACHE_HOME),$(HOME)/.cache)/granite.build/test-in-image/$(subst ==,-,$(TEST_IN_IMAGE_PYTEST))-py$(TEST_IN_IMAGE_PYTHON)
TEST_IN_IMAGE_SRC_MOUNT = $(if $(filter 1,$(MOUNT_SRC)),-v "$(CURDIR)/src/gb_steps_post_training:/opt/distill/src/gb_steps_post_training:ro$(comma)Z")
comma := ,
define TEST_IN_IMAGE_SCRIPT
python -c 'import gb_steps_post_training as p; print("[test-in-image] trainer package:", p.__path__[0])'
rc=0
for s in $$STEPS; do
  files=$$(ls /w/$$s/skypilot/test/test_*.py | grep -v /test_step_template.py)
  echo "[test-in-image] $$s"
  (cd /tmp && PYTHONPATH="/tmp/pt:/w/$$s/skypilot/src:/w/$$s/skypilot/test:$$PYTHONPATH" python -m pytest -q -p no:cacheprovider --noconftest -rs $$files) || rc=1
done
exit $$rc
endef
export TEST_IN_IMAGE_SCRIPT

test-in-image:
	@[ -n "$(IMAGE)" ] || { echo "[test-in-image] set IMAGE=<GPU image ref>" >&2; exit 2; }
	@command -v uv >/dev/null 2>&1 || { echo "[test-in-image] uv is not on PATH (https://docs.astral.sh/uv/); it installs pytest for the image" >&2; exit 1; }
	@mkdir -p "$(TEST_IN_IMAGE_PT)" && uv pip install -q --target "$(TEST_IN_IMAGE_PT)" \
		--python-version $(TEST_IN_IMAGE_PYTHON) --only-binary :all: "$(TEST_IN_IMAGE_PYTEST)" \
		|| { echo "[test-in-image] could not install $(TEST_IN_IMAGE_PYTEST) into $(TEST_IN_IMAGE_PT)" >&2; exit 2; }
	$(DOCKER) run --rm --network=host -v "$(CURDIR):/w:ro,Z" -v "$(TEST_IN_IMAGE_PT):/tmp/pt:ro,Z" \
		$(TEST_IN_IMAGE_SRC_MOUNT) \
		-e CUDA_VISIBLE_DEVICES= -e TRL_EXPERIMENTAL_SILENCE=1 -e HF_HOME=/tmp/hf \
		-e STEPS="$(TEST_IN_IMAGE_STEPS)" \
		$(IMAGE) bash -c "$$TEST_IN_IMAGE_SCRIPT"

$(addprefix fix-lock-,$(IMAGES)): fix-lock-%:
	@command -v uvx >/dev/null 2>&1 || { echo "[fix-lock] uvx is not on PATH (https://docs.astral.sh/uv/)" >&2; exit 1; }
	@echo "[fix-lock] images/$*/uv.lock (fixable $(SCAN_SEVERITY)); uv pinned to 0.13.6, the images' own build version"
	@python3 images/fix-locks.py images/$* $(SCAN_SEVERITY) -- \
		$(DOCKER) run --rm -v "$(CURDIR)/images/$*:/src:ro,Z" $(OSV_IMAGE) \
		scan source --lockfile /src/uv.lock --format json

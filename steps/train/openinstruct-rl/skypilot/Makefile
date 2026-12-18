# openinstruct-rl step for SkyPilot: GRPO (open_instruct.grpo_fast) on upstream
# Open-Instruct. Custom-image step: the Dockerfile here bakes Open-Instruct, the
# build-time patches and src/ into the image, pushed as
# $(REGISTRY)/steps/train/openinstruct-rl/skypilot:<IMAGE_VERSION>.
#
# The image is the openinstruct-sft image's sibling: the same Open-Instruct pin, base
# and security pins, except that it KEEPS vLLM (grpo_fast generates with it in-process).
# The rm-server and code-server steps (steps/serve/) run from this image too.
STEP_NAME := openinstruct-rl

# Public namespace. The step's repository there must be public; see
# steps/README.md, "Registry credentials" and "A custom image-based step's image repository".
REGISTRY ?= quay.io/granitebuild

# The image tag. A stable version instead of the per-commit git SHA, for the reasons
# the openinstruct-sft Makefile gives (a large image, cached per tag by the site's image cache).
# Bump the suffix when the Dockerfile, patches/ or src/ changes; the prefix with the
# Open-Instruct pin.
IMAGE_VERSION ?= oi-v0.3.0-7

include ../../../common.mk

# ── scan-image ─────────────────────────────────────────────────────────────────────
# The gate to run before `make publish-image` (README.md, "Scanning"): no fixable
# CRITICAL, except the advisories listed in scan-ignore (the steps/eval format: one id
# per line, an expiry, and the package URLs it is accepted in).
#   * trivy over the built image, with scan-ignore turned into trivy's YAML ignore file
#     by steps/eval/scripts/trivy-ignore.py (which keeps each entry's package scope);
#   * osv-scanner over the image venv's Python packages (listed out of the image by
#     steps/train/shared/venv_freeze.py), gated by steps/train/distill/images/osv-gate.py with the same scan-ignore.
# Both scanners run as pinned containers; trivy's database is cached under SCAN_CACHE.
SCAN_IGNORE   ?= $(CURDIR)/scan-ignore
SCAN_SEVERITY ?= CRITICAL
# A second gate: no fixable HIGH outside scan-ignore and scan-baseline, the HIGH
# backlog recorded when this gate came in (#567), so it cannot grow unnoticed.
# `make scan-baseline` rewrites the file from a scan; review its diff.
SCAN_BASELINE ?= $(CURDIR)/scan-baseline
BASELINE_GEN  := $(CURDIR)/../../shared/scan_baseline.py
# The venv's packages for osv-scanner, printed by the venv's python: the image has no
# uv or pip to `pip freeze` with.
VENV_FREEZE   := $(CURDIR)/../../shared/venv_freeze.py
SCAN_CACHE    ?= $(HOME)/.cache/gb-image-scan
TRIVY_TIMEOUT ?= 30m
TRIVY_IMAGE   ?= ghcr.io/aquasecurity/trivy:0.76.2@sha256:8f6bb947dbc528902e11f2f5be52f7b519f6a39d5d148f41166f2040499768fb
OSV_IMAGE     ?= ghcr.io/google/osv-scanner:v2.7.1@sha256:a70ffffc2bfd33482953e5d6b64c6fcdb30239717a07b0f0d3ab2859ce3e4cde
TRIVY_IGNORE_GEN := $(CURDIR)/../../../eval/scripts/trivy-ignore.py
OSV_GATE         := $(CURDIR)/../../distill/images/osv-gate.py
PYTHON3       ?= python3

.PHONY: scan-image
scan-image:
	@$(DOCKER) image inspect $(IMAGE_REF) >/dev/null 2>&1 || \
		{ echo "[scan] $(IMAGE_REF) is not built: run make image first" >&2; exit 1; }
	@mkdir -p "$(SCAN_CACHE)/trivy"
	@[ -f "$(SCAN_BASELINE)" ] || \
		{ echo "[scan] no $(SCAN_BASELINE): run make scan-baseline, review it, and commit it" >&2; exit 1; }
	@set -u; d="$$(mktemp -d)"; trap 'rm -rf "$$d"' EXIT; \
	$(PYTHON3) "$(TRIVY_IGNORE_GEN)" "$(SCAN_IGNORE)" "$$d/trivy-ignore.yaml" || exit 1; \
	cat "$(SCAN_IGNORE)" "$(SCAN_BASELINE)" > "$$d/ignore-high"; \
	$(PYTHON3) "$(TRIVY_IGNORE_GEN)" "$$d/ignore-high" "$$d/trivy-ignore-high.yaml" || exit 1; \
	echo "[scan] saving $(IMAGE_REF)"; \
	$(DOCKER) save -o "$$d/image.tar" $(IMAGE_REF) || exit 1; \
	t() { $(DOCKER) run --rm -v "$$d:/scan:ro,Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" \
		$(TRIVY_IMAGE) image --input /scan/image.tar --timeout $(TRIVY_TIMEOUT) --scanners vuln --quiet \
		--ignorefile /scan/trivy-ignore.yaml "$$@"; }; \
	echo "[scan] trivy report (HIGH,CRITICAL, fixed and unfixed) for $(IMAGE_REF)"; \
	t --severity HIGH,CRITICAL --format table; rc=$$?; \
	[ $$rc -eq 0 ] || { echo "[scan] trivy did not run (exit $$rc)" >&2; exit $$rc; }; \
	echo "[scan] trivy gate (fixable $(SCAN_SEVERITY)) for $(IMAGE_REF)"; \
	t --severity UNKNOWN,$(SCAN_SEVERITY) --ignore-unfixed --exit-code 3 --format table --skip-db-update; rc=$$?; \
	case $$rc in \
		0) ;; \
		3) echo "[scan] FAILED: $(IMAGE_REF) has fixable $(SCAN_SEVERITY) vulnerabilities not in scan-ignore" >&2; exit 1 ;; \
		*) echo "[scan] trivy did not run (exit $$rc)" >&2; exit $$rc ;; \
	esac; \
	echo "[scan] trivy gate (fixable HIGH outside scan-ignore and scan-baseline) for $(IMAGE_REF)"; \
	t --severity HIGH --ignore-unfixed --exit-code 3 --format table --skip-db-update \
		--ignorefile /scan/trivy-ignore-high.yaml; rc=$$?; \
	case $$rc in \
		0) ;; \
		3) echo "[scan] FAILED: $(IMAGE_REF) has fixable HIGH vulnerabilities outside scan-ignore and scan-baseline (new findings: fix them, or accept them in scan-ignore)" >&2; exit 1 ;; \
		*) echo "[scan] trivy did not run (exit $$rc)" >&2; exit $$rc ;; \
	esac; \
	echo "[scan] osv-scanner over the image venv's Python packages"; \
	mkdir -p "$$d/src"; \
	$(DOCKER) run --rm -v "$(VENV_FREEZE):/tmp/venv_freeze.py:ro,Z" --entrypoint /opt/open-instruct/.venv/bin/python $(IMAGE_REF) /tmp/venv_freeze.py \
		> "$$d/src/requirements.txt" || exit 1; \
	echo "[scan] $$(wc -l < "$$d/src/requirements.txt") packages"; \
	$(DOCKER) run --rm -v "$$d/src:/scan/src:ro,Z" $(OSV_IMAGE) scan source --no-resolve \
		--lockfile requirements.txt:/scan/src/requirements.txt --format json > "$$d/osv.json"; rc=$$?; \
	if [ $$rc -ne 0 ] && [ $$rc -ne 1 ]; then echo "[scan] osv-scanner did not run (exit $$rc)" >&2; exit $$rc; fi; \
	$(PYTHON3) "$(OSV_GATE)" $(SCAN_SEVERITY) --ignore "$(SCAN_IGNORE)" < "$$d/osv.json" || \
		{ echo "[scan] FAILED: fixable $(SCAN_SEVERITY) Python advisories not in scan-ignore (above)" >&2; exit 1; }; \
	echo "[scan] osv gate (fixable HIGH outside scan-ignore and scan-baseline)"; \
	$(PYTHON3) "$(OSV_GATE)" HIGH --summarise-stale --ignore "$$d/ignore-high" < "$$d/osv.json" || \
		{ echo "[scan] FAILED: fixable HIGH Python advisories outside scan-ignore and scan-baseline (above)" >&2; exit 1; }; \
	echo "[scan] $(IMAGE_REF): no fixable $(SCAN_SEVERITY) outside scan-ignore, no fixable HIGH outside scan-ignore and scan-baseline"

# ── scan-baseline ──────────────────────────────────────────────────────────────────
# Rewrite scan-baseline from a scan of the built image: trivy's fixable HIGH findings
# after scan-ignore, and osv-scanner's HIGH (or unscored) Python advisories. Review
# the diff before committing it (steps/train/shared/scan_baseline.py).
.PHONY: scan-baseline
scan-baseline:
	@$(DOCKER) image inspect $(IMAGE_REF) >/dev/null 2>&1 || \
		{ echo "[scan] $(IMAGE_REF) is not built: run make image first" >&2; exit 1; }
	@mkdir -p "$(SCAN_CACHE)/trivy"
	@set -u; d="$$(mktemp -d)"; trap 'rm -rf "$$d"' EXIT; \
	$(PYTHON3) "$(TRIVY_IGNORE_GEN)" "$(SCAN_IGNORE)" "$$d/trivy-ignore.yaml" || exit 1; \
	$(DOCKER) save -o "$$d/image.tar" $(IMAGE_REF) || exit 1; \
	$(DOCKER) run --rm -v "$$d:/scan:Z" -v "$(SCAN_CACHE)/trivy:/root/.cache/trivy:Z" \
		$(TRIVY_IMAGE) image --input /scan/image.tar --timeout $(TRIVY_TIMEOUT) --scanners vuln --quiet \
		--ignorefile /scan/trivy-ignore.yaml --severity HIGH --ignore-unfixed \
		--format json --output /scan/trivy.json || exit 1; \
	mkdir -p "$$d/src"; \
	$(DOCKER) run --rm -v "$(VENV_FREEZE):/tmp/venv_freeze.py:ro,Z" --entrypoint /opt/open-instruct/.venv/bin/python $(IMAGE_REF) /tmp/venv_freeze.py \
		> "$$d/src/requirements.txt" || exit 1; \
	$(DOCKER) run --rm -v "$$d/src:/scan/src:ro,Z" $(OSV_IMAGE) scan source --no-resolve \
		--lockfile requirements.txt:/scan/src/requirements.txt --format json > "$$d/osv.json"; rc=$$?; \
	if [ $$rc -ne 0 ] && [ $$rc -ne 1 ]; then echo "[scan] osv-scanner did not run (exit $$rc)" >&2; exit $$rc; fi; \
	$(PYTHON3) "$(BASELINE_GEN)" --trivy "$$d/trivy.json" --osv "$$d/osv.json" \
		--image "$(IMAGE_REF)" --out "$(SCAN_BASELINE)"

# ── overrides ──────────────────────────────────────────────────────────────────────
# Recompile requirements-overrides.txt (the hashed packages the Dockerfile installs
# on top of upstream's lock) from requirements-overrides.in, against the
# Open-Instruct commit the Dockerfile pins. Needs uv and network access to GitHub
# and PyPI (steps/train/shared/compile_overrides.py).
OI_COMMIT = $(shell sed -n 's/^ARG OPEN_INSTRUCT_COMMIT=//p' $(DOCKERFILE))
.PHONY: overrides
overrides:
	$(PYTHON3) $(CURDIR)/../../shared/compile_overrides.py --commit $(OI_COMMIT) \
		--in requirements-overrides.in --out requirements-overrides.txt

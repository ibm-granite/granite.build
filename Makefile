SHELL=/bin/bash
# Useful commands for building and running
PYTHON=python3
# PIP_USER is unset for every pip call: a globally exported PIP_USER=1 (common on
# rootless hosts) makes pip refuse to install into a venv ("Can not perform a
# '--user' install"), and every pip call here runs inside $(VENVDIR).
PIP=env -u PIP_USER $(PYTHON) -m pip
DOCKER ?= podman
GB_GH_DOMAIN ?= github.ibm.com
VENVDIR=.venv
# pip install targets (extras) for the $(VENVDIR) rule. VENV_INSTALL_TARGET is the
# default, used by `make venv` and by targets that depend on $(VENVDIR) directly
# (e.g. `make build`); `make ibm-venv` builds with IBM_VENV_INSTALL_TARGET instead.
VENV_INSTALL_TARGET ?= .[standalone,thirdparty,dev]
IBM_VENV_INSTALL_TARGET ?= .[all,dev]
VENV_USE_ARTIFACTORY ?=
# The $(VENVDIR) rule records the flavor it built here (ibm or standalone).
VENV_FLAVOR_FILE = $(VENVDIR)/.flavor
ARTIFACTORY_DESTINATION=https://na.artifactory.swg-devops.com/artifactory/api/pypi/res-data-engineering-team-pypi-local
# Eventually this number (a percentage over all the code) needs to be bumped up.
MIN_COVERAGE?=20
PYTEST_TEST_TARGETS ?= test

GB_ENVIRONMENT_LOWER ?= dev

GIT_COMMIT ?= $(shell git rev-parse HEAD)
GIT_DIRTY  = $(shell test -n "`git status --porcelain`" && echo "dirty-" || echo "")
IMAGE_NAME = gbserver
# Set the GBSERVER_IMAGE_TAG env var to override this (e.g. to point tests at an
# existing registry image); otherwise default to the local git-derived tag.
IMAGE_TAG  ?= $(if $(GBSERVER_IMAGE_TAG),$(GBSERVER_IMAGE_TAG),${GIT_DIRTY}commit-${GIT_COMMIT})
IMAGE_NAME_AND_TAG = ${IMAGE_NAME}:${IMAGE_TAG}

SIDECAR_IMAGE_NAME = gb-sidecar-monitoring
# SIDECAR_IMAGE_TAG ?= 0.4.12
# Set the GBSERVER_SIDECAR_MONITORING_IMAGE_TAG env var to override this; otherwise
# default to the local git-derived tag.
SIDECAR_IMAGE_TAG ?= $(if $(GBSERVER_SIDECAR_MONITORING_IMAGE_TAG),$(GBSERVER_SIDECAR_MONITORING_IMAGE_TAG),${GIT_DIRTY}commit-${GIT_COMMIT})
SIDECAR_IMAGE_NAME_AND_TAG = ${SIDECAR_IMAGE_NAME}:${SIDECAR_IMAGE_TAG}

DEV_IMAGE_REGISTRY = us.icr.io/cil15-shared-registry/gb-dev
DEV_IMAGE = ${DEV_IMAGE_REGISTRY}/${IMAGE_NAME_AND_TAG}
DEV_SIDECAR_IMAGE = ${DEV_IMAGE_REGISTRY}/${SIDECAR_IMAGE_NAME_AND_TAG}

STAGING_IMAGE_REGISTRY = us.icr.io/cil15-shared-registry/gb-staging
STAGING_IMAGE = ${STAGING_IMAGE_REGISTRY}/${IMAGE_NAME_AND_TAG}
STAGING_SIDECAR_IMAGE = ${STAGING_IMAGE_REGISTRY}/${SIDECAR_IMAGE_NAME_AND_TAG}

PROD_IMAGE_REGISTRY = us.icr.io/cil15-shared-registry/gb-prod
PROD_IMAGE = ${PROD_IMAGE_REGISTRY}/${IMAGE_NAME_AND_TAG}
PROD_IMAGE_TAG_LATEST = ${PROD_IMAGE_REGISTRY}/${IMAGE_NAME}:latest
PROD_SIDECAR_IMAGE = ${PROD_IMAGE_REGISTRY}/${SIDECAR_IMAGE_NAME_AND_TAG}

_SUCCESS := "\033[32m[%s]\033[0m %s\n" # Green text for "printf"
_ERROR := "\033[31m[%s]\033[0m %s\n" # Red text for "printf"

# Avoid asking the user for confirmation if we export ASK_USER_TO_CONFIRM=false
# This is meant for non-interactive usage in scripts.
ASK_USER_TO_CONFIRM ?= true
EXTRA_BUILD_PARAM ?=
PYTEST_NUM_TEST_PROC ?= auto
#PYTEST_DIST_MODE ?= worksteal 	# 26 min, but faile test_build_watcher_c/gpu
PYTEST_DIST_MODE ?= loadgroup
# Coverage args for the .test target. Override empty (e.g. `make quick-tests PYTEST_COV=`)
# to run without coverage — useful to isolate the pytest-cov + xdist shutdown hang.
PYTEST_COV ?= --cov --cov-report=xml
# The coverage gate only runs when coverage was collected; otherwise it's a no-op.
COVERAGE_GATE = $(if $(strip $(PYTEST_COV)),coverage report --fail-under=$(MIN_COVERAGE) --sort=Cover,true)
# Output capture flag. Default -s (no capture) streams live logs. Override empty
# (`make quick-tests PYTEST_CAPTURE=`) to let pytest capture output — handy when
# debugging xdist/subprocess interactions.
PYTEST_CAPTURE ?= -s
# The Mode-2 step build tests under test/steps/ are auto-marked `extended` by
# test/steps/conftest.py (see steps/README.md), so `not extended` keeps them out of
# the quick/PR selections while extended-tests runs them; no dedicated marker needed.
DEFAULT_PYTEST_MARKERS ?= not secret_manager and not nats_server and not docker_required
# PR runs the quick (non-extended) selection; merge includes extended tests.
PR_PYTEST_MARKERS ?= $(DEFAULT_PYTEST_MARKERS) and not extended
MERGE_PYTEST_MARKERS ?=  $(DEFAULT_PYTEST_MARKERS)
STANDALONE_PYTEST_MARKERS ?= not secret_manager and not nats_server and not docker_required and not ibm and not nats and not extended

# `make` with no target lists the targets.
.DEFAULT_GOAL := help

# List the targets, grouped by section. A target is listed when its rule line ends
# with `## <description>`; it goes in the section named by the closest `##@ <name>`
# line above it. A section may be split across the file: its parts print together.
# Sections print in HELP_SECTIONS order, then any others in order of appearance.
# Unannotated targets (internal helpers) are hidden.
HELP_SECTIONS = Help|Setup|Formatting and checks|Test suites|Local test infrastructure|Frontend and Python packaging|Images, release and deployment|Admin (lakehouse tables)
##@ Help
.PHONY: help
help: ## List the targets with a short description (the default)
	@awk -v sections='$(HELP_SECTIONS)' 'BEGIN { FS = ":+[^#]*## "; n = split(sections, order, "|"); for (i = 1; i <= n; i++) seen[order[i]] = 1 } \
	/^##@ / { sec = substr($$0, 5); if (!(sec in seen)) { seen[sec] = 1; order[++n] = sec }; next } \
	/^[a-zA-Z0-9][a-zA-Z0-9_.-]*:.*## / { items[sec] = items[sec] sprintf("  %-28s %s\n", $$1, $$2) } \
	END {									\
		print "Usage: make <target> [VAR=value ...]";		\
		for (i = 1; i <= n; i++) if (order[i] in items) printf "\n%s:\n%s", order[i], items[order[i]]; \
	}' $(firstword $(MAKEFILE_LIST))

.PHONY: ask-user-to-confirm
ask-user-to-confirm:
	@if [[ "${ASK_USER_TO_CONFIRM}" == "true" ]] ; then \
		echo -n "Are you sure? [y/N] " && read ans && if [ $${ans:-'N'} = 'y' ]; then \
			printf $(_SUCCESS) "OK" "Continuing" ; \
			exit 0 ; \
		else \
			printf $(_ERROR) "NOT OK" "Stopping" ; \
			exit 1 ; \
		fi \
	else \
		echo 'asking user for confirmation is disabled' ; \
	fi

##@ Setup
.PHONY: info
info: ## Print the git state and the image names and tags the test and image targets use
	@echo "GB_ENVIRONMENT_LOWER  : ${GB_ENVIRONMENT_LOWER}"
	@echo "DOCKER                : ${DOCKER}"
	@echo "GIT_COMMIT            : ${GIT_COMMIT}"
	@echo "GIT_DIRTY             : ${GIT_DIRTY}"
	@echo "IMAGE_NAME_AND_TAG    : ${IMAGE_NAME_AND_TAG}"
	@echo "DEV_IMAGE             : ${DEV_IMAGE}"
	@echo "STAGING_IMAGE         : ${STAGING_IMAGE}"
	@echo "PROD_IMAGE            : ${PROD_IMAGE}"
	@echo "DEV_SIDECAR_IMAGE     : ${DEV_SIDECAR_IMAGE}"
	@echo "STAGING_SIDECAR_IMAGE : ${STAGING_SIDECAR_IMAGE}"
	@echo "PROD_SIDECAR_IMAGE    : ${PROD_SIDECAR_IMAGE}"
	@echo "export GBSERVER_IMAGE_TAG=${IMAGE_TAG}"
	@echo "export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=${SIDECAR_IMAGE_TAG}"
# Start the container daemon if not already running (macOS).
# Behaviour depends on DOCKER (default: podman):
#   podman  — podman machine start
#   colima  — colima start
#   docker  — open Docker Desktop
.PHONY: start-docker
start-docker: ## Start the container runtime (DOCKER=podman|colima|docker) if it isn't running
	@if [ "${DOCKER}" = "podman" ]; then \
		echo "Starting Podman machine..."; \
		if ! podman machine list --format "{{.Running}}" 2>/dev/null | grep -q "true"; then \
			podman machine start; \
		else \
			echo "Podman machine is already running."; \
		fi; \
	elif [ "${DOCKER}" = "colima" ]; then \
		echo "Starting colima (Docker daemon)..."; \
		if ! colima status > /dev/null 2>&1; then \
			colima start; \
		else \
			echo "colima is already running."; \
		fi; \
	elif [ "${DOCKER}" = "docker" ]; then \
		echo "Starting Docker Desktop..."; \
		if ! docker info > /dev/null 2>&1; then \
			open -a Docker; \
			echo "Waiting for Docker Desktop to be ready..."; \
			until docker info > /dev/null 2>&1; do sleep 2; done; \
			echo "Docker Desktop is ready."; \
		else \
			echo "Docker Desktop is already running."; \
		fi; \
	else \
		echo "Unknown DOCKER value '${DOCKER}'. Expected: podman, colima, or docker."; \
		exit 1; \
	fi

# NATS (JetStream) test server used by the messaging integration tests.
NATS_TEST_CONTAINER ?= gb-nats-test
NATS_TEST_PORT ?= 4222

##@ Local test infrastructure
# Start a containerised nats-server with JetStream for the messaging
# integration tests. Idempotent (removes any prior container) and blocks until
# the port accepts connections so the tests do not race the daemon coming up.
.PHONY: start-nats
start-nats: start-docker ## Start the NATS (JetStream) container the messaging tests use
	@echo "Starting NATS (JetStream) test server '${NATS_TEST_CONTAINER}'..."
	@${DOCKER} rm -f ${NATS_TEST_CONTAINER} >/dev/null 2>&1 || true
	@# No --rm: a crashed container must survive so the readiness-timeout path below
	@# can still read its logs. Cleanup is handled by the rm -f above on the next run
	@# and by the stop-nats target.
	@${DOCKER} run -d --name ${NATS_TEST_CONTAINER} \
		-p 127.0.0.1:${NATS_TEST_PORT}:4222 nats:latest -js >/dev/null
	@echo "Waiting for NATS on localhost:${NATS_TEST_PORT}..."
	@for i in $$(seq 1 30); do \
		if $(PYTHON) -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('localhost', ${NATS_TEST_PORT})))" 2>/dev/null; then \
			echo "NATS is ready."; \
			exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "ERROR: NATS did not become ready on port ${NATS_TEST_PORT}." >&2; \
	${DOCKER} logs ${NATS_TEST_CONTAINER} >&2 2>/dev/null || true; \
	exit 1

# Stop and remove the NATS test server started by start-nats.
.PHONY: stop-nats
stop-nats: ## Stop and remove the NATS test container
	@${DOCKER} rm -f ${NATS_TEST_CONTAINER} >/dev/null 2>&1 || true

# RabbitMQ test broker for test/integration/messaging/test_subscribe_api_rabbitmq.py.
# Its ports and guest/guest login match the GBSERVER_RABBITMQ_* defaults.
# `loopback_users []` lets guest log in through the published ports, which the
# broker sees as remote connections.
RABBITMQ_TEST_CONTAINER ?= gb-rabbitmq-test
RABBITMQ_TEST_IMAGE ?= rabbitmq:4-management

.PHONY: start-rabbitmq
start-rabbitmq: start-docker ## Start the RabbitMQ container the event-subscription tests use
	@echo "Starting RabbitMQ test broker '${RABBITMQ_TEST_CONTAINER}'..."
	@${DOCKER} rm -f ${RABBITMQ_TEST_CONTAINER} >/dev/null 2>&1 || true
	@# The tests expect this broker (guest/guest, loopback_users []) on the default
	@# ports, i.e. with the GBSERVER_RABBITMQ_* settings left unset; refuse to start
	@# if another one already holds them.
	@for port in 5672 15672; do \
		if $(PYTHON) -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('localhost', $$port)) != 0)" 2>/dev/null; then \
			echo "ERROR: port $$port is in use; stop the service on it (another RabbitMQ?) and rerun." >&2; \
			exit 1; \
		fi; \
	done
	@# Published on loopback only: guest/guest with loopback_users [] is an admin login
	@# from anywhere that reaches the ports.
	@${DOCKER} run -d --name ${RABBITMQ_TEST_CONTAINER} \
		-p 127.0.0.1:5672:5672 -p 127.0.0.1:15672:15672 \
		-e RABBITMQ_SERVER_ADDITIONAL_ERL_ARGS="-rabbit loopback_users []" \
		${RABBITMQ_TEST_IMAGE} >/dev/null
	@echo "Waiting for RabbitMQ (AMQP on localhost:5672, management API on :15672)..."
	@# Both, as the tests need both: the management API can answer before AMQP listens.
	@for i in $$(seq 1 60); do \
		if $(PYTHON) -c "import base64,socket,urllib.request as u; socket.create_connection(('localhost', 5672), timeout=1).close(); r=u.Request('http://localhost:15672/api/overview', headers={'Authorization': 'Basic ' + base64.b64encode(b'guest:guest').decode()}); u.urlopen(r, timeout=2)" >/dev/null 2>&1; then \
			echo "RabbitMQ is ready."; \
			exit 0; \
		fi; \
		sleep 1; \
	done; \
	echo "ERROR: RabbitMQ did not become ready." >&2; \
	${DOCKER} logs ${RABBITMQ_TEST_CONTAINER} >&2 2>/dev/null || true; \
	exit 1

.PHONY: stop-rabbitmq
stop-rabbitmq: ## Stop and remove the RabbitMQ test container
	@${DOCKER} rm -f ${RABBITMQ_TEST_CONTAINER} >/dev/null 2>&1 || true

.PHONY: check-git-status-clean
check-git-status-clean:
	@if [[ -z "${ALLOW_DIRTY}" ]] ; then if [[ -n "${GIT_DIRTY}" ]] ; then echo 'Please make sure the git status is clean or set ALLOW_DIRTY.' && exit 1 ; fi fi

# Fail if either resolved image tag reflects an uncommitted (dirty) git tree, since the
# matching image was likely never built/pushed to the registry. Bypass with ALLOW_DIRTY.
#
# This is a prerequisite only of the live test entrypoints that run cluster/
# BuildRunnerJob builds pulling the tagged image (extended-tests, test-pr,
# test-merge). It is deliberately NOT on the shared .test / py-test targets:
# mock/unit suites reached through them never pull an image, so a dirty tag is
# irrelevant there and the guard would only block the edit -> test -> commit loop.
.PHONY: check-image-tag-not-dirty
check-image-tag-not-dirty:
	@if [[ -z "${ALLOW_DIRTY}" ]] ; then \
		for _t in "$(IMAGE_TAG)" "$(SIDECAR_IMAGE_TAG)" ; do \
			if [[ "$$_t" == *dirty* ]] ; then \
				echo "Image tag '$$_t' reflects a dirty git tree; the matching image may not exist in the registry. Commit your changes, set GBSERVER_IMAGE_TAG / GBSERVER_SIDECAR_MONITORING_IMAGE_TAG to an existing tag (see 'make info'), or set ALLOW_DIRTY to override." && exit 1 ; \
			fi ; \
		done ; \
	fi

.PHONY: check-container-registry-login
check-container-registry-login:
	@echo "Checking if you are logged into ${DEV_IMAGE_REGISTRY}, ${STAGING_IMAGE_REGISTRY} and ${PROD_IMAGE_REGISTRY}"
	@if [ -z "${IBM_CLOUD_API_KEY}" ]; then																\
		echo "You can login to IBM Cloud using 'ibmcloud login --sso'";									\
		echo "set the container registry region 'ibmcloud cr region-set global'";						\
		echo "and then login to the container registry with 'ibmcloud cr login --client ${DOCKER}'";	\
		echo "Or set the IBM_CLOUD_API_KEY env var for cil15 account and run this again";				\
	else														\
		echo "Logging in to IBMCloud using API key";			\
		ibmcloud login -q --apikey ${IBM_CLOUD_API_KEY}; 		\
		ibmcloud target -g granite-build;					\
		ibmcloud cr region-set us-south;							\
		ibmcloud cr login --client ${DOCKER};					\
		ibmcloud cr region-set us-south;							\
	fi


# Find the most recent commit-tagged image for either gb-staging, gb-dev or gb-prod environments
# We ignore the "latest" tagged images since sidecar does not have that tag.
# Pass in GB_ENV = one of gb_staging or gb_dev
.PHONY: .get-commit-env-help 
.get-commit-env-help: 
	@$(MAKE) check-container-registry-login
	@echo Querying the IBM Container registry.  This may take a minute or so.
	@tmpfile=/tmp/get-commit-$$;						\
	ibmcloud cr images --no-va | grep $(GB_ENV) | grep $(IMAGE_NAME) > $$tmpfile; 	\
	for time in minute hour day month; do					\
	    timez=$$(cat $$tmpfile | grep -i $$time );				\
	    if [ ! -z "$$timez" ]; then						\
		echo "Image(s) found within the last N $${time}s...";		\
	 	cat $$tmpfile | grep -i $$time |  sort -n -k 5;			\
	 	image=$$(cat $$tmpfile | grep -i $$time |  sort -n -k 5 | grep -v latest | head -n 1);		\
	 	image_tag=$$(echo $$image | awk '{print $$2}');			\
		break;								\
	    fi;									\
	done;									\
	rm $$tmpfile;								\
	echo "export GBSERVER_IMAGE_TAG=$${image_tag}";				\
	echo "export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=$${image_tag}"
	
##@ Images, release and deployment
.PHONY: get-latest-staging-image-tag
get-latest-staging-image-tag: ## Print GBSERVER_*_IMAGE_TAG exports for the newest staging image
	$(MAKE) GB_ENV=gb-staging .get-commit-env-help

.PHONY: get-latest-dev-image-tag
get-latest-dev-image-tag: ## Print GBSERVER_*_IMAGE_TAG exports for the newest dev image
	$(MAKE) GB_ENV=gb-dev .get-commit-env-help

.PHONY: get-latest-prod-image-tag
get-latest-prod-image-tag: ## Print GBSERVER_*_IMAGE_TAG exports for the newest prod image
	$(MAKE) GB_ENV=gb-prod .get-commit-env-help


.PHONY: check-github-token
check-github-token:
	@if [[ -z "${GITHUB_TOKEN}" ]] ; then echo 'Please set the environment variable GITHUB_TOKEN' && exit 1 ; fi

.PHONY: check-table-prefix
check-table-prefix:
	@if [[ -z "${MY_TABLE_PREFIX}" ]] ; then echo 'Please set the environment variable MY_TABLE_PREFIX' && exit 1 ; fi

##@ Formatting and checks
.PHONY: format
format: ## Format the whole repo with isort and black
	isort --profile black . && black .
	# workaround for the build directory
	isort --profile black src/gbserver/build/*
	black src/gbserver/build/*

.PHONY: staticcheck
staticcheck: ## Run pylint and mypy on src/gbserver
	pylint src/gbserver/ || echo '\npylint failed but run the next check anyway\n'
	mypy --disable-error-code=import-untyped src/gbserver/

.PHONY: xcheck
xcheck: ## Run pylint and mypy on the Python files changed vs main
	./scripts/limited-typecheck.sh

.PHONY: xformat
xformat: ## Format the Python files changed vs main
	./scripts/limited-format.sh

# Kept for backwards compatibility (for a while, since 10/3/2025)
.PHONY: cicd-test
cicd-test: 
	$(MAKE) cicd-pr-test 

##@ Test suites
.PHONY: cicd-pr-test
cicd-pr-test: ## CI: build the IBM venv, then run test-pr
	$(MAKE) ibm-venv
	$(MAKE) test-pr 

.PHONY: quick-tests-setup
quick-tests-setup: ## Build the standalone venv for quick-tests
	$(MAKE) venv

# Setup does not setup slurm, so the skypilot/slurm/local tests are skipped
# GBTEST_MODE=mock defaults GBTEST_MOCK_HF=true (see test/libgbtest/mock_env.py), so
# HF is never touched — the action has no HF_TOKEN secret on PRs and we don't want
# CI flaking on HF rate limits. A test needing real HF opts in via @pytest.mark.live("hf").
.PHONY: quick-tests
quick-tests: ## Fast suite: mock mode, not ibm, not extended (narrow with PYTEST_TEST_TARGETS)
	export GB_ENVIRONMENT=STANDALONE &&			\
	$(MAKE) GBTEST_MODE=mock				\
		PYTEST_MARKERS="not ibm and not extended" 	\
		PYTEST_TEST_TARGETS="$(PYTEST_TEST_TARGETS)"	\
		.test

.PHONY: extended-tests-setup
# Brings up the local infrastructure the extended tests launch into: SLURM and the
# kind cluster for the skypilot/kubernetes tests (either one missing fails setup),
# plus a best-effort local PostgreSQL, NATS and RabbitMQ.
extended-tests-setup: ## Build the venv and start local SLURM, kind and (best effort) PostgreSQL, NATS, RabbitMQ
	$(MAKE) venv
	$(MAKE) slurm-setup
	$(MAKE) kube-setup
	@# Best-effort: without a container runtime/openssl or a free port, the
	@# tests needing that service skip instead of blocking every extended test.
	$(MAKE) postgres-setup || echo "WARNING: postgres-setup failed; the local-PostgreSQL storage tests will skip."
	$(MAKE) start-nats || echo "WARNING: start-nats failed; the NATS messaging tests will skip."
	$(MAKE) start-rabbitmq || echo "WARNING: start-rabbitmq failed; the RabbitMQ event-subscription tests will skip."

# Stops what extended-tests-setup started.
.PHONY: extended-tests-teardown
extended-tests-teardown: ## Stop what extended-tests-setup started
	@# "-": run every teardown even if one fails, so the postgres container and its
	@# password-bearing env file never outlive a failed slurm-teardown.
	-$(MAKE) slurm-teardown
	-$(MAKE) kube-teardown
	-$(MAKE) postgres-teardown
	-$(MAKE) stop-nats
	-$(MAKE) stop-rabbitmq

# For now we mock the HF calls since we can't provide the HF_TOKEN as a git secret on forked PRs.
# GBTEST_STANDALONE_ENVIRONMENT (which HF resource group a STANDALONE push targets)
# is defaulted to STAGING by test/conftest.py, so it covers every pytest entry
# point rather than just this target. No export is needed here; set it in the
# environment to override that default.
.PHONY: extended-tests
extended-tests: check-image-tag-not-dirty ## Full non-IBM suite in live mode, extended tests included
	export GB_ENVIRONMENT=STANDALONE &&			\
	$(MAKE) GBTEST_MODE=live				\
		PYTEST_MARKERS="not ibm" 			\
		PYTEST_TEST_TARGETS="$(PYTEST_TEST_TARGETS)"	\
		.test

.PHONY: test-pr
test-pr: check-image-tag-not-dirty .check-ibm-venv ## The PR CI selection (unit, e2e; not extended), live
	# NOTE: #92 switched this target to GBTEST_MODE=mock, then it went back to live
	# because the IBM tests it also ran needed an admin GitHub token and the
	# IBM-backed secret manager. Those tests are gone from this repo; moving test-pr
	# back to mock is separate, follow-up work. test/integration is not selected here:
	# quick-tests runs it on every PR (GitHub Actions). The IBM venv stays so that the
	# ibm_extra tests, which need kubernetes_asyncio from the ibm extra, run, not skip.
	$(MAKE) GBTEST_MODE=live				\
		PYTEST_MARKERS="$(PR_PYTEST_MARKERS)" 		\
		PYTEST_TEST_TARGETS="test/unit test/e2e"	\
		.test

.PHONY: cicd-merge-test
cicd-merge-test: ## CI: build the IBM venv, then run test-merge
	$(MAKE) ibm-venv
	$(MAKE) test-merge 

.PHONY: test-merge
test-merge: check-image-tag-not-dirty .check-ibm-venv ## The merge CI selection: test-pr plus the extended tests
	$(MAKE) GBTEST_MODE=live				\
		PYTEST_MARKERS="$(MERGE_PYTEST_MARKERS)" 	\
		PYTEST_TEST_TARGETS="test/unit test/e2e"	\
		.test

# HF_TOKEN is required for STANDALONE live runs. In mock mode HF is mocked by
# default (GBTEST_MODE=mock defaults GBTEST_MOCK_HF=true), so no token is needed
# unless that default is explicitly overridden with GBTEST_MOCK_HF=false; an
# explicit GBTEST_MOCK_HF=true also satisfies the check on its own.
.PHONY: check_hf_token
check_hf_token:
	@mock_hf=$$(echo "$(GBTEST_MOCK_HF)" | tr A-Z a-z);			\
	mode_mocks_hf=false;							\
	if [ "$(GBTEST_MODE)" = "mock" ] && [ "$$mock_hf" != "false" ];		\
	then									\
	    mode_mocks_hf=true;							\
	fi;									\
	if [ "$$GB_ENVIRONMENT" = "STANDALONE" ] && [ -z "$$HF_TOKEN" ]		\
	    && [ "$$mode_mocks_hf" != "true" ] && [ "$$mock_hf" != "true" ];	\
	then									\
	    echo "HF_TOKEN env var required in GB_ENVIRONMENT=STANDALONE live mode (use GBTEST_MODE=mock, or set GBTEST_MOCK_HF=true, to mock HF)";	\
	    exit 1;								\
	fi

# The main test implementation, called after VENVDIR has been established
# Inputs are
# 	GBTEST_MODE=[live,mock]
# 	PYTEST_MARKERS=  (use "not extended" to exclude the extended suite)
#	PYTEST_TEST_TARGETS=
.PHONY: .test
.test:	check_hf_token
	source $(VENVDIR)/bin/activate && \
		export GBTEST_MOCK_HF=${GBTEST_MOCK_HF} &&	\
		export GBTEST_MOCK_COS=${GBTEST_MOCK_COS} &&	\
		export GBTEST_MODE=${GBTEST_MODE} && \
		export GBSERVER_IMAGE_TAG=${IMAGE_TAG} && \
		export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=${SIDECAR_IMAGE_TAG} && \
		args=(--durations=20 $(PYTEST_COV) --junitxml=report.xml) && \
		args+=(--max-worker-restart=3 -n ${PYTEST_NUM_TEST_PROC} --dist=${PYTEST_DIST_MODE}) && \
		args+=(-rs $(PYTEST_CAPTURE)) && \
		args+=(-m '$(PYTEST_MARKERS)' --strict-markers -o log_cli_level=WARNING) && \
		pytest "$${args[@]}" $(PYTEST_TEST_TARGETS) && \
		$(COVERAGE_GATE)

.PHONY: py-test
py-test: ## Quick local pytest -s, not extended (ARGS=<paths and options>, default test/)
	# - Default (all tests): make py-test
	# - Specific test: make py-test ARGS=test/integration/standalone/api/test_artifacts.py
	# - Multiple args: make py-test ARGS="test/integration/standalone/api -k test_artifact_get"
	# $(MAKE) ibm-venv
	source $(VENVDIR)/bin/activate && \
		export GBSERVER_IMAGE_TAG=${IMAGE_TAG} && \
		export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=${SIDECAR_IMAGE_TAG} && \
		pytest -s -m "$(DEFAULT_PYTEST_MARKERS) and not extended" --strict-markers $(or $(ARGS),test)

# Add new g4os test files to this list
G4OS_TEST_FILES = \
	test/unit/api/test_auth.py \
	test/unit/builtins/steps/test_s3pull.py \
	test/unit/builtins/steps/test_s3push.py \
	test/unit/commands/test_standalone_command.py \
	test/unit/standalone/test_optional_imports.py \
	test/unit/standalone/test_optional_lakehouse.py \
	test/unit/standalone/test_regression_smoke.py \
	test/e2e/standalone/test_standalone_e2e.py \
	test/e2e/standalone/test_standalone_rest_api_e2e.py

.PHONY: test-g4os
test-g4os: ## The g4os-marked tests in G4OS_TEST_FILES
	pytest -m g4os $(G4OS_TEST_FILES)

.PHONY: cicd-skypilot-pr
cicd-skypilot-pr: test-g4os ## CI: the SkyPilot PR workflow's suite (test-g4os)

# --- Local infrastructure (SLURM + Kubernetes + S3) ---

##@ Local test infrastructure
.PHONY: slurm-setup
slurm-setup: ## Start the local Docker SLURM cluster for the skypilot/slurm tests
	source .venv/bin/activate;\
	bash scripts/slurm/setup-slurm.sh

.PHONY: slurm-teardown
slurm-teardown: ## Stop the local SLURM cluster
	source .venv/bin/activate;\
	bash scripts/slurm/teardown-slurm.sh

##@ Setup
# Render the templated environments (configurations/templates/environments/<name>/)
# from the developer's parameter files (ENV_PARAMS_DIR/<name>.yaml, one per template) into the
# home space, as space://home/environments/<name>. The BlueVela build tests and
# recipes run on these; they skip when theirs is missing. ENV_PARAMS_DIR is required (there is
# no default); keep it out of this repo, e.g. in a private repo. HF_ENTERPRISE_ORGS
# (space-separated) marks Hugging Face orgs as Enterprise in the home space only. See
# configurations/templates/environments/README.md.
.PHONY: templated-envs
templated-envs: ## Render the environment templates from ENV_PARAMS_DIR into your home space
	@if [ -z "$(ENV_PARAMS_DIR)" ]; then \
		echo "make templated-envs: set ENV_PARAMS_DIR to your parameter directory," \
			"e.g. make templated-envs ENV_PARAMS_DIR=<dir> (see" \
			"configurations/templates/environments/README.md)" >&2; \
		exit 2; \
	fi
	bash scripts/setup-templated-envs.sh --env-params-dir "$(ENV_PARAMS_DIR)" \
		$(foreach org,$(HF_ENTERPRISE_ORGS),--hf-enterprise-org $(org))

# Local TLS-enabled PostgreSQL for the standalone SQL storage tests
# (test/unit/storage/postgres). Setup writes the GBSERVER_SQL_* connection env to
# .cache/gbtest-postgres/postgres.env, which libgbtest/local_postgres.py loads in
# GB_ENVIRONMENT=STANDALONE test runs (extended-tests sets that).

##@ Local test infrastructure
.PHONY: postgres-setup
postgres-setup: ## Start a local TLS PostgreSQL for the SQL storage tests
	bash scripts/postgres/setup-postgres.sh

.PHONY: postgres-teardown
postgres-teardown: ## Stop the local PostgreSQL
	bash scripts/postgres/teardown-postgres.sh

# Local kind Kubernetes cluster (via `sky local up`) for the skypilot/kubernetes
# build tests, with the shared volume its env mounts. Installs kind (pinned, into
# the venv), socat and GNU netcat first if missing; needs docker and kubectl.
# Leaves the current kube context as it was; see the scripts.
.PHONY: kube-prereqs
kube-prereqs: ## Install kind, socat and GNU netcat if missing
	source .venv/bin/activate;\
	bash scripts/kube/install-prereqs.sh

.PHONY: kube-setup
kube-setup: kube-prereqs ## Start the local kind cluster for the skypilot/kubernetes tests
	source .venv/bin/activate;\
	bash scripts/kube/setup-kind.sh

.PHONY: kube-teardown
kube-teardown: ## Stop the local kind cluster
	source .venv/bin/activate;\
	bash scripts/kube/teardown-kind.sh

# Local S3-compatible store (SeaweedFS) for the SLURM demo's artifact push and the
# s3:// SLURM integration tests (test_skypilot_s3.py, via the s3-local assetstore).
# Local-only — keep out of CI setup targets (Docker Hub anonymous rate limit).
.PHONY: s3-setup
s3-setup: ## Start the local S3-compatible store (SeaweedFS) for the s3:// SLURM tests
	source .venv/bin/activate;\
	bash scripts/s3/setup-s3.sh

.PHONY: s3-teardown
s3-teardown: ## Stop the local S3 store
	source .venv/bin/activate;\
	bash scripts/s3/teardown-s3.sh

##@ Test suites
.PHONY: integration-test
integration-test: ## The skypilot_integration-marked tests
	source $(VENVDIR)/bin/activate && \
		pytest -s -m skypilot_integration --strict-markers test

##@ Local test infrastructure
.PHONY: demo-slurm
demo-slurm: ## Run the local SLURM demo (scripts/demo-slurm.sh)
	bash scripts/demo-slurm.sh

# --- Mock/Live test mode targets ---

##@ Test suites
.PHONY: test-mock
test-mock: ## All non-extended tests in mock mode
	source $(VENVDIR)/bin/activate && \
		GBTEST_MODE=mock pytest -s -m "$(DEFAULT_PYTEST_MARKERS) and not extended" --strict-markers test

.PHONY: test-live
test-live: ## test/unit in live mode, not extended
	source $(VENVDIR)/bin/activate && \
		GBTEST_MODE=live pytest -s -m "$(DEFAULT_PYTEST_MARKERS) and not extended" --strict-markers test/unit

.PHONY: test-live-storage
test-live-storage: ## All non-extended tests in mock mode with live storage
	source $(VENVDIR)/bin/activate && \
		GBTEST_MODE=mock GBTEST_LIVE_STORAGE=true pytest -s -m "$(DEFAULT_PYTEST_MARKERS) and not extended" --strict-markers test

# --- Open-source CI targets (no IBM credentials required) ---

.PHONY: test-standalone
test-standalone: ## Open-source CI: test/unit without IBM infra, NATS or Docker
	source $(VENVDIR)/bin/activate && pytest -s -m "$(STANDALONE_PYTEST_MARKERS)" --strict-markers test/unit

.PHONY: test-docker
test-docker: ## The docker_required tests, not extended
	source $(VENVDIR)/bin/activate && pytest -s test/ -m "docker_required and not extended"

.PHONY: test-all
test-all: ## Every test except the extended ones
	source $(VENVDIR)/bin/activate && pytest -s test/ -m "not extended"

##@ Formatting and checks
.PHONY: lint
lint: ## Check formatting and license headers, then pylint and mypy on src/
	source $(VENVDIR)/bin/activate && \
		isort --check . && \
		black --check . && \
		python scripts/check_license_headers.py && \
		pylint src/gbserver/ && \
		pylint src/gbcli/ && \
		pylint src/gbcommon/ && \
		mypy --disable-error-code=import-untyped src/gbserver/ && \
		mypy --disable-error-code=import-untyped src/gbcli/ && \
		mypy --disable-error-code=import-untyped src/gbcommon/

##@ Test suites
.PHONY: test-local-build
test-local-build: .check-test-env ## Run the local hello-world sample build (needs Lakehouse, oc login, GITHUB_TOKEN)
	cd samples/tests/local_hello_world_full/ && gbserver build run && cd -

.PHONY: test-remote-build
test-remote-build: .check-test-env ## Run the remote Vela sample build (needs Lakehouse, oc login, GITHUB_TOKEN)
	cd samples/tests/hello-gb-vela/ && gbserver build run && cd -

##@ Admin (lakehouse tables)
.PHONY: start-watching-builds
start-watching-builds: check-github-token check-table-prefix ## Run a build watcher on your prefixed tables (GITHUB_TOKEN, MY_TABLE_PREFIX)
	gbserver \
	--gb-admin-table-prefix ${MY_TABLE_PREFIX} \
	build-watch \
	--gh-token ${GITHUB_TOKEN} \
	--config samples/config/build-watcher-config.yaml

.PHONY: create-spaces
create-spaces: check-table-prefix ## Create the staging spaces in your prefixed tables (MY_TABLE_PREFIX)
	gbserver \
	--gb-admin-table-prefix "${MY_TABLE_PREFIX}" \
	create-spaces \
	--spaces-path samples/config/create-staging-spaces.yaml

.PHONY: delete-tables
delete-tables: check-table-prefix ## Delete your prefixed admin tables (MY_TABLE_PREFIX; spaces too with MY_DELETE_SPACES_TABLE)
	@echo "deleting tables with the prefix: ${MY_TABLE_PREFIX} in namespace granite_dot_build.admin"
	if [[ -n "${MY_DELETE_SPACES_TABLE}" ]] ; then dmf table delete -n granite_dot_build.admin -t ${MY_TABLE_PREFIX}gb_spaces ; fi
	dmf table delete -n granite_dot_build.admin -t ${MY_TABLE_PREFIX}gb_builds
	dmf table delete -n granite_dot_build.admin -t ${MY_TABLE_PREFIX}gb_targets
	dmf table delete -n granite_dot_build.admin -t ${MY_TABLE_PREFIX}gb_steps
	dmf table delete -n granite_dot_build.admin -t ${MY_TABLE_PREFIX}gb_artifacts


##@ Setup
clean:: ## Remove the venv and the build outputs (dist, build, egg-info)
	rm -rf $(VENVDIR) dist build 
	rm -rf src/*egg-info

.check-build-env:
	@if [ -z "$(SKIP_ARTIFACTORY_CHECK)" ]; then \
		if [ -z "$$ARTIFACTORY_USER" ] || [ -z "$$ARTIFACTORY_API_KEY" ]; then echo "You must set ARTIFACTORY_USER and ARTIFACTORY_API_KEY env vars"; exit 1 ; fi; \
		echo "Artifactory checks passed."; \
	fi

.check-test-env: .check-lakehouse-env .check-oc-login check-github-token

.check-lakehouse-env:
	@if [ -z "$(LAKEHOUSE_ENVIRONMENT)" ] || [ -z "$(LAKEHOUSE_TOKEN)" ]; then echo "You must set LAKEHOUSE_ENVIRONMENT and LAKEHOUSE_TOKEN env vars"; false ; fi
	@echo "Lakehouse checks passed."

.PHONE: .check-oc-login
.check-oc-login:
	@oc get pods > /dev/null 2>&1;	\
	if [ $$? -ne 0 ]; then		\
	    echo "You are not logged into OpenShift.  Use oc login command";\
	    exit 1;			\
	fi


YARN ?= yarn

##@ Frontend and Python packaging
.PHONY: clean-frontend
clean-frontend: ## Remove the built web dashboard
	rm -rf frontend/apps/standalone/out frontend/apps/standalone/.next src/gbserver/static/ui

.PHONY: build-frontend
build-frontend: ## Build the web dashboard into src/gbserver/static/ui
	cd frontend && $(YARN) install --frozen-lockfile && $(YARN) build
	mkdir -p src/gbserver/static/ui
	rsync -a --delete frontend/apps/standalone/out/ src/gbserver/static/ui/

.PHONY: build
build: $(VENVDIR) ## Build the Python distribution into dist/
	source $(VENVDIR)/bin/activate &&	\
	${PIP} install --upgrade build &&	\
	${PYTHON} -m build

.PHONY: publish 
publish:: .check-build-env ## Upload dist/ to IBM Artifactory (ARTIFACTORY_USER, ARTIFACTORY_API_KEY)
	source $(VENVDIR)/bin/activate;	\
	twine upload --verbose --non-interactive --skip-existing \
		--repository-url ${ARTIFACTORY_DESTINATION}	\
		-u ${ARTIFACTORY_USER} \
		-p ${ARTIFACTORY_API_KEY} \
		dist/*

##@ Images, release and deployment
# This publishes a bash image for use in build tests in CI/CD 
publish-test-images-icr: ## Push bash:latest to ICR for the CI/CD build tests
	$(DOCKER) pull bash:latest
	$(MAKE) DOCKER_IMAGE_NAME=bash DOCKER_IMAGE_VERSION=latest publish-icr

publish-icr: ## Tag and push DOCKER_IMAGE_NAME:DOCKER_IMAGE_VERSION to ICR
	#ibmcloud login -q -u "$(IBM_CLOUD_USER)" -apikey "$(IBM_CLOUD_API_KEY)" 
	$(MAKE) ibmcloud-cr-login
	#ibmcloud cr login --client $(DOCKER) 
	$(DOCKER) tag $(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_VERSION) us.icr.io/cil15-shared-registry/$(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_VERSION)
	$(DOCKER) push us.icr.io/cil15-shared-registry/$(DOCKER_IMAGE_NAME):$(DOCKER_IMAGE_VERSION)
	# ibmcloud cr image-list | grep $(DOCKER_IMAGE_NAME)

##@ Setup
# Stop any SkyPilot API server running from the venv we're about to rebuild.
# The server is a long-lived local process (started lazily by sky.* calls); it
# keeps the venv's site-packages on its sys.path. If the venv is deleted/rebuilt
# (especially with a different Python version) while the server runs, it keeps
# serving from a now-missing path and fails with
#   "FileNotFoundError: .../site-packages/sky/__init__.py".
# Run this BEFORE deleting the venv. Skipped when the venv (or its sky CLI) does
# not exist; a no-op when no server is running.
.PHONY: sky-api-stop
sky-api-stop: ## Stop a SkyPilot API server running from the venv (before rebuilding it)
	@if [ -f "$(VENVDIR)/bin/activate" ] && [ -x "$(VENVDIR)/bin/sky" ]; then	\
		echo "Stopping any SkyPilot API server running from $(VENVDIR)";	\
		source $(VENVDIR)/bin/activate && sky api stop >/dev/null 2>&1 || true;	\
	fi

# Two venv flavors, both built into the single $(VENVDIR) by the $(VENVDIR) rule
# below (building one replaces the other):
#   venv      $(VENV_INSTALL_TARGET) from PyPI only — no IBM Artifactory.
#             Runs gbserver/gbmcp and the non-ibm suites (quick/extended tests).
#   ibm-venv  $(IBM_VENV_INSTALL_TARGET) — adds the IBM-only deps (dmf-lib etc.)
#             from IBM Artifactory; needs ARTIFACTORY_USER / ARTIFACTORY_API_KEY.

# Both force (-B) a rebuild through the $(VENVDIR) rule, which owns the cleanup
# (sky-api-stop + rm) and, for ibm-venv, checks the Artifactory credentials before
# deleting the existing venv.
.PHONY: venv
venv: ## (Re)build .venv with the standalone extras, from PyPI only
	$(MAKE) -B VENV_USE_ARTIFACTORY= $(VENVDIR)

.PHONY: ibm-venv
ibm-venv: ## (Re)build .venv with all extras, incl. IBM Artifactory deps (ARTIFACTORY_* creds)
	$(MAKE) -B VENV_INSTALL_TARGET='$(IBM_VENV_INSTALL_TARGET)' VENV_USE_ARTIFACTORY=1 $(VENVDIR)

# Fails if $(VENVDIR) was built as a non-IBM flavor. Guards the targets that run
# the ibm-marked tests, which otherwise fail or skip far from the cause (missing
# dmf-lib / kubernetes_asyncio) when run in a standalone venv. A venv built before
# the flavor file existed has none; it only gets a warning, so it keeps working.
.PHONY: .check-ibm-venv
.check-ibm-venv:
	@if [ ! -f $(VENV_FLAVOR_FILE) ]; then						\
		echo "WARNING: $(VENV_FLAVOR_FILE) not found, assuming an IBM venv; run 'make ibm-venv' if ibm tests fail" >&2; \
	elif ! grep -qx ibm $(VENV_FLAVOR_FILE); then					\
		echo "IBM venv required (found: $$(cat $(VENV_FLAVOR_FILE))); run 'make ibm-venv'" >&2; exit 1; \
	fi

# Deprecated aliases for the targets above; to be removed in a follow-up commit.
.PHONY: standalone-venv dev-venv cicd-venv demo-venv g4os-skypilot-venv
dev-venv cicd-venv: ibm-venv
standalone-venv demo-venv g4os-skypilot-venv: venv

# Builds $(VENVDIR) from VENV_INSTALL_TARGET (pip extras) and records its flavor.
# VENV_USE_ARTIFACTORY=1 checks for and configures the IBM Artifactory index
# (needed by the [ibm] extras).
# The install steps are chained with && so any failure fails the target (pip runs
# with PIP_USER unset; see PIP). The final check catches an install that quietly
# left no gbserver.
$(VENVDIR): pyproject.toml
	$(if $(VENV_USE_ARTIFACTORY),$(MAKE) .check-build-env)
	$(MAKE) sky-api-stop
	rm -rf $(VENVDIR)
	$(PYTHON) -m venv $(VENVDIR)
	echo '[global]' > $(VENVDIR)/pip.conf
	@if [ -n "$(VENV_USE_ARTIFACTORY)" ]; then \
		echo "extra-index-url = https://$$ARTIFACTORY_USER:$$ARTIFACTORY_API_KEY@na.artifactory.swg-devops.com/artifactory/api/pypi/res-data-model-factory-team-pypi-local/simple" >> $(VENVDIR)/pip.conf; : hashicorpignore;\
	fi
	source $(VENVDIR)/bin/activate &&			\
	${PIP} install --upgrade pip &&		\
	${PIP} install -e '$(VENV_INSTALL_TARGET)'
	@test -x $(VENVDIR)/bin/gbserver ||					\
		{ echo "venv install failed: $(VENVDIR)/bin/gbserver missing" >&2; exit 1; }
	echo '$(if $(VENV_USE_ARTIFACTORY),ibm,standalone)' > $(VENV_FLAVOR_FILE)

gbcli: ## Install gbcli into the venv from its git repo
	source $(VENVDIR)/bin/activate &&	\
	${PIP} install "gbcli @ git+ssh://git@${GB_GH_DOMAIN}/granite-dot-build/gbcli.git"

##@ Images, release and deployment
.PHONY: image
image: .check-build-env check-git-status-clean ## Build the gbserver image (clean git tree, ARTIFACTORY_* creds)
	@echo "Using ${DOCKER} to build the image"
	${DOCKER} build . \
	-t ${IMAGE_NAME_AND_TAG} \
	--build-arg GBSERVER_GIT_COMMIT=${GIT_COMMIT} \
	--build-arg GBSERVER_IMAGE_TAG=${IMAGE_TAG} \
	--build-arg GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=${SIDECAR_IMAGE_TAG} \
	--build-arg ARTIFACTORY_USER=${ARTIFACTORY_USER} \
	--build-arg ARTIFACTORY_API_KEY=${ARTIFACTORY_API_KEY} ${EXTRA_BUILD_PARAM}
    

.PHONY: imagex
imagex: .check-build-env check-git-status-clean ## Build the gbserver image for linux/x86_64 (e.g. on Apple silicon)
	# Cross-platform build. Allow a build on e.g. Mac M1/M2/M3 for the RIS3 cluster
	@echo "Using ${DOCKER} to build the cross-platform image"
	${DOCKER} buildx build . \
	-t ${IMAGE_NAME_AND_TAG} \
	--build-arg GBSERVER_GIT_COMMIT=${GIT_COMMIT} \
	--build-arg GBSERVER_IMAGE_TAG=${IMAGE_TAG} \
	--build-arg GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=${SIDECAR_IMAGE_TAG} \
	--build-arg ARTIFACTORY_USER=${ARTIFACTORY_USER} \
	--build-arg ARTIFACTORY_API_KEY=${ARTIFACTORY_API_KEY} \
	--platform linux/x86_64 \
	--load

# This is the SPS entry point for dev
.PHONY: imagepush-dev
imagepush-dev: gbserver-imagepush-dev sidecar-imagepush-dev ## Build and push the gbserver and sidecar images to the dev registry
# This is the SPS entry point for staging (default)
.PHONY: imagepush-staging
imagepush-staging: gbserver-imagepush-staging sidecar-imagepush-staging ## Build and push the gbserver and sidecar images to the staging registry
# This is the SPS entry point for prod
.PHONY: imagepush-prod
imagepush-prod: gbserver-imagepush-prod sidecar-imagepush-prod ## Build and push the gbserver and sidecar images to the prod registry

gbserver-imagepush-dev: imagex check-container-registry-login ## Build and push only the gbserver image to dev
	@echo "Tagging the dev image: ${IMAGE_NAME_AND_TAG} ${DEV_IMAGE}"
	${DOCKER} tag ${IMAGE_NAME_AND_TAG} ${DEV_IMAGE}
	@echo "Pushing the dev image ${DEV_IMAGE}"
	${DOCKER} push ${DEV_IMAGE}

gbserver-imagepush-staging: imagex check-container-registry-login ## Build and push only the gbserver image to staging
	@echo "Tagging the staging image: ${IMAGE_NAME_AND_TAG} ${STAGING_IMAGE}"
	${DOCKER} tag ${IMAGE_NAME_AND_TAG} ${STAGING_IMAGE}
	@echo "Pushing the staging image ${STAGING_IMAGE}"
	${DOCKER} push ${STAGING_IMAGE}

gbserver-imagepush-prod: imagex check-container-registry-login ## Build and push only the gbserver image to prod
	@echo "Tagging the prod image: ${IMAGE_NAME_AND_TAG} ${PROD_IMAGE}"
	${DOCKER} tag ${IMAGE_NAME_AND_TAG} ${PROD_IMAGE}
	@echo "Pushing the prod image ${PROD_IMAGE}"
	${DOCKER} push ${PROD_IMAGE}
	@echo "Tagging the prod image as latest: ${IMAGE_NAME_AND_TAG} ${PROD_IMAGE_TAG_LATEST}"
	${DOCKER} tag ${IMAGE_NAME_AND_TAG} ${PROD_IMAGE_TAG_LATEST}
	# TODO: should we push the untagged image as latest?
	# @echo "Pushing the prod image as latest ${PROD_IMAGE_TAG_LATEST}"
	# ${DOCKER} push ${PROD_IMAGE_TAG_LATEST}

.PHONY: sidecar-image
sidecar-image: check-git-status-clean ## Build the sidecar monitoring image
	@echo "Using ${DOCKER} to build the sidecar image: ${SIDECAR_IMAGE_NAME_AND_TAG}"
	${DOCKER} buildx build . \
	-f Dockerfile.monitoring \
	-t ${SIDECAR_IMAGE_NAME_AND_TAG} \
	--build-arg GBSERVER_GIT_COMMIT=${GIT_COMMIT} \
	--build-arg GBSERVER_IMAGE_TAG=${IMAGE_TAG} \
	--platform linux/x86_64 \
	--load

# Deprecated
.PHONY: ibmcloud-cr-login
ibmcloud-cr-login:
	ibmcloud login -q -u "${IBM_CLOUD_USER}" -apikey "${IBM_CLOUD_API_KEY}"
	ibmcloud cr region-set us-south
	ibmcloud cr login --client ${DOCKER}

.PHONY: sidecar-imagepush-dev
sidecar-imagepush-dev: sidecar-image check-container-registry-login ## Build and push only the sidecar image to dev
	@echo "Tagging the dev sidecar image: ${SIDECAR_IMAGE_NAME_AND_TAG} ${DEV_SIDECAR_IMAGE}"
	${DOCKER} tag ${SIDECAR_IMAGE_NAME_AND_TAG} ${DEV_SIDECAR_IMAGE}
	@echo "Pushing the dev sidecar image ${DEV_SIDECAR_IMAGE}"
	${DOCKER} push ${DEV_SIDECAR_IMAGE}

.PHONY: sidecar-imagepush-staging
sidecar-imagepush-staging: sidecar-image check-container-registry-login ## Build and push only the sidecar image to staging
	@echo "Tagging the staging sidecar image: ${SIDECAR_IMAGE_NAME_AND_TAG} ${STAGING_SIDECAR_IMAGE}"
	${DOCKER} tag ${SIDECAR_IMAGE_NAME_AND_TAG} ${STAGING_SIDECAR_IMAGE}
	@echo "Pushing the staging sidecar image ${STAGING_SIDECAR_IMAGE}"
	${DOCKER} push ${STAGING_SIDECAR_IMAGE}

.PHONY: sidecar-imagepush-prod
sidecar-imagepush-prod: sidecar-image check-container-registry-login ## Build and push only the sidecar image to prod
	@echo "Tagging the prod sidecar image: ${SIDECAR_IMAGE_NAME_AND_TAG} ${PROD_SIDECAR_IMAGE}"
	${DOCKER} tag ${SIDECAR_IMAGE_NAME_AND_TAG} ${PROD_SIDECAR_IMAGE}
	@echo "Pushing the prod sidecar image ${PROD_SIDECAR_IMAGE}"
	${DOCKER} push ${PROD_SIDECAR_IMAGE}

.PHONY: update-deployment-vpc
update-deployment-vpc: ## helm upgrade the llm-build-<GB_ENVIRONMENT_LOWER> deployment (asks first)
	@cat k8s/chart/values-${GB_ENVIRONMENT_LOWER}.yaml | sed "s/gbserver:latest/gbserver:commit-${GIT_COMMIT}/"
	@echo
	@echo '-------------------'
	$(eval VPC_K8S_NAMESPACE := llm-build-${GB_ENVIRONMENT_LOWER})
	@echo "Deploying to ${VPC_K8S_NAMESPACE}!"
	@echo 'We will replace the current deployments with the above helm values. Please check and confirm:'
	@$(MAKE) ask-user-to-confirm
	oc project ${VPC_K8S_NAMESPACE}
	$(eval VPC_K8S_NAMESPACE := llm-build-${GB_ENVIRONMENT_LOWER})
	$(eval LLMB_RELEASE_NAME := ${GB_ENVIRONMENT_LOWER})
	cd k8s/chart && cat values-${GB_ENVIRONMENT_LOWER}.yaml | sed "s/gbserver:latest/gbserver:commit-${GIT_COMMIT}/" | helm upgrade --namespace ${VPC_K8S_NAMESPACE} --values values.yaml --values - ${LLMB_RELEASE_NAME} .

.PHONY: create-release-branch
create-release-branch: ## Create a release branch to PR into main
	@echo Creating a release branch to be PRd into main
	scripts/create-release-branch.sh
	@echo After merging the PR to main, please use scripts/tag-main.sh to tag the release.


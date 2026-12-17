# Copyright Granite.Build Authors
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
# openinstruct-rl image: upstream allenai/open-instruct at a pinned release, its
# locked training stack INCLUDING vLLM (grpo_fast generates with it), and this
# step's src/ scripts. The rm-server and code-server steps (steps/serve/) run
# from it too.
#
# SECURITY TRADE-OFF (documented exception to the UBI-minimal base rule):
# SkyPilot bootstraps itself by running apt-get INSIDE the container, so a UBI/RPM
# base fails provisioning. The base is therefore NVIDIA's official CUDA devel image
# on Ubuntu (devel: DeepSpeed JIT-compiles its ops), from nvcr.io (no Docker Hub
# rate limits), pinned by digest. Mitigations: digest pins for every base and a
# vulnerability scan before `make publish-image`. The container runs as root,
# like the other step images, because SkyPilot's docker runtime requires it (see
# the end of this file and README.md).
#
# uv and Syft are bind-mounted into the steps that run them, so neither is in the
# image (uv's binary bundles crates whose license notices it does not carry, and
# nothing in the image runs it; whoever needs uv in a container installs it).
FROM ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff AS uv
FROM ghcr.io/anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a AS syft

FROM nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04@sha256:a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97

# v0.3.0, the openinstruct-sft image's pin. Bump with the Makefile's IMAGE_VERSION
# prefix (and both steps together, so their patches stay in step).
ARG OPEN_INSTRUCT_REPO=https://github.com/allenai/open-instruct.git
ARG OPEN_INSTRUCT_COMMIT=26de99604002d6a7b25a2c5f2ee880e388a21dca

ARG DEBIAN_FRONTEND=noninteractive
# The Nsight Compute profiler (from the CUDA devel base) is not used at runtime and
# bundles a Go binary with CRITICAL CVEs, so it is purged. libxcb1: vLLM imports cv2,
# and opencv-python-headless 4.13.0.90 links libxcb.so.1 (the one library its wheel
# does not bundle). A failed cv2 import also leaves site-packages/cv2 on sys.path,
# where its typing package shadows the stdlib's in vLLM's spawned engine process.
RUN apt-get update \
 && apt-get upgrade -y \
 && apt-get install -y --no-install-recommends git ca-certificates curl sudo libxcb1 \
 && apt-get purge -y cuda-nsight-compute-12-8 nsight-compute-2025.1.1 \
 && rm -rf /var/lib/apt/lists/*

# Managed Python (open-instruct pins python-preference = only-managed) goes under
# /opt, not root's home: the venv's interpreter is a symlink into it, and the job
# runs as root (SkyPilot docker) or as the submitting user (Pyxis on SLURM).
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=0 \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_OPEN_INSTRUCT=0.3.0

WORKDIR /opt/open-instruct
# Fetch exactly the pinned commit, then install the LOCKED environment. The
# default groups are kept: open_instruct.utils imports `beaker` unconditionally
# and beaker-py lives in the `dev` group at this release.
RUN git init -q . \
 && git remote add origin "${OPEN_INSTRUCT_REPO}" \
 && git fetch -q --depth 1 origin "${OPEN_INSTRUCT_COMMIT}" \
 && git checkout -q FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${OPEN_INSTRUCT_COMMIT}" \
 && rm -rf .git

# Upstream's parser leaves argparse's allow_abbrev on, so a build's
# `args: {learning_rat: ...}` would silently set learning_rate; the first patch
# turns prefix matching off. The second adds the reward-model verifiers
# (general_rm, general_identity_rm) that score replies with the rm-server step's
# model. The third lets --chat_template_name name a template file (the
# openinstruct-sft step's patch, byte for byte). The fourth makes the code verifier
# send the code-server step's bearer token. Each patch fails the build if its
# upstream anchor ever changes. See README.md, "Patches".
COPY patches/grpo_no_abbrev.py /tmp/grpo_no_abbrev.py
COPY patches/rm_reward.py /tmp/rm_reward.py
COPY patches/chat_template_file.py /tmp/chat_template_file.py
COPY patches/code_auth.py /tmp/code_auth.py
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH && uv run --no-project --python 3.12 python /tmp/grpo_no_abbrev.py open_instruct/grpo_fast.py \
 && uv run --no-project --python 3.12 python /tmp/rm_reward.py open_instruct/ground_truth_utils.py \
 && uv run --no-project --python 3.12 python /tmp/chat_template_file.py open_instruct/dataset_transformation.py \
 && uv run --no-project --python 3.12 python /tmp/code_auth.py open_instruct/ground_truth_utils.py \
 && rm /tmp/grpo_no_abbrev.py /tmp/rm_reward.py /tmp/chat_template_file.py /tmp/code_auth.py

# Security patches on top of the frozen lock: the openinstruct-sft image's pins
# (see README.md "Scanning"), listed with their reasons in
# requirements-overrides.in and installed from requirements-overrides.txt, which
# `make overrides` compiles from it: every package that then differs from the
# lock (the pins and what they need), each pinned and hashed. So the install is
# --require-hashes, and --no-deps: no resolver runs here, and nothing outside the
# lock goes in unhashed. vllm STAYS: grpo_fast generates with it in-process. vllm 0.19.1 is
# the lock's; every fixed vllm needs torch 2.11, which would replace the locked
# torch 2.10 + flash-attn training stack. Its one CRITICAL advisory is in vLLM's
# OpenAI-compatible API server, which nothing in this image starts; it is accepted
# in scan-ignore, scoped to that package and dated.
# wandb is upgraded past upstream's ==0.23.1 pin for its bundled wandb-core Go
# binary, and that binary is then deleted: every wandb release up to 0.31.3 links
# a Go stdlib and golang.org/x/net with fixable advisories (CVE-2026-97044 and
# others; see README.md "Scanning"), and nothing here runs it. wandb starts
# wandb-core only from wandb.init/login in a tracking mode; grpo_fast calls them
# only under --with_tracking, which the step sets false and refuses in args, and
# the step exports WANDB_MODE=disabled, whose no-op run needs no binary. An
# accidental start fails loudly (WandbCoreNotAvailableError). aiohttp 3.13.4 fixed
# GHSA-63hf-3vf5-4wqf (the pin is 3.14.4 now). Ray's runtime-env agent puts its
# thirdparty_files (aiohttp 3.13.2 and its yarl, multidict, ... ) first on sys.path;
# all of it is deleted, so the agent imports the venv's aiohttp stack, which the
# overrides keep consistent. Deleting only aiohttp left yarl 1.22.0 in front of
# aiohttp 3.14.4, and the raylet died at start. No clearml (the openinstruct-sft
# image installs it): this step runs without experiment tracking.
COPY requirements-overrides.txt /tmp/requirements-overrides.txt
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH && uv sync --frozen \
 && uv pip install --python .venv/bin/python --no-deps --require-hashes \
      -r /tmp/requirements-overrides.txt \
 && rm /tmp/requirements-overrides.txt \
 && rm -rf .venv/lib/python3.12/site-packages/ray/_private/runtime_env/agent/thirdparty_files/* \
 && rm .venv/lib/python3.12/site-packages/wandb/bin/wandb-core \
 && chmod -R a+rX /opt/open-instruct /opt/uv-python

# NLTK data for upstream's IFEval verifier (ifeval rows): word_tokenize needs
# punkt_tab, count_sentences loads punkt, and the keyword helpers read the words
# corpus. Upstream's Dockerfile fetches the same three with `nltk.downloader`; here
# they come from a fixed nltk_data commit, each checked against its sha256, into
# the venv's nltk_data (on NLTK's search path, so no NLTK_DATA is needed).
ARG NLTK_DATA_COMMIT=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
RUN set -e; d=/opt/open-instruct/.venv/nltk_data; mkdir -p "$d/tokenizers" "$d/corpora"; \
    for spec in \
      "tokenizers/punkt 51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec" \
      "tokenizers/punkt_tab e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106" \
      "corpora/words 54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015"; do \
      set -- $spec; z="/tmp/$(basename "$1").zip"; \
      curl -fsSL -o "$z" "https://raw.githubusercontent.com/nltk/nltk_data/${NLTK_DATA_COMMIT}/packages/$1.zip"; \
      echo "$2  $z" | sha256sum -c -; \
      /opt/open-instruct/.venv/bin/python -m zipfile -e "$z" "$d/$(dirname "$1")"; \
      rm "$z"; \
    done; \
    chmod -R a+rX "$d"

# The step's scripts, and the rm-server's app. step.yaml's setup:/run: call them
# at /opt/openinstruct-rl/ (the rm-server and code-server steps too).
COPY src/ /opt/openinstruct-rl/

# Readable by any uid (Pyxis runs as the job user); writable by nobody but root.
# The venv and managed Python were made readable in the install layer above, so
# this touches only the small scripts dir (no copy-up of the large venv layer).
RUN chmod -R a+rX /opt/openinstruct-rl

# OPEN_INSTRUCT_COMMIT, not GIT_COMMIT: open-instruct's wandb tagging calls the
# GitHub search API when GIT_COMMIT is set. The venv first on PATH also provides
# the `hf` CLI the aws environment's inline hf download uses.
ENV OPEN_INSTRUCT_HOME=/opt/open-instruct \
    OPEN_INSTRUCT_COMMIT=${OPEN_INSTRUCT_COMMIT} \
    PATH=/opt/open-instruct/.venv/bin:${PATH}

# /licenses: the project LICENSE, a NOTICE, the third-party license list and the
# extra notices, from a scan of the finished image
# (steps/scripts/image-support). Last, so the scan sees everything installed.
RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
    --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
    sh /tmp/gb-image-support/finalize-image.sh steps/train/openinstruct-rl python-tools python-wheels tokenizers python-build-standalone cuda
LABEL org.opencontainers.image.licenses="Apache-2.0"

# Runs as root, like the repo's other step images. SkyPilot's docker runtime sets
# the container up as root and saves root's environment (HOME=/root) to
# /etc/profile.d, so a non-root default USER gets HOME=/root on login and
# provisioning fails ("mkdir: cannot create directory '/root'"). See README.md,
# "Security trade-off". Pyxis on SLURM still runs the container as the job user.
WORKDIR /root

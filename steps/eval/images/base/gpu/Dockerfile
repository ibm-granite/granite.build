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
# Shared GPU base image for the granite-evals family images (images/base/README.md).
#
# Every family image used to install the same shared stack -- the core's
# dependencies (src/core) plus vLLM and its torch stack -- in the same `uv sync`
# layer as its own packages, so every family rebuild reinstalled ~9 GB. The shared
# lock resolves the core set identically in every family
# (test/unit/asset/test_eval_base_shared_set.py keeps that measured), so this
# base carries it once, and the family images build FROM it (their Dockerfiles
# take it as the ARG EVAL_BASE and may only add on top).
#
# vLLM gets a virtualenv of its OWN (/opt/vllm/.venv), and the harness venv
# never contains it: vLLM >= 0.32 cannot share an environment with the eval
# harnesses -- it requires mcp>=2.2.0 and filelock>=3.20.3, while nemo-skills
# 0.7.0 (the bird, ifbench and nemoskills families) requires mcp<2.0 and
# bfcl-eval pins filelock==3.20.0 -- and granite-evals runs it as a separate
# process anyway (src/core/granite_evals/serving.py, `vllm serve ...`). So the
# core has no vLLM extra any more: the harness venv is synced with the core's
# dependencies plus its `torch-stack` extra, which pins torch, transformers and
# tokenizers at exactly the vLLM venv's versions (images/base/vllm's lock, at
# the distill GPU image's, steps/train/distill/images/gpu), so the multi-GB
# stack is hardlinked between the two venvs, not stored twice.
#
# The family Dockerfiles build FROM this base and refuse one whose lock label
# (below) differs from their own tree's files. Build context is steps/eval/
# (see the Makefile):
#   podman build --platform linux/amd64 -f images/base/gpu/Dockerfile . -t <registry>/steps/eval/images/base/gpu:<tag>
#
# System packages are installed in a throwaway stage and shipped as ONE plain layer.
# Installing them on top of the base image in place would replace files the base ships
# (e.g. the /etc/alternatives awk links), leaving overlay whiteouts. An unprivileged
# unsquashfs (Pyxis) cannot create those, so the container would not start on SLURM.
# Tag AND digest: the tag says which Python and Debian release, the digest makes a
# rebuild start from the base the published image was built on (Python 3.12.16 on
# bookworm, resolved 2026-11-24). Bump both together.
FROM python:3.12-slim-bookworm@sha256:b1233897230b2046795042a642dc2a1849774c60469bb57d1a90622b501443a0 AS sysdeps

# enroot comes from GitHub releases, not a Debian mirror, so its .deb is
# checksum-pinned before apt touches it. The version and BOTH sha256s come
# from the same release (v4.2.1's assets, per GitHub's release API) and must
# change together.
ARG ENROOT_VERSION=4.2.1
ARG ENROOT_SHA256_AMD64=5955c51e88df0c5ed538d87abb5264609d4bad55fa8570745ed5d4ec66c8ab91
ARG ENROOT_SHA256_ARM64=267018b335815a6b32a562915de1f3fad579f7c9d6748e98c62e7369b40be421

# The arm64 branch of the case below is unreachable today: the vLLM env's lock
# (images/base/vllm) resolves for x86_64 only (its pyproject.toml's
# `environments`), so a build for aarch64 would fail at this Dockerfile's later
# `uv sync --locked` before anything downstream. The branch is kept for when the
# vLLM env gains aarch64 coverage (the enroot .deb itself exists for arm64).
# gcc, g++ and libc6-dev are run-time packages here, not build tools: when the model is
# served, Triton (vLLM's kernels) compiles its launchers with the system C compiler and
# torch.compile's Inductor any host-side code with the C++ one. libc6-dev brings the
# kernel headers (linux-libc-dev) with it; the security upgrade below keeps them
# current. The rest of build-essential (make, dpkg-dev, perl) is left out: no build
# step compiles anything, as every sdist the image installs is pure Python.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates curl git jq gawk parallel pigz squashfs-tools zstd \
        libcap2-bin procps gcc g++ libc6-dev \
    && arch=$(dpkg --print-architecture) \
    && case "$arch" in \
           amd64) enroot_sha="${ENROOT_SHA256_AMD64}" ;; \
           arm64) enroot_sha="${ENROOT_SHA256_ARM64}" ;; \
           *) echo "no enroot ${ENROOT_VERSION} .deb for architecture $arch" >&2; exit 1 ;; \
       esac \
    && curl -fsSLO "https://github.com/NVIDIA/enroot/releases/download/v${ENROOT_VERSION}/enroot_${ENROOT_VERSION}-1_${arch}.deb" \
    && echo "${enroot_sha}  enroot_${ENROOT_VERSION}-1_${arch}.deb" | sha256sum -c - \
    && apt-get install -y --no-install-recommends ./enroot_${ENROOT_VERSION}-1_${arch}.deb \
    && rm -f ./enroot_*.deb && rm -rf /var/lib/apt/lists/*

# Security updates from Debian's security archive: the base is a snapshot, and its
# packages fall behind the archive's fixes. The upgrade reads a sources list naming
# bookworm-security only, so neither a point release (bookworm, bookworm-updates) nor a
# vendor repository moves any other package: those keep the versions installed above.
# Not reproducible from the commit alone: a later rebuild picks up newer security
# packages, so the published, trivy-scanned digest is the record of what shipped.
# pip is removed from the base interpreter: nothing in the image runs it (uv installs
# every environment), and its vendored copies carry advisories of their own.
RUN mkdir /tmp/apt-security \
    && printf '%s\n' 'Types: deb' 'URIs: http://deb.debian.org/debian-security' \
        'Suites: bookworm-security' 'Components: main' \
        'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
        > /tmp/apt-security/security.sources \
    && apt-get update -o Dir::Etc::SourceList=/dev/null -o Dir::Etc::SourceParts=/tmp/apt-security \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
        -o Dir::Etc::SourceList=/dev/null -o Dir::Etc::SourceParts=/tmp/apt-security \
        -o Dpkg::Options::=--force-confold \
    && rm -rf /tmp/apt-security /var/lib/apt/lists/* \
    && python3 -m pip uninstall -y --root-user-action=ignore pip

# uv and Syft are bind-mounted into the steps that run them, so neither is in the
# image (uv's binary bundles crates whose license notices it does not carry, and
# nothing in the image runs it; whoever needs uv in a container installs it).
FROM ghcr.io/astral-sh/uv:0.12.20@sha256:100047e74f30778ab704942321a09750d6158739573ff58bf3924085cc6cd2d8 AS uv
FROM ghcr.io/anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a AS syft

FROM scratch
COPY --from=sysdeps / /
# What the python base image would have set.
ENV PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
    LANG=C.UTF-8

ENV EVALS_HOME=/opt/granite-evals
WORKDIR ${EVALS_HOME}
# UV_NO_CACHE: keep uv's download cache, a second unpacked copy of every package the
# image installs, out of the layers.
ENV UV_PROJECT_ENVIRONMENT=${EVALS_HOME}/.venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=${EVALS_HOME}/.venv \
    PATH=${EVALS_HOME}/.venv/bin:$PATH

# The sha256 over the four lock files the two venvs below are resolved from --
# src/core/pyproject.toml, src/core/uv.lock, images/base/vllm/pyproject.toml,
# images/base/vllm/uv.lock, concatenated in that order (the Makefile computes
# it and passes it as this build arg; the CPU base's label of the same name
# covers the two src/core files only -- images/base/README.md says which files
# each label hashes). A family build will refuse a base whose label differs
# from its own tree's files, so a base resolved from a different lock cannot
# be mistaken for this one's. The vLLM version label records the vLLM env's
# vllm pin (kept equal to it by test/unit/asset/test_eval_base_shared_set.py).
ARG EVAL_LOCK_SHA256
LABEL org.granitebuild.eval-lock-sha256=${EVAL_LOCK_SHA256} \
      org.granitebuild.vllm-version=0.33.0

# The lock pairs the two venvs are resolved from. --chmod: the build host's
# checkout may be unreadable to other users, which COPY would preserve.
COPY --chmod=755 images/base/vllm/pyproject.toml images/base/vllm/uv.lock /opt/vllm/
COPY --chmod=755 src/core/pyproject.toml src/core/uv.lock ./

# ONE RUN, ONE shared uv cache, ONE layer:
#   a. the vLLM env at /opt/vllm/.venv, synced from images/base/vllm's lock
#      (vLLM and the torch stack it forces). UV_PROJECT_ENVIRONMENT points
#      that one command at /opt/vllm/.venv; every other command in this RUN
#      keeps the ENV block's harness venv.
#   b. the harness env at ${EVALS_HOME}/.venv: the core's dependencies plus
#      its `torch-stack` extra (`uv sync --locked --extra torch-stack`, no
#      project code -- each family image adds its own and its family extra).
#   c. the cache removed.
#
# UV_CACHE_DIR / UV_LINK_MODE / UV_NO_CACHE override the ENV block for this
# RUN only: the two venvs share one download cache, and a package both install
# at the same version is HARDLINKED into each venv from the same cache entry
# (same wheel, same cache, one inode). Hardlinks inside one layer are stored
# once: the layer tar writes the file's content for the first link and link
# entries for the rest. The torch stack is installed in BOTH venvs at the same
# versions (the core's torch-stack extra pins the vLLM lock's), so its multi-GB
# is paid for once. That is also why this must be one RUN (a second layer would
# store its own copy) and why the cache is removed in the SAME one: a later
# layer's removal would leave the cached copies in this one.
#
# test -n: a build without the lock-hash build arg (a lock file missing on the
# build host makes the Makefile's hash come out empty) must fail here, not
# label the image with an empty hash.
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH && test -n "$EVAL_LOCK_SHA256" \
    && export UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=hardlink UV_NO_CACHE=0 \
    && (cd /opt/vllm && UV_PROJECT_ENVIRONMENT=/opt/vllm/.venv \
        uv sync --locked --no-dev --no-install-project) \
    && uv sync --locked --no-install-project --no-dev --extra torch-stack \
    && rm -rf /tmp/uv-cache

# The vLLM binary the eval steps serve with. Deliberately NOT on PATH -- not
# even after the harness venv -- so the harness venv can never import vLLM
# (the mcp / filelock conflicts above): serving.py starts it as a separate
# process, through this absolute path (GRANITE_EVALS_VLLM).
ENV GRANITE_EVALS_VLLM=/opt/vllm/.venv/bin/vllm

# /licenses: the project LICENSE, a NOTICE, the third-party license list and the
# extra notices, from a scan of the finished image
# (steps/scripts/image-support). Last, so the scan sees everything installed.
# An image built FROM this base rewrites /licenses for the whole image in its own
# last step (overwriting these files in place, so no whiteouts).
RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
    --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
    sh /tmp/gb-image-support/finalize-image.sh steps/eval/images/base/gpu python-official-image python-tools python-wheels tokenizers
LABEL org.opencontainers.image.licenses="Apache-2.0"

# No GRANITE_EVALS_SANDBOX and no HF_HOME: those stay per family. The base is
# built on, never run, and carries no granite-evals entry point, so no CMD
# either.
ENTRYPOINT []

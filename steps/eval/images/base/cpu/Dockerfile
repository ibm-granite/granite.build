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
# Shared CPU base image for the granite-evals family images (images/base/README.md).
#
# Every family image used to install the shared stack -- the core's
# dependencies (src/core) -- in the same `uv sync` layer as its own packages,
# so every family rebuild reinstalled it. The shared lock resolves that set
# identically in every CPU family (test/unit/asset/
# test_eval_base_shared_set.py keeps that measured), so this base carries it
# once, and the CPU family images build FROM it (their Dockerfiles take it as
# the ARG EVAL_BASE and may only add on top). As the CPU family images only
# grade (no model served), the base carries no torch stack and no vLLM env:
# the harness venv holds the core's dependencies alone.
#
# The family Dockerfiles build FROM this base and refuse one whose lock label
# (below) differs from their own tree's files. Build context is steps/eval/
# (see the Makefile):
#   podman build --platform linux/amd64 -f images/base/cpu/Dockerfile . -t <registry>/steps/eval/images/base/cpu:<tag>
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

# No compiler: no build step compiles anything (every sdist the image installs is pure
# Python) and, without vLLM, nothing compiles kernels at run time. build-essential
# would also bring libc6-dev and the kernel headers (linux-libc-dev) into the image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates curl git jq gawk parallel pigz squashfs-tools zstd \
        libcap2-bin procps \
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

# The sha256 over the two lock files the venv below is resolved from --
# src/core/pyproject.toml then src/core/uv.lock, concatenated in that order
# (the Makefile computes it and passes it as this build arg). The GPU base's
# label of the same name covers four files: these two plus the vLLM env's pair
# -- images/base/README.md says which files each label hashes, and a family
# build compares a base's label against its own tree's files. A family build
# will refuse a base whose label differs, so a base resolved from a different
# lock cannot be mistaken for this one's.
ARG EVAL_LOCK_SHA256
LABEL org.granitebuild.eval-lock-sha256=${EVAL_LOCK_SHA256}

# One sync, in a single layer: a later sync that re-resolved a package would
# replace files from this layer and leave overlay whiteouts (see above).
# --no-install-project and no extra: the base carries only the core's
# dependencies, no granite_evals code and no family extra (each family image
# adds its own); no torch stack either -- the CPU family images only grade.
# --chmod: the build host's checkout may be unreadable to other users, which
# COPY would preserve.
#
# test -n: a build without the lock-hash build arg (a lock file missing on the
# build host makes the Makefile's hash come out empty) must fail here, not
# label the image with an empty hash.
COPY --chmod=755 src/core/pyproject.toml src/core/uv.lock ./
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH && test -n "$EVAL_LOCK_SHA256" \
    && uv sync --locked --no-install-project --no-dev

# /licenses: the project LICENSE, a NOTICE, the third-party license list and the
# extra notices, from a scan of the finished image
# (steps/scripts/image-support). Last, so the scan sees everything installed.
# An image built FROM this base rewrites /licenses for the whole image in its own
# last step (overwriting these files in place, so no whiteouts).
RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
    --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
    sh /tmp/gb-image-support/finalize-image.sh steps/eval/images/base/cpu python-official-image python-tools python-wheels
LABEL org.opencontainers.image.licenses="Apache-2.0"

# No GRANITE_EVALS_SANDBOX and no HF_HOME: those stay per family. The base is
# built on, never run, and carries no granite-evals entry point, so no CMD
# either.
ENTRYPOINT []

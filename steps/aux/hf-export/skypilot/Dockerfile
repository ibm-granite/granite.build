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
# Image for the generic hf-export step. CPU only and no torch: the step copies files
# and loads config and tokenizer, never the weights. Built from this directory:
#
#   make image publish-image IMAGE_VERSION=<version>
#
# uv and Syft are bind-mounted into the steps that run them, so neither is in the
# image (uv's binary bundles crates whose license notices it does not carry, and
# nothing in the image runs it; whoever needs uv in a container installs it).
FROM ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 AS uv
FROM ghcr.io/anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a AS syft
FROM ubuntu:24.04@sha256:73b999393d07f2bf65a40373778a44dc9a6d54ad7718d29247d8ff9413c4d6a8

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy

COPY requirements.lock /tmp/requirements.lock
# pip is removed from the uv-managed interpreter, as in the distill images: nothing runs it
# (uv builds and owns the venv, which has no pip), and its vendored copies (msgpack,
# setuptools, urllib3) carry advisories of their own.
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH \
 && uv venv --python 3.12 /opt/hf-export/.venv \
 && "$(uv python find 3.12)" -m pip uninstall -y --break-system-packages --root-user-action=ignore pip \
 && uv pip install --python /opt/hf-export/.venv/bin/python \
      --require-hashes --no-deps -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock \
 && chmod -R a+rX /opt/hf-export /opt/uv-python

COPY src/ /opt/hf-export/
RUN find /opt/hf-export -not -path '/opt/hf-export/.venv*' -exec chmod a+rX {} +

# PYTHONPATH and VIRTUAL_ENV are also set in the step template: the SLURM executor
# drops both at run time. HF_HOME is the fixed in-container HF cache mount point.
ENV HF_EXPORT_HOME=/opt/hf-export \
    PYTHONPATH=/opt/hf-export \
    VIRTUAL_ENV=/opt/hf-export/.venv \
    PATH=/opt/hf-export/.venv/bin:${PATH} \
    HF_HOME=/opt/hf-cache \
    HF_HUB_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1

# /licenses: the project LICENSE, a NOTICE, the third-party license list and the
# extra notices, from a scan of the finished image
# (steps/scripts/image-support). Last, so the scan sees everything installed, and
# after PATH names the venv's python3, which runs the generator.
RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
    --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
    sh /tmp/gb-image-support/finalize-image.sh steps/aux/hf-export python-tools python-wheels tokenizers python-build-standalone
LABEL org.opencontainers.image.licenses="Apache-2.0"

# Non-root is opt-in: the SLURM/enroot flow runs this image against
# group-shared filesystems whose group membership a fixed uid cannot
# assume, so the default (0) preserves the validated cluster behavior.
# Kubernetes and plain docker deployments pass --build-arg DISTILL_UID=1000.
ARG DISTILL_UID=0
USER ${DISTILL_UID}

WORKDIR /root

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
# Shared GPU image for the distillation steps that load models and/or train
# (logit-distill, student-sft, teacher-logits, teacher-divergence,
# student-rollout-generator, repetition-check, preflight-check).
#
# ONE image, not one per step: checked directly against the real uv.lock
# files in github.com/laminair/gb-steps-distillation at a5d59bc4 --
# logit-distill and teacher-logits (the only two steps with
# resolved locks) pin IDENTICAL torch 2.8.0 / transformers 5.8.0 /
# accelerate 1.12.0 / tokenizers 0.22.2, and every other GPU step's declared
# range (e.g. transformers>=5.8.0,<6) is satisfied by that same set. One
# image per step would mean keeping N sets of pins mutually compatible for no
# isolation benefit.
#
# Dependency manifest below (pyproject.toml + uv.lock, next to this
# Dockerfile) started as upstream distill-gold-train's own at the pinned
# commit (since extended with tqdm, and moved to vllm 0.33.0 / trl 1.18.2 /
# torch 2.14.0 in #676 -- see pyproject.toml): it's the fullest GPU dependency
# set (trl, vllm, deepspeed, kernels) of any step, and every other GPU step's
# looser range already resolves inside it.
#
# uv and Syft are bind-mounted into the steps that run them, so neither is in the
# image (uv's binary bundles crates whose license notices it does not carry, and
# nothing in the image runs it; whoever needs uv in a container installs it).
FROM ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 AS uv
FROM ghcr.io/anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a AS syft

# Pinned to CUDA 13.0.3 to match the uv.lock's torch 2.14.0 wheels, which are
# the default PyPI (CUDA 13) build: torch requires cuda-toolkit==13.0.3
# (nvidia-cublas==13.1.1.3, nvidia-cuda-runtime==13.0.96 etc.). CUDA 13, not
# 12.8, because vLLM publishes no cu128 wheel for any release that fixes its
# CRITICAL advisories (0.26.0 had the default CUDA 13 build and +cu129; 0.33.0
# has only the default CUDA 13 build), so the CUDA 12 toolkit has nothing left
# to match. Needs an NVIDIA driver >= 580 on
# the host. deepspeed is sdist-only and compiles its native CUDA extensions
# against this nvcc (CUDA_HOME below), so the devel toolkit's major.minor has
# to match what torch's own runtime libs expect.
# Tag AND digest: the tag says which toolkit, the digest makes a rebuild
# reproduce the published image instead of whatever the tag points at today.
FROM nvcr.io/nvidia/cuda:13.0.3-devel-ubuntu22.04@sha256:3869b846a8cc495ce11c172d87cfc0da8874b910d14a9810bec6b6182e9ee9f8

ARG DEBIAN_FRONTEND=noninteractive
# 3.12 EXACTLY, matching the vendored pyproject.toml's own
# requires-python=">=3.12,<3.13" (itself a deliberate single-minor-version
# pin, not a preference -- see that file's own header comment).
ARG UV_PYTHON=3.12

# Security updates from the Ubuntu archive: the base image is a snapshot, and its Ubuntu
# packages (kernel headers, openssl, apt) fall behind the archive's fixes. The upgrade
# reads /etc/apt/sources.list only (SourceParts=-), so a vendor repository in
# sources.list.d is never consulted and its packages keep the base image's versions.
# That keeps NVIDIA's CUDA, cuDNN and NCCL packages exactly as the pinned base ships them.
# Not reproducible from the commit alone: a later rebuild picks up newer archive packages,
# so the published, trivy-scanned digest is the record of what shipped.
# nsight-compute (the CUDA profiler) is removed: no step runs it, and its plugins are Go
# binaries with advisories of their own.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl wget ca-certificates build-essential \
    && apt-get upgrade -y --no-install-recommends -o Dir::Etc::SourceParts=- \
    && rm -rf /var/lib/apt/lists/* /opt/nvidia/nsight-compute

# UV_NO_CACHE: keep uv's download cache out of the image layers.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_NO_CACHE=1
# pip is removed from the uv-managed interpreter: nothing runs it (uv builds and owns the
# venv), and its vendored copies (msgpack, setuptools, urllib3) carry advisories of their own.
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH \
    && uv python install ${UV_PYTHON} \
    && uv python pin ${UV_PYTHON} --no-workspace \
    && "$(uv python find ${UV_PYTHON})" -m pip uninstall -y --break-system-packages --root-user-action=ignore pip

ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# Everything the GPU steps run lives under DISTILL_HOME, baked in at build time:
# nothing is cloned or mounted at job launch (site-specific files such as the NCCL
# tuning config, the HF cache and chat templates are supplied by the environment).
#   src/      the shared trainer library (gb_steps_post_training)
#   shell/    shell helpers sourced by the launchers
#   configs/  the Accelerate/DeepSpeed ZeRO-3 launch config, shared by the
#             logit-distill and student-sft trainers (zero3_save_16bit_model is
#             what gives every checkpoint an HF-native model.safetensors)
#   steps/    each step's launcher scripts, one directory per step
ENV DISTILL_HOME=/opt/distill
COPY src/gb_steps_post_training ${DISTILL_HOME}/src/gb_steps_post_training
ENV PYTHONPATH=${DISTILL_HOME}/src

# Let uv own the venv's location and activation -- UV_PROJECT_ENVIRONMENT is
# uv's own supported mechanism for this, so `uv sync` itself places the venv
# exactly where the GPU steps' templates expect it (VIRTUAL_ENV=/stage/.venv), with no separate manual PATH bookkeeping needed
# here beyond what `uv python install/pin` above already did.
COPY images/gpu/pyproject.toml images/gpu/uv.lock /opt/gold-train-src/
WORKDIR /opt/gold-train-src
# VIRTUAL_ENV makes `uv python find` resolve to this venv's interpreter (uv is not in
# the image); UV_PROJECT_ENVIRONMENT makes `uv sync` build it here.
ENV UV_PROJECT_ENVIRONMENT=/stage/.venv
ENV VIRTUAL_ENV=/stage/.venv
# --no-dev: the dev group is for developing the package, not for the image.
RUN --mount=type=bind,from=uv,source=/,target=/tmp/gb-uv \
    export PATH=/tmp/gb-uv:$PATH \
    && uv sync --locked --no-dev
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

# Kept at its historical relative path: recipes pass ds_config relative to DISTILL_HOME.
COPY images/gpu/configs ${DISTILL_HOME}/configs
COPY images/gpu/shell ${DISTILL_HOME}/shell
COPY logit-distill/skypilot/src ${DISTILL_HOME}/steps/logit-distill
COPY student-sft/skypilot/src ${DISTILL_HOME}/steps/student-sft
COPY teacher-logits/skypilot/src ${DISTILL_HOME}/steps/teacher-logits
COPY teacher-divergence/skypilot/src ${DISTILL_HOME}/steps/teacher-divergence
COPY repetition-check/skypilot/src ${DISTILL_HOME}/steps/repetition-check
COPY preflight-check/skypilot/src ${DISTILL_HOME}/steps/preflight-check

# The HF cache's fixed in-container mount point. The environment bind-mounts its
# cache here (or overrides HF_HOME); the steps never set it themselves.
ENV HF_HOME=/opt/hf-cache

# /licenses: the project LICENSE, a NOTICE, the third-party license list and the
# extra notices, from a scan of the finished image
# (steps/scripts/image-support). Last, so the scan sees everything installed.
RUN --mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft \
    --mount=type=bind,from=image-support,target=/tmp/gb-image-support \
    sh /tmp/gb-image-support/finalize-image.sh steps/train/distill/images/gpu python-tools python-wheels tokenizers python-build-standalone cuda
LABEL org.opencontainers.image.licenses="Apache-2.0"

# Non-root is opt-in: the SLURM/enroot flow runs these images against
# group-shared filesystems and a shared HF cache whose group membership a fixed
# uid cannot assume, so the default (0) preserves the validated cluster
# behavior. Kubernetes and plain docker deployments, where running as root is
# the actual exposure, pass --build-arg DISTILL_UID=1000.
ARG DISTILL_UID=0
USER ${DISTILL_UID}

WORKDIR /
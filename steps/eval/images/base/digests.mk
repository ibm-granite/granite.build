# SPDX-License-Identifier: Apache-2.0
#
# The published eval base images, by digest: what the family image targets
# build FROM (the Dockerfiles' ARG EVAL_BASE). Both are published and filled
# in (see the "Published from" line below); a family build resolves its base
# from here, and an empty value would refuse every family image build (the
# Makefile's require-eval-base), so no family image can be built against an
# unspecified or stale base. A command-line override (make image-bird
# EVAL_BASE_GPU=<ref>) builds against a local or trial base instead; the
# lock-hash label check still applies to it.

# Published from 629e6334 (2026-12-04).
EVAL_BASE_GPU := quay.io/granitebuild/steps/eval/images/base/gpu@sha256:5e8a2020bf2bd8b520e04d3bce0516614189a9becd79ee4929e0ab5418d034ea

EVAL_BASE_CPU := quay.io/granitebuild/steps/eval/images/base/cpu@sha256:c6f5da436a0c9cb72d042548c3402201f0402aa7c08dc381e4126c78d5013f3d

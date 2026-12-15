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

# Published from 1cb43cf5 (2026-12-10).
EVAL_BASE_GPU := quay.io/granitebuild/steps/eval/images/base/gpu@sha256:051eac2d7062649f852d6db5c2bec6b2464acaecdc71f6f33761bd2850c4c39e

EVAL_BASE_CPU := quay.io/granitebuild/steps/eval/images/base/cpu@sha256:3198c4f028adbf4d1f1962f4cb6e05a8d30fb9e81b2597758e919ed3731ee158

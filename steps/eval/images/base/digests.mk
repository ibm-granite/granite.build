# SPDX-License-Identifier: Apache-2.0
#
# The published eval base images, by digest: what the family image targets
# build FROM (the Dockerfiles' ARG EVAL_BASE). Filled in after a
# publish-images-base lands -- the digest exists only then -- and EMPTY until
# then: an empty value refuses every family image build (the Makefile's
# require-eval-base), so no family image can be built against an unspecified
# or stale base. A command-line override (make image-bird
# EVAL_BASE_GPU=<ref>) builds against a local or trial base instead; the
# lock-hash label check still applies to it.

EVAL_BASE_GPU :=

EVAL_BASE_CPU :=

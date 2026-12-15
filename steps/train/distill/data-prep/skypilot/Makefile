# data-prep step for the SkyPilot environment.
#
# Turns a conversation dataset into the GOLD training corpus: filter by rendered
# length, apply a think-tag policy, enforce the completion boundary, split
# deterministically, and record what was done in a manifest the trainer checks.
# Runs in the shared distillation CPU image (built by steps/train/distill/Makefile).
# No Dockerfile here, so common.mk treats it as a non-image step and the image /
# publish-image targets are no-ops.
#
# Usage:
#   make space    # render a Space (space.yaml + steps/<name>/step.yaml)
#   make test     # render, then run test/
#   make clean    # remove space/
#   make help     # list targets; see the shared steps/README.md

STEP_NAME := data-prep

# `make test` stays offline by default. The SLURM build test
# (test/slurm-templated/, `templated_cluster`-marked) submits a real cluster job, so it is
# deselected with `not templated_cluster` unless asked for. Opt in with
# `make test STEP_PYTEST_MARK_EXPR=` (or STEP_PYTEST_MARK_EXPR=templated_cluster for only
# the cluster test). Set BEFORE the include: common.mk also uses `?=`, so this value
# wins. The expression is bare (no `-m`): common.mk passes it as
# `-m "$(STEP_PYTEST_MARK_EXPR)"` ahead of PYTEST_ARGS, so `make test
# PYTEST_ARGS='-k ...'` can narrow the run without dropping the filter, and an
# explicit `-m` in PYTEST_ARGS replaces it (pytest keeps the last `-m`). Named
# STEP_PYTEST_MARK_EXPR rather than PYTEST_MARKERS so an exported root-Makefile
# PYTEST_MARKERS (a bare expression for the repo-root suites) cannot leak into
# this step's pytest argv.
STEP_PYTEST_MARK_EXPR ?= not templated_cluster

include ../../../../common.mk

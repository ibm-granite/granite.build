# logit-distill step for the SkyPilot environment (LSF and SLURM subtypes).
#
# GOLD knowledge distillation. No Dockerfile here: common.mk auto-detects a
# non-image step and the image / publish-image targets are no-ops. Runs in
# the shared GPU image (steps/train/distill/images/gpu/, built and published separately --
# see that directory's README), which carries both the trainer source
# (steps/train/distill/src/, baked in -- no runtime clone) and its pinned venv at
# /stage/.venv. One image serves both LSF and SLURM subtypes, since nothing
# in this step or that image is subtype-specific.
#
# Usage:
#   make space    # render a Space (space.yaml + steps/train/distill/logit-distill/step.yaml)
#   make test     # render, then run test/
#   make clean    # remove space/
#   make help     # list targets; see the shared steps/README.md

STEP_NAME := logit-distill

# `make test` stays offline by default. The SLURM build test
# (test/slurm-templated/, the only `ibm`-marked test here) submits a real
# two-node cluster job, so it is deselected unless asked for. Opt in with
# `make test PYTEST_MARKERS=` (or PYTEST_MARKERS='-m ibm' for only the cluster
# test). Set BEFORE the include: common.mk also uses `?=`, so this value wins.
# Kept in PYTEST_MARKERS so `make test PYTEST_ARGS='-k ...'` can narrow the run
# without dropping the filter; an explicit `-m` in PYTEST_ARGS replaces it,
# because pytest keeps the last `-m` it sees.
PYTEST_MARKERS ?= -m "not ibm"

include ../../../../common.mk

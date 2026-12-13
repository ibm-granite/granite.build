# teacher-divergence step for the SkyPilot environment (LSF / BlueVela).
#
# Measures how far the student's next-token distribution is from the teacher's on a
# held-out corpus. Runs in the shared distillation GPU image (built by
# steps/train/distill/Makefile). No Dockerfile here, so common.mk treats it as a
# non-image step and the image / publish-image targets are no-ops.
#
# Usage:
#   make space    # render a Space (space.yaml + steps/<name>/step.yaml)
#   make test     # render, then run test/
#   make clean    # remove space/
#   make help     # list targets; see the shared steps/README.md

STEP_NAME := teacher-divergence

# `make test` stays offline by default. The SLURM build test
# (test/slurm-templated/, the only `ibm`-marked test here) submits a real
# cluster job, so it is deselected unless asked for. Opt in with
# `make test PYTEST_MARKERS=` (or PYTEST_MARKERS='-m ibm' for only the cluster
# test). Set BEFORE the include: common.mk also uses `?=`, so this value wins.
# Kept in PYTEST_MARKERS so `make test PYTEST_ARGS='-k ...'` can narrow the run
# without dropping the filter; an explicit `-m` in PYTEST_ARGS replaces it,
# because pytest keeps the last `-m` it sees.
PYTEST_MARKERS ?= -m "not ibm"

include ../../../../common.mk

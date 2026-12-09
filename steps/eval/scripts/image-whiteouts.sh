#!/bin/sh
# SPDX-License-Identifier: Apache-2.0

# usage: image-whiteouts.sh <image.tar>
#
# Thin wrapper: the gate is image_whiteouts.py, one streaming pass over the
# saved image (its docstring has the details -- overlay whiteout entries,
# the docker-archive layout, and the 0/1/2 exit-code contract this wrapper
# keeps). Kept as a shell entry point so the Makefile's WHITEOUT_CHECK and
# its 0/1/2 handling stay as they are; python3 is already a dependency of
# the gate's recipes (PYTHON3 ?= python3, scripts/trivy-ignore.py), and the
# interpreter honours the same PYTHON3 override the other gate scripts get:
# the Makefile passes PYTHON3="$(PYTHON3)" in this wrapper's environment.

exec "${PYTHON3:-python3}" "$(dirname "$0")/image_whiteouts.py" "$@"

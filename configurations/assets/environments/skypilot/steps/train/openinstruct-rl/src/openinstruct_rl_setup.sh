#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Setup-phase sanity check for the openinstruct-rl step (baked into the image at
# /opt/openinstruct-rl/). Everything is preinstalled in the image, so this only
# proves the image is the one the step expects before any GPU time: grpo_fast.py
# is where it should be, its venv imports the training and generation stack, and
# the reward-model verifiers (patches/rm_reward.py) are in place.
#
# CONTRACT
#   openinstruct_rl_setup.sh            (no arguments)
#   env OPEN_INSTRUCT_HOME    default /opt/open-instruct
#   env OPEN_INSTRUCT_PYTHON  default $OPEN_INSTRUCT_HOME/.venv/bin/python
set -euo pipefail

oi_home="${OPEN_INSTRUCT_HOME:-/opt/open-instruct}"
oi_python="${OPEN_INSTRUCT_PYTHON:-${oi_home}/.venv/bin/python}"

if [ ! -f "${oi_home}/open_instruct/grpo_fast.py" ]; then
  echo "openinstruct-rl: ERROR ${oi_home}/open_instruct/grpo_fast.py not found; the image is not the openinstruct-rl image." >&2
  exit 1
fi
check='import deepspeed, ray, transformers, vllm
from open_instruct import ground_truth_utils as g
assert hasattr(g, "GeneralRMVerifier") and hasattr(g, "GeneralIdentityRMVerifier"), "reward-model verifiers missing"
print("open_instruct ok, vllm", vllm.__version__)'
if ! out="$(cd "$oi_home" && "$oi_python" -c "$check" 2>&1)"; then
  echo "openinstruct-rl: ERROR cannot import the training stack from ${oi_python}:" >&2
  printf '%s\n' "$out" >&2
  exit 1
fi
echo "openinstruct-rl: ${out##*$'\n'} (commit ${OPEN_INSTRUCT_COMMIT:-unknown})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "openinstruct-rl: WARNING nvidia-smi not available"

# code-server step for SkyPilot (SLURM): serve Open-Instruct's code-execution API
# (open_instruct.code_utils.api) as a long-lived CPU SERVICE target, publishing its
# URL as a mem:// binding for the openinstruct-rl trainer's code / code_stdio
# verifiers.
#
# The server ships in the openinstruct-rl image (upstream Open-Instruct), which this
# step runs by its pinned tag; this directory ships only the lifecycle script
# (src/service.sh, the same copy as the rm-server step's) and the launch wrapper
# (src/code_server.sh). There is no Dockerfile here, so common.mk treats it as a
# non-image step and the image / publish-image targets are no-ops.
#
# Usage:
#   make space    # render a Space (space.yaml + steps/serve/code-server/step.yaml)
#   make test     # render, then run test/
#   make help     # list targets; see the shared steps/README.md

STEP_NAME := code-server

include ../../../common.mk

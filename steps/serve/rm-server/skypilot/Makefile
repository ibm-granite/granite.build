# rm-server step for SkyPilot (SLURM): serve a sequence-classification reward model
# over HTTP as a long-lived SERVICE target, publishing its URL as a mem:// binding for
# the openinstruct-rl trainer's reward-model verifiers.
#
# The server (rm_server.py) is baked into the openinstruct-rl image, which this step
# runs by its pinned tag; this directory ships only the lifecycle script, src/service.sh.
# There is no Dockerfile here, so common.mk treats it as a non-image step and the
# image / publish-image targets are no-ops.
#
# Usage:
#   make space    # render a Space (space.yaml + steps/serve/rm-server/step.yaml)
#   make test     # render, then run test/
#   make help     # list targets; see the shared steps/README.md

STEP_NAME := rm-server

include ../../../common.mk

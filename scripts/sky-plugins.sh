# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Shell helper for scripts that call the `sky` CLI. A library, not a command:
# source it.
#
# gbserver's SkyPilot fixes load as an API server plugin (sky_patches), which a
# server loads only at startup, from the file named by
# SKYPILOT_SERVER_PLUGINS_CONFIG. A `sky` call made with no server running starts
# one, and without that variable the server lacks the plugin; gbserver then
# refuses it ("started without gbserver's sky_patches plugin", #937). Call
# gb_sky_plugins_env before a script's first `sky` call.
#
# Functions (public):
#   gb_sky_plugins_env   export SKYPILOT_SERVER_PLUGINS_CONFIG for gbserver's plugin
#
# Sourced by scripts/kube/setup-kind.sh and scripts/demo-slurm.sh.
#
# Environment variables:
#   GB_SKY_PLUGINS_PYTHON - the Python with gbserver installed (default: python,
#                           the venv's when the make targets activate it)
#   GB_HOME_DIR           - the GB home holding sky_plugins.yaml (default:
#                           ~/.granite.build), as gbserver reads it

# gb_sky_plugins_env
#   Register gbserver's plugin in $GB_HOME/sky_plugins.yaml (keeping any other
#   plugins there) and export SKYPILOT_SERVER_PLUGINS_CONFIG pointing at it, so a
#   server the following `sky` calls start loads the plugin. The path comes from
#   gbserver itself (python -m gbserver.utils.sky_plugin_env), not a copy here.
#   Returns non-zero, leaving the variable unset, when gbserver isn't importable,
#   or when a server is already running without the plugin (`sky` would reuse it):
#   the Python prints the fix (`sky api stop`) to stderr.
gb_sky_plugins_env() {
  local python="${GB_SKY_PLUGINS_PYTHON:-python}" path
  if ! path="$("$python" -m gbserver.utils.sky_plugin_env)"; then
    echo "sky-plugins: could not set up gbserver's SkyPilot plugin (see above)" >&2
    return 1
  fi
  export SKYPILOT_SERVER_PLUGINS_CONFIG="$path"
}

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
# Sourced by scripts/kube/setup-kind.sh, scripts/kube/teardown-kind.sh and
# scripts/demo-slurm.sh.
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
#   Returns non-zero, leaving the variable unset:
#     - when a server is already running without the plugin, or couldn't be asked
#       which plugins it loaded (exit 3 or 4): the Python prints the reason and the
#       fix (`sky api stop`) to stderr;
#     - when the Python can't run gbserver (e.g. no venv active): this prints how
#       to point it at one.
gb_sky_plugins_env() {
  local python="${GB_SKY_PLUGINS_PYTHON:-python}" path rc=0
  path="$("$python" -m gbserver.utils.sky_plugin_env)" || rc=$?
  case "$rc" in
    0) export SKYPILOT_SERVER_PLUGINS_CONFIG="$path" ;;
    3 | 4) return "$rc" ;;
    *)
      echo "sky-plugins: '${python}' could not run gbserver.utils.sky_plugin_env (exit ${rc});" \
        "run with the repo's venv active (source .venv/bin/activate), or set" \
        "GB_SKY_PLUGINS_PYTHON to a Python with gbserver installed" >&2
      return "$rc"
      ;;
  esac
}

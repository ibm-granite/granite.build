# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Sourced by scripts/setup-local-space.sh, scripts/setup-templated-envs.sh and
# recipes/granite-switch/skypilot/aws/setup-local-space.sh.
#
# gb_home_dir
#   Print the GB home: $GB_HOME_DIR, or ~/.granite.build when it is unset or
#   empty, made absolute the way gbserver expands `file://$GB_HOME`
#   (os.path.abspath(os.path.expanduser(...))): a leading `~` or `~/` becomes
#   $HOME (e.g. a quoted GB_HOME_DIR='~/gbh' the shell left alone), and a relative
#   path is taken against the current directory's physical path (`pwd -P`, as
#   Python's os.getcwd() gives). Symlinks within GB_HOME_DIR itself are left as
#   written, so the scripts write where gbserver and the tests read. The
#   directory need not exist.
gb_home_dir() {
  local home="${GB_HOME_DIR:-$HOME/.granite.build}"
  case "$home" in
    "~") home="$HOME" ;;
    "~/"*) home="$HOME/${home#"~/"}" ;;
  esac
  case "$home" in
    /*) ;;
    *) home="$(pwd -P)/${home#./}" ;;
  esac
  # Drop trailing slashes, as abspath does (keeping a bare "/").
  while [ "${#home}" -gt 1 ] && [ "${home%/}" != "$home" ]; do
    home="${home%/}"
  done
  printf '%s\n' "$home"
}

# gb_home_assets_dir HOME
#   Print HOME/configurations/assets: the developer's own assets (rendered
#   environments), which the spaces reach through their
#   file://$GB_HOME/configurations/assets base.
gb_home_assets_dir() {
  printf '%s\n' "$1/configurations/assets"
}

# gb_home_space_dir HOME
#   Print HOME/configurations/spaces/local: the standalone space the setup scripts
#   write, as `gbserver standalone --space-dir` takes it.
gb_home_space_dir() {
  printf '%s\n' "$1/configurations/spaces/local"
}

# gb_home_legacy_notice HOME
#   When HOME still has the old local-space/ layout, print a one-line notice to
#   stderr saying how to move it. Nothing is moved, and it never fails. The old
#   space.yaml is not worth moving: it lists the old overlay path, and the setup
#   scripts write a new one when the space dir has none. It is printed once per
#   run: GB_HOME_LEGACY_NOTICED is exported so a script it calls stays quiet.
gb_home_legacy_notice() {
  [ -d "$1/local-space" ] && [ -z "${GB_HOME_LEGACY_NOTICED:-}" ] || return 0
  export GB_HOME_LEGACY_NOTICED=1
  echo "notice: $1/local-space is the old GB home layout and is no longer read;" \
    "move the contents of its overlay/ into $(gb_home_assets_dir "$1")/, then remove it" \
    "(its space.yaml is rewritten at $(gb_home_space_dir "$1")/space.yaml; see CHANGELOG, #886)" >&2
}

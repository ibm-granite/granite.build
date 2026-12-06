# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Sourced by scripts/setup-local-space.sh and scripts/setup-templated-envs.sh.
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

# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Sourced by scripts/render-env.sh, scripts/setup-templated-envs.sh and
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

# gb_home_migrate HOME
#   Move a GB home still in the old (pre-#886) layout to the current one, before a
#   setup script renders into it. It does nothing without HOME/local-space, and
#   only once per run: GB_HOME_MIGRATED is exported so a script it calls skips it.
#   Every action is reported on stderr:
#     - each file under local-space/overlay/ moves to the same path under
#       configurations/assets/. One the new layout already has is superseded
#       and removed (the setup scripts re-render it anyway);
#     - local-space/space.yaml is removed when a setup script wrote it (its
#       header says so and it lists the old overlay): the GB home has no space
#       of its own any more. Any other space.yaml is kept;
#     - local-space/ is removed once empty; whatever is left is named.
#   It returns 0 unless a move or removal fails.
gb_home_migrate() {
  local home="$1" old="$1/local-space"
  [ -d "$old" ] && [ -z "${GB_HOME_MIGRATED:-}" ] || return 0
  export GB_HOME_MIGRATED=1
  echo "migrate: $old is the old GB home layout (#886); moving it" >&2
  _gb_home_migrate_overlay "$old/overlay" "$(gb_home_assets_dir "$home")" || return 1
  _gb_home_migrate_space_yaml "$old" || return 1
  if rmdir -- "$old" 2>/dev/null; then
    echo "migrate: removed $old" >&2
  else
    echo "migrate: left $old in place; it still holds:" >&2
    find "$old" -mindepth 1 -maxdepth 2 | sed 's/^/migrate:   /' >&2
  fi
  echo "migrate: restart a gbserver started with --space-dir $old as plain" \
    "'gbserver standalone': its default space reads $(gb_home_assets_dir "$home")" >&2
}

# _gb_home_migrate_overlay SRC DEST
#   Move every file and symlink under SRC to the same relative path under DEST,
#   removing those DEST already has, then remove SRC's emptied directories.
_gb_home_migrate_overlay() {
  local src="$1" dest="$2" f rel moved=0 superseded=0
  [ -d "$src" ] || return 0
  # The loop reads find through a process substitution, whose failure would go
  # unnoticed and report an empty move.
  command -v find >/dev/null || {
    echo "migrate: find is not on PATH; $src not moved" >&2
    return 1
  }
  while IFS= read -r -d '' f; do
    rel="${f#"$src"/}"
    if [ -e "$dest/$rel" ] || [ -L "$dest/$rel" ]; then
      rm -f -- "$f" || return 1
      superseded=$((superseded + 1))
    else
      mkdir -p -- "$(dirname -- "$dest/$rel")" && mv -- "$f" "$dest/$rel" || return 1
      moved=$((moved + 1))
    fi
  done < <(find "$src" \( -type f -o -type l \) -print0)
  find "$src" -depth -type d -empty -delete
  echo "migrate: $src -> $dest: $moved file(s) moved," \
    "$superseded already there (old copy removed)" >&2
}

# _gb_home_migrate_space_yaml OLD
#   Remove OLD/space.yaml when a setup script wrote it; otherwise keep it, saying so.
#   The header names scripts/setup-local-space.sh, render-env.sh's name when it
#   still wrote that file, so that is the name matched.
_gb_home_migrate_space_yaml() {
  local y="$1/space.yaml"
  [ -f "$y" ] || return 0
  if head -n 1 "$y" |
    grep -qE '^# Written by (scripts|recipes/granite-switch/skypilot/aws)/setup-local-space\.sh' &&
    grep -qF -- "- file://$1/overlay" "$y"; then
    rm -f -- "$y" || return 1
    echo "migrate: removed $y (written by a setup script; no longer used)" >&2
  else
    echo "migrate: kept $y: not one a setup script wrote, so move or remove it yourself" >&2
  fi
}

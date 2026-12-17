# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Shell helpers for the GB home: where it is, where its assets go, and moving an
# old one to the current layout. A library, not a command: source it.
#
# The GB home ($GB_HOME_DIR, or ~/.granite.build) holds a developer's private,
# per-machine state. The setup scripts write rendered environments into one part
# of it, laid out like the repo's own configurations/assets/:
#
#   $GB_HOME/
#     configurations/assets/                 rendered environments (site values)
#       home/environments/<name>/            make templated-envs, gb environment
#                                            create --local / render-templates --local
#       environments/skypilot-local/<name>/  the AWS recipe's setup-local-space.sh
#     local-env/  space_secrets/  ...        other state, not touched here
#
# The GB home has no space of its own. The spaces reach these assets through a
# file://$GB_HOME/configurations/assets base, which gbserver expands. That
# includes configurations/spaces/local, which `gbserver standalone` serves by
# default. Before #886 the assets were in $GB_HOME/local-space/overlay/, beside a
# generated space.yaml, and gb_home_migrate moves such a home.
#
# Functions (public):
#   gb_home_dir              the GB home, made absolute as gbserver does
#   gb_home_assets_dir HOME  HOME/configurations/assets
#   gb_home_warn_shadowed R  warn when the checkout also ships asset path R
#   gb_home_migrate HOME     move an old (pre-#886) HOME to the current layout
#
# Sourced by recipes/granite-switch/skypilot/aws/setup-local-space.sh. (make
# templated-envs now runs `gb environment render-templates --local`, which does
# not migrate.) Each function is documented where it is defined.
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

# The checkout's own shipped assets: a GB home environment at the same path is
# shadowed by them, since the spaces list the GB home's assets after these.
_GB_HOME_REPO_ASSETS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/configurations/assets"

# gb_home_warn_shadowed REL
#   Warn on stderr when the checkout ships REL (a path under configurations/assets,
#   e.g. environments/skypilot/slurm/environment.yaml): the copy in the GB home's
#   assets at that path is never used, because the spaces list the GB home's assets
#   last. Always returns 0.
gb_home_warn_shadowed() {
  [ -e "$_GB_HOME_REPO_ASSETS/$1" ] || return 0
  echo "warning: $1 is also shipped in $_GB_HOME_REPO_ASSETS, which the spaces list" \
    "first, so the GB home's copy is not used; render it under another path" \
    "(e.g. environments/skypilot-local/<name>)" >&2
}

# gb_home_migrate HOME
#   Move a GB home still in the old (pre-#886) layout to the current one, before a
#   setup script renders into it. It does nothing without HOME/local-space. A
#   caller runs it once, before it renders. Every action is reported on stderr, on lines starting migrate:
#     - each file and symlink under local-space/overlay/ moves to the same path
#       under configurations/assets/. Where the new layout already has the path,
#       an identical old copy is removed and a differing one is kept beside it as
#       <path>.pre-886, so no edit is lost. A symlinked overlay is moved as the
#       link itself (see _gb_home_migrate_overlay). An environment the checkout
#       also ships gets a warning: line, as it is shadowed (gb_home_warn_shadowed);
#     - local-space/space.yaml, when a setup script wrote it (its first line says
#       so) and it lists the old overlay, is saved as
#       HOME/local-space.space.yaml.pre-886, keeping any edits: the GB home has no
#       space of its own any more. Any other space.yaml is kept, with a warning if
#       it lists the old overlay;
#     - local-space/ is removed once empty; whatever is left is named. While it
#       stays, every later run reports it again.
#   It returns 0, or 1 when a move fails (said on a migrate: line).
gb_home_migrate() {
  local home="$1" old="$1/local-space"
  [ -d "$old" ] || return 0
  echo "migrate: $old is the old GB home layout (#886); moving it" >&2
  _gb_home_migrate_overlay "$old/overlay" "$(gb_home_assets_dir "$home")" || return 1
  _gb_home_migrate_space_yaml "$home" || return 1
  if rmdir -- "$old" 2>/dev/null; then
    echo "migrate: removed $old" >&2
  else
    echo "migrate: left $old in place, so this is reported on every run until you" \
      "move or remove what it still holds:" >&2
    find "$old" -mindepth 1 -maxdepth 2 | sed 's/^/migrate:   /' >&2
  fi
  echo "migrate: restart a gbserver started with --space-dir $old as plain" \
    "'gbserver standalone': its default space reads $(gb_home_assets_dir "$home")" >&2
}

# _gb_home_migrate_overlay SRC DEST
#   Move SRC's files and symlinks to the same relative paths under DEST (each by
#   _gb_home_migrate_file), then remove SRC's emptied directories. A symlinked SRC
#   (say, an overlay kept in a private repo) is moved as the link itself, to DEST,
#   when DEST doesn't exist yet: both sit two levels under the GB home, so a
#   relative target still resolves. With DEST already there, it is refused.
#   Returns 1 when a move fails.
_gb_home_migrate_overlay() {
  local src="$1" dest="$2" f result moved=0 same=0 kept=0
  if [ -L "$src" ]; then
    _gb_home_migrate_overlay_link "$src" "$dest"
    return
  fi
  [ -d "$src" ] || return 0
  # The loop reads find through a process substitution, whose failure would go
  # unnoticed and report an empty move.
  command -v find >/dev/null || {
    echo "migrate: find is not on PATH; $src not moved" >&2
    return 1
  }
  while IFS= read -r -d '' f; do
    result="$(_gb_home_migrate_file "$f" "$dest/${f#"$src"/}")" || return 1
    case "$result" in
      moved) moved=$((moved + 1)) ;;
      same) same=$((same + 1)) ;;
      kept) kept=$((kept + 1)) ;;
    esac
    case "$f" in */environment.yaml) gb_home_warn_shadowed "${f#"$src"/}" ;; esac
  done < <(find "$src" \( -type f -o -type l \) -print0)
  find "$src" -depth -type d -empty -delete
  echo "migrate: $src -> $dest: $moved moved, $same already there (identical old" \
    "copy removed), $kept differing (old copy kept as <path>.pre-886)" >&2
}

# _gb_home_migrate_overlay_link SRC DEST
#   Move the symlink SRC to DEST, which must not exist yet. Returns 1 otherwise.
_gb_home_migrate_overlay_link() {
  local src="$1" dest="$2" target
  target="$(readlink -- "$src")"
  if [ -e "$dest" ] || [ -L "$dest" ]; then
    echo "migrate: $src is a symlink (to $target) and $dest already exists, so it is" \
      "not moved: move the contents of $target into $dest yourself, then remove $src" >&2
    return 1
  fi
  mkdir -p -- "$(dirname -- "$dest")" && mv -- "$src" "$dest" || {
    echo "migrate: could not move the symlink $src to $dest" >&2
    return 1
  }
  echo "migrate: moved the symlink $src (to $target) to $dest" >&2
}

# _gb_home_migrate_file OLD NEW
#   Move the file or symlink OLD to NEW, and print what happened: moved (NEW was
#   free), same (NEW already there and identical, OLD removed) or kept (NEW
#   already there and different, OLD kept as NEW.pre-886, said on a migrate:
#   line). Returns 1, saying so, when a move or removal fails.
_gb_home_migrate_file() {
  local old="$1" new="$2" keep
  if [ ! -e "$new" ] && [ ! -L "$new" ]; then
    mkdir -p -- "$(dirname -- "$new")" && mv -- "$old" "$new" || {
      echo "migrate: could not move $old to $new" >&2
      return 1
    }
    echo moved
  elif _gb_home_same_file "$old" "$new"; then
    rm -f -- "$old" || {
      echo "migrate: could not remove $old (the same as $new)" >&2
      return 1
    }
    echo same
  else
    keep="$new.pre-886"
    [ ! -e "$keep" ] && [ ! -L "$keep" ] || keep="$keep.$$"
    mv -- "$old" "$keep" || {
      echo "migrate: could not move $old to $keep" >&2
      return 1
    }
    echo "migrate: kept $old as $keep: it differs from $new; compare them, then" \
      "delete one" >&2
    echo kept
  fi
}

# _gb_home_same_file A B
#   Whether A and B are the same: two symlinks with one target, or two regular
#   files with the same bytes.
_gb_home_same_file() {
  if [ -L "$1" ] || [ -L "$2" ]; then
    [ -L "$1" ] && [ -L "$2" ] && [ "$(readlink -- "$1")" = "$(readlink -- "$2")" ]
  else
    cmp -s -- "$1" "$2"
  fi
}

# _gb_home_lists_old_overlay FILE
#   Whether FILE has a base_uris entry naming a local-space/overlay directory, in
#   any spelling of the home (the old AWS script wrote GB_HOME_DIR as given, so a
#   trailing slash or a relative path may appear).
_gb_home_lists_old_overlay() {
  grep -qE '^[[:space:]]*-[[:space:]]*file://.*/?local-space/overlay/?[[:space:]]*$' "$1"
}

# _gb_home_migrate_space_yaml HOME
#   Save HOME/local-space/space.yaml aside when a setup script wrote it, else keep
#   it, warning when it still lists the old overlay. The header names
#   scripts/setup-local-space.sh, the name of the setup script that wrote that
#   file, so that is the name matched.
_gb_home_migrate_space_yaml() {
  local y="$1/local-space/space.yaml" saved="$1/local-space.space.yaml.pre-886"
  [ -f "$y" ] || return 0
  if head -n 1 "$y" |
    grep -qE '^# Written by (scripts|recipes/granite-switch/skypilot/aws)/setup-local-space\.sh' &&
    _gb_home_lists_old_overlay "$y"; then
    [ ! -e "$saved" ] || saved="$saved.$$"
    mv -- "$y" "$saved" || {
      echo "migrate: could not move $y to $saved" >&2
      return 1
    }
    echo "migrate: moved $y, which a setup script wrote, to $saved: nothing reads it" \
      "now; copy any variables you added to it into the space you run, then delete it" >&2
  elif _gb_home_lists_old_overlay "$y"; then
    echo "migrate: warning: kept $y, which lists the old overlay; change that base to" \
      "file://$(gb_home_assets_dir "$1"), or its environments are not found" >&2
  else
    echo "migrate: kept $y: not one a setup script wrote, so move or remove it yourself" >&2
  fi
}

#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Render one environment template with a private parameter ("site") file, and
# write the result where gbserver's spaces find it.
#
# Environment templates in this repo hold no site values (hosts, accounts,
# paths): those are $${KEY} placeholders. Each developer keeps the values in a
# file outside the repo and runs this script to produce a usable
# environment.yaml. By default that goes into their GB home's
# configurations/assets/ (see scripts/gb-home.sh), which the shipped spaces read.
# The rendered file holds site values, so it never belongs in git.
#
# Usually run for you:
#   - make templated-envs (scripts/setup-templated-envs.sh) runs it once per
#     template in configurations/templates/environments/, writing
#     space://home/environments/<name>;
#   - run it directly for a one-off environment, e.g.
#       scripts/render-env.sh --template my-env.yaml --site ~/site.yaml --name mine
#     gives space://environments/skypilot-local/mine and sets ENVIRONMENT_URI to
#     that in ~/site.yaml.
#
# Usage:
#
#   scripts/render-env.sh --template T --site S --name NAME
#                         [--out DIR] [--env-key KEY] [--path P] [--extra-dir D]
#                         [--no-migrate]
#
#   --template T   the environment template; $${KEY} values and <% %> blocks,
#                  the gb CLI's build.yaml parameter syntax. gbserver's own
#                  {{ ... }} and {% %} templates are left as they are.
#   --site S       the site file: a flat YAML mapping of every site-specific
#                  value, kept outside the public repo (a private repo, or
#                  $GB_HOME/local-env/). The same file is later passed to
#                  `gb build start --param-file S`.
#   --name NAME    the environment's name, [a-z0-9][a-z0-9-]*
#   --out DIR      write DIR/P/environment.yaml instead, for a private repo
#                  backing a shared gbserver; GB_HOME is not touched
#   --env-key KEY  the site file key set to the environment's URI; default
#                  ENVIRONMENT_URI. "" leaves the site file untouched (it then
#                  need not be writable).
#   --path P       the environment's path in the space, which is also its URI:
#                  space://P. Default environments/skypilot-local/NAME. Relative,
#                  [A-Za-z0-9._-] segments, no '..'.
#   --extra-dir D  copy D's contents beside the rendered environment.yaml (for
#                  example an environment's own steps/), except D's own
#                  environment.yaml and example-parameters.yaml: D may be the
#                  template's own directory
#   --no-migrate   don't move an old GB home layout first (see below); for a
#                  caller that has already done so, as setup-templated-envs.sh
#
# Without --out it writes
#
#   $GB_HOME/configurations/assets/P/environment.yaml
#       T rendered with S; by default under a skypilot-local/ name so no shipped
#       environment shadows it (the spaces list the GB home's assets last; a P the
#       checkout also ships gets a warning)
#
# which configurations/spaces/local, the space `gbserver standalone` serves by
# default, reaches through its file://$GB_HOME/configurations/assets base. No
# space.yaml is written. A GB home still in the old $GB_HOME/local-space/ layout
# is first moved to the current one, each step reported (gb_home_migrate,
# scripts/gb-home.sh), unless --no-migrate is given.
#
# In both cases it sets KEY in S to space://P,
# leaving every other line of S as it was (scripts/set_site_key.py). A symlinked
# S is followed, so the link survives; a KEY whose value spans several lines, or
# that appears twice, is refused before anything is written.
#
# GB_HOME is $GB_HOME_DIR, or ~/.granite.build, made absolute as gbserver does
# (scripts/gb-home.sh). The Python used for rendering is
# $GB_PYTHON, else this checkout's .venv/bin/python, else python3; it must be
# able to import gbcli. The script reads no secret: the site file only names
# secrets. It is safe to re-run.
set -euo pipefail
umask 077

PROG="render-env"
die() {
  echo "$PROG: $*" >&2
  exit 1
}
warn() { echo "$PROG: warning: $*" >&2; }
usage() {
  cat >&2 <<EOF
usage: $0 --template T --site S --name NAME [--out DIR] [--env-key KEY]
       [--path P] [--extra-dir D] [--no-migrate]
EOF
  [ $# -eq 0 ] || echo "$PROG: $*" >&2
  exit 2
}

TEMPLATE="" SITE="" NAME="" OUT="" ENV_KEY="ENVIRONMENT_URI"
ENV_PATH="" EXTRA_DIR="" MIGRATE=1
HAVE_NAME=0
while [ $# -gt 0 ]; do
  case "$1" in
    --template | --site | --name | --out | --env-key | --path | --extra-dir)
      [ $# -ge 2 ] || usage "$1 needs a value"
      case "$1" in
        --template) TEMPLATE="$2" ;;
        --site) SITE="$2" ;;
        --name) NAME="$2" HAVE_NAME=1 ;;
        --out) OUT="$2" ;;
        --env-key) ENV_KEY="$2" ;;
        --path) ENV_PATH="$2" ;;
        --extra-dir) EXTRA_DIR="$2" ;;
      esac
      shift 2
      ;;
    --no-migrate)
      MIGRATE=0
      shift
      ;;
    --space-dir)
      die "--space-dir was removed (#886): no space.yaml is written any more;" \
        "run gbserver standalone, whose default space reads \$GB_HOME/configurations/assets"
      ;;
    -h | --help) usage ;;
    *) usage "unknown argument: $1" ;;
  esac
done
[ -n "$TEMPLATE" ] || usage "--template is required"
[ -n "$SITE" ] || usage "--site is required"
[ "$HAVE_NAME" -eq 1 ] || usage "--name is required"
[[ "$NAME" =~ ^[a-z0-9][a-z0-9-]*$ ]] ||
  die "--name '$NAME' is not a valid name: use [a-z0-9][a-z0-9-]*"
[ -z "$ENV_KEY" ] || [[ "$ENV_KEY" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] ||
  die "--env-key '$ENV_KEY' is not a valid key: use [A-Za-z_][A-Za-z0-9_]*, or \"\" for none"
ENV_PATH="${ENV_PATH:-environments/skypilot-local/$NAME}"
[[ "$ENV_PATH" =~ ^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$ ]] && [[ "/$ENV_PATH/" != *"/../"* ]] &&
  [[ "/$ENV_PATH/" != *"/./"* ]] || die "--path '$ENV_PATH' is not a plain relative path"
[ -z "$EXTRA_DIR" ] || [ -d "$EXTRA_DIR" ] || die "$EXTRA_DIR: no such directory"
[ -f "$TEMPLATE" ] || die "$TEMPLATE: no such template"
[ -f "$SITE" ] || die "$SITE: no such site file"
[ -z "$ENV_KEY" ] || [ -w "$SITE" ] || die "$SITE: not writable"

abspath() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
TEMPLATE="$(abspath "$TEMPLATE")"
SITE="$(abspath "$SITE")"

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
# Absolute, as gbserver expands it (a relative or quoted-~ GB_HOME_DIR included).
# shellcheck source=scripts/gb-home.sh
. "$HERE/gb-home.sh"
GB_HOME="$(gb_home_dir)"

if [ -n "${GB_PYTHON:-}" ]; then
  PY="$GB_PYTHON"
elif [ -x "$REPO/.venv/bin/python" ]; then
  PY="$REPO/.venv/bin/python"
else
  PY="python3"
fi
"$PY" -c 'import gbcli.utils.buildutil, gbcli.services.service_build' 2>/dev/null ||
  die "$PY cannot import gbcli; set GB_PYTHON to a Python with granite.build" \
    "installed, or run 'make venv' in $REPO"

URI="space://$ENV_PATH"

# 0. The site-file edit, checked before anything is written: a key line this
#    script cannot safely replace (a multi-line value, a duplicate key) refuses
#    the whole run, not just its last step.
RC=0
if [ -n "$ENV_KEY" ]; then
  "$PY" "$HERE/set_site_key.py" check "$SITE" "$ENV_KEY" "$URI" || RC=$?
fi
[ "$RC" -eq 0 ] || die "cannot set $ENV_KEY in $SITE; nothing written"

# 1. The environment: rendered into a scratch dir first, so a template that
#    fails to render leaves nothing behind, not even an empty directory.
SCRATCH="$(mktemp -d)"
trap 'rm -rf -- "$SCRATCH"' EXIT
RC=0
"$PY" "$HERE/render_env_template.py" "$TEMPLATE" "$SITE" "$SCRATCH/rendered.yaml" || RC=$?
[ "$RC" -eq 0 ] || die "could not render $TEMPLATE from $SITE; nothing written"

if [ -n "$OUT" ]; then
  mkdir -p "$OUT"
  OUT="$(cd "$OUT" && pwd)"
  DEST_DIR="$OUT/$ENV_PATH"
else
  if [ "$MIGRATE" -eq 1 ]; then
    gb_home_migrate "$GB_HOME" ||
      die "could not move the old GB home layout; see the migrate: lines above"
  fi
  A="$(gb_home_assets_dir "$GB_HOME")"
  mkdir -p "$A"
  chmod 700 "$A"
  DEST_DIR="$A/$ENV_PATH"
  gb_home_warn_shadowed "$ENV_PATH/environment.yaml"
fi
DEST="$DEST_DIR/environment.yaml"
mkdir -p "$DEST_DIR"
TMP="$(mktemp "$DEST_DIR/.environment.yaml.XXXXXX")"
{
  echo "# Rendered from $TEMPLATE"
  echo "# with $SITE;"
  echo "# written by scripts/render-env.sh; holds site values, keep it out of git."
  cat "$SCRATCH/rendered.yaml"
} >"$TMP"
chmod 600 "$TMP"
mv -f "$TMP" "$DEST"
# The companion files (e.g. the environment's own steps/), replacing any earlier
# copy so a file removed from inside one of them (e.g. a step under steps/) does not
# linger. Only the top-level entries D still has are replaced: one deleted from D
# altogether stays in the rendered directory until removed by hand. That doesn't
# arise while steps/ is the only companion entry.
if [ -n "$EXTRA_DIR" ]; then
  for entry in "$EXTRA_DIR"/* "$EXTRA_DIR"/.[!.]*; do
    [ -e "$entry" ] || continue
    case "$(basename "$entry")" in
      environment.yaml | example-parameters.yaml) continue ;;
    esac
    rm -rf -- "$DEST_DIR/$(basename "$entry")"
    cp -R "$entry" "$DEST_DIR/"
  done
fi

# 2. The site file: KEY set in place (a trailing comment kept), or appended;
#    every other byte kept. A symlinked site file keeps its link: the real file
#    is edited. The edit is re-parsed before the atomic replace.
RC=0
if [ -n "$ENV_KEY" ]; then
  "$PY" "$HERE/set_site_key.py" apply "$SITE" "$ENV_KEY" "$URI" || RC=$?
fi
[ "$RC" -eq 0 ] || die "could not set $ENV_KEY in $SITE; the environment was written, the site file was not"

echo "Set up environment $NAME from $TEMPLATE:"
echo "  environment  $DEST"
if [ -n "$ENV_KEY" ]; then
  echo "  site         $SITE: $ENV_KEY=$URI"
else
  echo "  uri          $URI"
fi
echo
if [ -n "$OUT" ]; then
  echo "Commit $OUT to the private repo your gbserver's space reads, then run a recipe:"
else
  echo "Then start gbserver (its default space reads $A) and run a recipe:"
  echo "  gbserver standalone"
fi
echo "  gb build start -f <recipe>/build.yaml --param-file $SITE"

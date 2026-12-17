#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Render the templated environments into the developer's GB home assets.
#
#   scripts/setup-templated-envs.sh --env-params-dir DIR
#
#   --env-params-dir DIR
#                   a directory of parameter files, paired one to one with the
#                   templates by name: DIR/<name>.yaml fills the template
#                   configurations/templates/environments/<name>/environment.yaml.
#                   <name>/example-parameters.yaml shows every key. Required, no
#                   default. Keep it out of this repo (e.g. in a private repo):
#                   the files name your hosts, users and paths. Secrets are named
#                   in them, never given.
#
# For each template <name>/environment.yaml with a parameter file, it runs
# scripts/render-env.sh to write
#
#   $GB_HOME/configurations/assets/home/environments/<name>/environment.yaml
#
# plus the rest of the template's directory (for example the environment's own
# steps/; not environment.yaml or example-parameters.yaml) beside it. Builds reference
# the result as space://home/environments/<name>. A template without a parameter
# file is skipped; a parameter file without a template is reported. The parameter
# files are only read. GB_HOME is $GB_HOME_DIR, or ~/.granite.build, made absolute
# as gbserver does (a leading ~ expanded, a relative path taken against the
# current directory; scripts/gb-home.sh). A GB home still in the old
# $GB_HOME/local-space/ layout is moved to the current one first, each step
# reported (gb_home_migrate). It is safe to re-run. See
# configurations/templates/environments/README.md.
#
# The location is fixed, not an option: the spaces reach it through their
# file://$GB_HOME/configurations/assets base, and the build tests' skip gate
# (test/libgbtest/templated_envs.py) checks the same path. To render somewhere
# else, set GB_HOME_DIR, which gbserver and the tests honor too.
set -euo pipefail
# Private by default, as render-env.sh: the migration below creates directories
# that hold site environments.
umask 077

PROG="setup-templated-envs"
die() {
  echo "$PROG: $*" >&2
  exit 1
}
warn() { echo "$PROG: warning: $*" >&2; }
usage() {
  echo "usage: $0 --env-params-dir DIR" >&2
  [ $# -eq 0 ] || echo "$PROG: $*" >&2
  exit 2
}

ENV_PARAMS_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --env-params-dir)
      [ $# -ge 2 ] || usage "$1 needs a value"
      ENV_PARAMS_DIR="$2"
      shift 2
      ;;
    -h | --help) usage ;;
    *) usage "unknown argument: $1" ;;
  esac
done
[ -n "$ENV_PARAMS_DIR" ] || usage "--env-params-dir is required"
[ -d "$ENV_PARAMS_DIR" ] || die "$ENV_PARAMS_DIR: no such directory"

HERE="$(cd "$(dirname "$0")" && pwd)"
TEMPLATES="$(cd "$HERE/.." && pwd)/configurations/templates/environments"
[ -d "$TEMPLATES" ] || die "$TEMPLATES: no templates directory"

# The one place the spaces and the tests look (see above): absolute, as gbserver
# expands it, so a relative or quoted-~ GB_HOME_DIR lands where they read.
# shellcheck source=scripts/gb-home.sh
. "$HERE/gb-home.sh"
GB_HOME="$(gb_home_dir)"
ASSETS="$(gb_home_assets_dir "$GB_HOME")"

rendered=() skipped=()
for template in "$TEMPLATES"/*/environment.yaml; do
  [ -e "$template" ] || continue
  dir="$(dirname "$template")"
  name="$(basename "$dir")"
  params="$ENV_PARAMS_DIR/$name.yaml"
  if [ ! -f "$params" ]; then
    skipped+=("$name")
    continue
  fi
  # Only once there is something to render, so a run that renders nothing (no
  # parameter file matches) leaves an old home as it is; and only once per run,
  # here, so render-env.sh is told not to.
  if [ ${#rendered[@]} -eq 0 ]; then
    gb_home_migrate "$GB_HOME" ||
      die "could not move the old GB home layout; see the migrate: lines above"
  fi
  "$HERE/render-env.sh" --template "$template" --site "$params" --name "$name" \
    --path "home/environments/$name" --env-key "" --extra-dir "$dir" --no-migrate \
    >/dev/null ||
    die "could not render $name from $params"
  rendered+=("$name")
done

for params in "$ENV_PARAMS_DIR"/*.yaml; do
  [ -e "$params" ] || continue
  name="$(basename "$params" .yaml)"
  [ -f "$TEMPLATES/$name/environment.yaml" ] ||
    warn "$params matches no template in $TEMPLATES; ignored"
done

if [ ${#rendered[@]} -eq 0 ]; then
  die "no parameter file in $ENV_PARAMS_DIR matches a template in $TEMPLATES"
fi
echo "Rendered into $ASSETS:"
for name in "${rendered[@]}"; do
  echo "  space://home/environments/$name"
done
for name in ${skipped[@]+"${skipped[@]}"}; do
  echo "  (skipped $name: no $ENV_PARAMS_DIR/$name.yaml)"
done

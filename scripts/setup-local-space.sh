#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# Turn a $${KEY}-templated SkyPilot environment and a private site file into a
# usable environment in a gbserver space.
#
#   scripts/setup-local-space.sh --template T --site S --name NAME
#                                [--space-dir DIR] [--out DIR] [--env-key KEY]
#                                [--path P] [--extra-dir D]
#                                [--hf-enterprise-org ORG]...
#
#   --template T   the environment template; $${KEY} values and <% %> blocks,
#                  the gb CLI's build.yaml parameter syntax. gbserver's own
#                  {{ ... }} and {% %} templates are left as they are.
#   --site S       the site file: a flat YAML mapping of every site-specific
#                  value, kept outside the public repo (a private repo, or
#                  $GB_HOME/local-env/). The same file is later passed to
#                  `gb build start --param-file S`.
#   --name NAME    the environment's name, [a-z0-9][a-z0-9-]*
#   --space-dir D  the standalone space to write to; default $GB_HOME/local-space
#   --out DIR      write DIR/environments/skypilot-local/NAME/environment.yaml
#                  instead, for a private repo backing a shared gbserver; GB_HOME
#                  and space.yaml are not touched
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
#   --hf-enterprise-org ORG
#                  a Hugging Face Enterprise org this space pushes to, added to
#                  the enterprise_organizations of a copy of this checkout's hf
#                  store, so gbserver creates repos there in a resource group;
#                  repeatable. The copy sits next to the environment (the
#                  overlay, or --out), so it applies to that space alone and the
#                  org is never named in the public store.yaml.
#
# Without --out it writes:
#
#   <space-dir>/overlay/P/environment.yaml
#       T rendered with S; by default under a skypilot-local/ name so it never
#       shadows a shipped environment
#   <space-dir>/overlay/assetstores/hf/store.yaml
#       only with --hf-enterprise-org: the hf store with those orgs added
#   <space-dir>/space.yaml
#       a standalone space: that overlay first, then this checkout's
#       configurations/assets, and the SKYPILOT_SLURM_ENVIRONMENT_URI variable the
#       eval recipes need (an existing one that lists the overlay is kept, with
#       a warning if it lacks that variable)
#
# and in both cases sets KEY in S to space://P,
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

PROG="setup-local-space"
die() {
  echo "$PROG: $*" >&2
  exit 1
}
warn() { echo "$PROG: warning: $*" >&2; }
usage() {
  cat >&2 <<EOF
usage: $0 --template T --site S --name NAME [--space-dir DIR] [--out DIR] [--env-key KEY]
       [--path P] [--extra-dir D] [--hf-enterprise-org ORG]...
EOF
  [ $# -eq 0 ] || echo "$PROG: $*" >&2
  exit 2
}

TEMPLATE="" SITE="" NAME="" SPACE_DIR="" OUT="" ENV_KEY="ENVIRONMENT_URI"
ENV_PATH="" EXTRA_DIR=""
HAVE_NAME=0
HF_ORGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --template | --site | --name | --space-dir | --out | --env-key | --path | --extra-dir | --hf-enterprise-org)
      [ $# -ge 2 ] || usage "$1 needs a value"
      case "$1" in
        --hf-enterprise-org) HF_ORGS+=("$2") ;;
        --template) TEMPLATE="$2" ;;
        --site) SITE="$2" ;;
        --name) NAME="$2" HAVE_NAME=1 ;;
        --space-dir) SPACE_DIR="$2" ;;
        --out) OUT="$2" ;;
        --env-key) ENV_KEY="$2" ;;
        --path) ENV_PATH="$2" ;;
        --extra-dir) EXTRA_DIR="$2" ;;
      esac
      shift 2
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
[ -z "$OUT" ] || [ -z "$SPACE_DIR" ] || die "--out and --space-dir exclude each other"
for ORG in ${HF_ORGS[@]+"${HF_ORGS[@]}"}; do
  # The Hub's namespace characters, not starting with a separator.
  [[ "$ORG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
    die "--hf-enterprise-org '$ORG' is not a Hugging Face org name"
done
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

# 1b. The hf store, only with --hf-enterprise-org: this checkout's store.yaml with
#     the orgs added to enterprise_organizations (case-insensitively, as gbserver
#     matches them), also rendered into the scratch dir first.
HF_STORE="$REPO/configurations/assets/assetstores/hf/store.yaml"
if [ ${#HF_ORGS[@]} -gt 0 ]; then
  RC=0
  "$PY" - "$HF_STORE" "$SCRATCH/hf-store.yaml" "${HF_ORGS[@]}" <<'PYEOF' || RC=$?
import sys
import yaml

src, dest, *orgs = sys.argv[1:]
with open(src, encoding="utf-8") as f:
    store = yaml.safe_load(f)
config = store.get("config") or {}
if "enterprise_organizations" not in config:
    sys.exit(f"{src} has no enterprise_organizations, so every org is already Enterprise")
listed = list(config["enterprise_organizations"] or [])
for org in orgs:
    if org.lower() not in {o.lower() for o in listed}:
        listed.append(org)
config["enterprise_organizations"] = listed
store["config"] = config
with open(dest, "w", encoding="utf-8") as f:
    yaml.safe_dump(store, f, sort_keys=False)
PYEOF
  [ "$RC" -eq 0 ] || die "could not extend $HF_STORE for --hf-enterprise-org; nothing written"
fi

if [ -n "$OUT" ]; then
  mkdir -p "$OUT"
  OUT="$(cd "$OUT" && pwd)"
  DEST_DIR="$OUT/$ENV_PATH"
else
  S="${SPACE_DIR:-$GB_HOME/local-space}"
  mkdir -p "$S"
  S="$(cd "$S" && pwd)"
  chmod 700 "$S"
  DEST_DIR="$S/overlay/$ENV_PATH"
fi
DEST="$DEST_DIR/environment.yaml"
mkdir -p "$DEST_DIR"
TMP="$(mktemp "$DEST_DIR/.environment.yaml.XXXXXX")"
{
  echo "# Rendered from $TEMPLATE"
  echo "# with $SITE;"
  echo "# written by scripts/setup-local-space.sh; holds site values, keep it out of git."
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

if [ ${#HF_ORGS[@]} -gt 0 ]; then
  HF_DEST_DIR="${OUT:-$S/overlay}/assetstores/hf"
  mkdir -p "$HF_DEST_DIR"
  TMP="$(mktemp "$HF_DEST_DIR/.store.yaml.XXXXXX")"
  {
    echo "# Written by scripts/setup-local-space.sh from $HF_STORE,"
    echo "# with --hf-enterprise-org ${HF_ORGS[*]}; names site orgs, keep it out of git."
    cat "$SCRATCH/hf-store.yaml"
  } >"$TMP"
  chmod 600 "$TMP"
  mv -f "$TMP" "$HF_DEST_DIR/store.yaml"
fi

# 2. The space: the overlay first, so its environments win.
if [ -z "$OUT" ]; then
  OVERLAY="file://$S/overlay"
  ASSETS="file://$REPO/configurations/assets"
  # The space variable the eval recipes take their environment from.
  SKYPILOT_SLURM_VAR=SKYPILOT_SLURM_ENVIRONMENT_URI
  SKYPILOT_SLURM_URI=space://home/environments/skypilot-slurm
  if [ ! -f "$S/space.yaml" ]; then
    TMP="$(mktemp "$S/.space.yaml.XXXXXX")"
    cat >"$TMP" <<EOF
# Written by scripts/setup-local-space.sh. A standalone space: the environments
# in the overlay, which hold your site values, win over the checkout's
# configurations/assets. Named public so it reads the space_secrets/public/
# secrets of the default standalone space.
name: public
secret_manager:
  type: local
  config: {}
base_uris:
  - $OVERLAY
  - $ASSETS
variables:
  # The eval recipes' environment, as in configurations/spaces/local.
  $SKYPILOT_SLURM_VAR: $SKYPILOT_SLURM_URI
EOF
    chmod 600 "$TMP"
    mv -f "$TMP" "$S/space.yaml"
    SPACE_NOTE="written"
  elif grep -qF -- "- $OVERLAY" "$S/space.yaml"; then
    SPACE_NOTE="kept (it already lists the overlay)"
    grep -qF -- "- $ASSETS" "$S/space.yaml" ||
      warn "$S/space.yaml does not list this checkout's assets, $ASSETS"
    grep -qE "^[[:space:]]+$SKYPILOT_SLURM_VAR:" "$S/space.yaml" ||
      warn "$S/space.yaml defines no $SKYPILOT_SLURM_VAR, which the eval recipes need:" \
        "add '$SKYPILOT_SLURM_VAR: $SKYPILOT_SLURM_URI' under its variables:"
  else
    SPACE_NOTE="NOT changed"
    warn "$S/space.yaml exists but does not list the overlay; left as is." \
      "Add '- $OVERLAY' as the first entry of its base_uris."
  fi
fi

# 3. The site file: KEY set in place (a trailing comment kept), or appended;
#    every other byte kept. A symlinked site file keeps its link: the real file
#    is edited. The edit is re-parsed before the atomic replace.
RC=0
if [ -n "$ENV_KEY" ]; then
  "$PY" "$HERE/set_site_key.py" apply "$SITE" "$ENV_KEY" "$URI" || RC=$?
fi
[ "$RC" -eq 0 ] || die "could not set $ENV_KEY in $SITE; the environment was written, the site file was not"

echo "Set up environment $NAME from $TEMPLATE:"
echo "  environment  $DEST"
[ ${#HF_ORGS[@]} -eq 0 ] || echo "  hf store     $HF_DEST_DIR/store.yaml: Enterprise ${HF_ORGS[*]}"
[ -n "$OUT" ] || echo "  space        $S/space.yaml: $SPACE_NOTE"
if [ -n "$ENV_KEY" ]; then
  echo "  site         $SITE: $ENV_KEY=$URI"
else
  echo "  uri          $URI"
fi
echo
if [ -n "$OUT" ]; then
  echo "Commit $OUT to the private repo your gbserver's space reads, then run a recipe:"
else
  echo "Then start gbserver on the space and run a recipe:"
  echo "  gbserver standalone --space-dir $S"
fi
echo "  gb build start -f <recipe>/build.yaml --param-file $SITE"

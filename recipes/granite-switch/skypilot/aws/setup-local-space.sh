#!/usr/bin/env bash
# One-time local setup for the granite-switch recipes on AWS (README.md, step 4).
#
#   recipes/granite-switch/skypilot/aws/setup-local-space.sh <region>
#
# Reads FS, your EFS file system id, from $GB_HOME/local-env/gb-shared-<region>.ids
# (README.md, step 2), looks up the GPU host AMI, and writes, all outside the repo:
#
#   $GB_HOME/configurations/assets/environments/skypilot-local/<name>/environment.yaml
#       environment-template.yaml (next to this script) with your EFS id, region
#       and host AMI; <name> is aws-gb-shared for us-east-1, aws-gb-shared-usw2
#       for us-west-2, aws-gb-shared-<region> otherwise
#   $GB_HOME/configurations/spaces/local/space.yaml
#       a standalone space: those assets first, then this checkout's
#       configurations/assets (an existing one that lists them is kept)
#   $GB_HOME/local-env/granite-switch.params
#       ENVIRONMENT_URI for `gb build start`; its other lines are kept
#
# The host AMI is the AWS Deep Learning Base GPU AMI for the region: without it an
# 8-GPU H200 instance does not see its GPUs (NVSwitch needs the DLAMI's NVIDIA
# Fabric Manager). The environment gives it to the GPU step types, so it always
# matches the environment's region. An AMI=ami-... line in the ids file pins one;
# otherwise one AWS call reads the latest from AWS's public SSM parameter, with
# the AWS CLI and $AWS_PROFILE (README.md, steps 1-2).
#
# GB_HOME is $GB_HOME_DIR, or ~/.granite.build, made absolute as gbserver does
# (scripts/gb-home.sh). A GB home still in the old $GB_HOME/local-space/ layout
# gets a notice saying how to move it; it is left as it is. The script reads no
# secret. It is safe to re-run; ENVIRONMENT_URI points at the region set up last.
set -euo pipefail
umask 077

die() {
  echo "setup-local-space: $*" >&2
  exit 1
}
warn() { echo "setup-local-space: warning: $*" >&2; }

# Temp files to remove on any exit, Ctrl-C included.
CLEANUP=()
cleanup() { [ ${#CLEANUP[@]} -eq 0 ] || rm -f "${CLEANUP[@]}"; }
trap cleanup EXIT
trap 'exit 130' INT TERM

# read_id KEY REGEX: the last KEY= value in $IDS, quotes stripped, or die if it is
# set but does not match REGEX. Prints nothing when KEY is absent.
read_id() {
  local value
  value="$(sed -n "s/^$1=//p" "$IDS" | tail -n 1 | tr -d "\"' \r")"
  [ -z "$value" ] || [[ "$value" =~ $2 ]] || die "$IDS: $1=$value is not $3"
  printf '%s' "$value"
}

[ $# -eq 1 ] || die "usage: $0 <region>   (for example us-east-1)"
REGION="$1"
[[ "$REGION" =~ ^[a-z]{2}(-gov)?-[a-z]+-[0-9]+$ ]] || die "not an AWS region: $REGION"

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
# shellcheck source=scripts/gb-home.sh
. "$REPO/scripts/gb-home.sh"
GB_HOME="$(gb_home_dir)"

# The ids file: gb-shared-<region>.ids, else the one *.ids file whose REGION= is
# <region>, whatever its name; the value may be quoted, as FS's may.
IDS="$GB_HOME/local-env/gb-shared-$REGION.ids"
if [ ! -f "$IDS" ]; then
  MATCHES="$(grep -lE "^REGION=[\"']?$REGION[\"']?[[:space:]]*\$" "$GB_HOME"/local-env/*.ids 2>/dev/null || true)"
  case "$(printf '%s' "$MATCHES" | grep -c .)" in
    0) die "no ids file for $REGION in $GB_HOME/local-env: create the EFS and record its ids first (README.md, step 2)" ;;
    1) IDS="$MATCHES" ;;
    *) die "several ids files for $REGION; keep one:"$'\n'"$MATCHES" ;;
  esac
fi
FS="$(read_id FS '^fs-[0-9a-f]{8,17}$' "an EFS file system id (fs-<hex>)")"
[ -n "$FS" ] || die "$IDS: FS=<missing> is not an EFS file system id (fs-<hex>)"

# The GPU host image: the AWS Deep Learning Base GPU AMI for this region. An AMI=
# line in the ids file pins one; otherwise AWS's public SSM parameter names the
# latest build.
SSM_AMI=/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id
AMI="$(read_id AMI '^ami-[0-9a-f]{8,17}$' "an AMI id (ami-<hex>)")"
if [ -n "$AMI" ]; then
  AMI_FROM="AMI= in $IDS"
else
  command -v aws >/dev/null ||
    die "no aws CLI on PATH to look up the Deep Learning Base GPU AMI for $REGION." \
      "Install it (README.md, What you need), or pin one with an AMI=ami-... line in $IDS."
  PROFILE_ARGS=()
  [ -z "${AWS_PROFILE:-}" ] || PROFILE_ARGS=(--profile "$AWS_PROFILE")
  PROFILE="profile ${AWS_PROFILE:-default}"
  # The CLI's stderr says why a lookup failed (expired login, wrong profile, no
  # ssm:GetParameter permission); keep it for the message rather than drop it.
  # The timeouts keep a network that drops AWS traffic from hanging the script.
  AWS_ERR="$(mktemp "${TMPDIR:-/tmp}/setup-local-space.XXXXXX")"
  CLEANUP+=("$AWS_ERR")
  AMI="$(aws ssm get-parameter --region "$REGION" --name "$SSM_AMI" \
    --query Parameter.Value --output text \
    --cli-connect-timeout 10 --cli-read-timeout 20 \
    ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} 2>"$AWS_ERR")" || AMI=""
  ERR_TEXT="$(head -c 600 "$AWS_ERR")"
  [[ "$AMI" =~ ^ami-[0-9a-f]{8,17}$ ]] ||
    die "could not look up the Deep Learning Base GPU AMI for $REGION with AWS $PROFILE (aws ssm get-parameter $SSM_AMI)${ERR_TEXT:+: $ERR_TEXT}." \
      "Check the AWS CLI and its credentials (set AWS_PROFILE to choose a profile), or pin one with an AMI=ami-... line in $IDS."
  AMI_FROM="$SSM_AMI, AWS $PROFILE"
fi

# One template for every region; the environment's name says which region its
# EFS is in (us-east-1 keeps the plain name the recipes default to).
case "$REGION" in
  us-east-1) NAME=aws-gb-shared ;;
  us-west-2) NAME=aws-gb-shared-usw2 ;;
  *) NAME="aws-gb-shared-$REGION" ;;
esac
SRC="$HERE/environment-template.yaml"
[ -f "$SRC" ] || die "$SRC not found: run this script from a granite.build checkout"
grep -q 'file_system_id: fs-REPLACE-ME$' "$SRC" || die "$SRC has no fs-REPLACE-ME placeholder"
grep -q 'host_image_id: AMI-REPLACE-ME' "$SRC" || die "$SRC has no AMI-REPLACE-ME placeholder"

# 1. The environment, with the EFS id, under a skypilot-local/ name so it never
#    shadows a shipped environment.
gb_home_legacy_notice "$GB_HOME"
S="$(gb_home_space_dir "$GB_HOME")"
A="$(gb_home_assets_dir "$GB_HOME")"
DEST_DIR="$A/environments/skypilot-local/$NAME"
DEST="$DEST_DIR/environment.yaml"
mkdir -p "$DEST_DIR" "$S"
chmod 700 "$GB_HOME/local-env" "$S" "$A"
TMP="$(mktemp "$DEST_DIR/.environment.yaml.XXXXXX")"
CLEANUP+=("$TMP")
{
  echo "# Written by recipes/granite-switch/skypilot/aws/setup-local-space.sh from"
  echo "# environment-template.yaml for $REGION. Holds your EFS id: keep it out of git."
  echo "# Host AMI: $AMI (from $AMI_FROM)."
  sed -e "s/fs-REPLACE-ME/$FS/" \
    -e "s/^name: .*/name: skypilot-local-$NAME/" \
    -e "s/AMI-REPLACE-ME/$AMI/g" \
    -e "s/REGION-REPLACE-ME/$REGION/g" "$SRC"
} >"$TMP"
grep -q "file_system_id: $FS\$" "$TMP" && grep -q "host_image_id: $AMI" "$TMP" &&
  ! grep -q "REPLACE-ME" "$TMP" ||
  die "could not fill in the EFS id, region and AMI in $DEST"
chmod 600 "$TMP"
mv "$TMP" "$DEST"

# 2. The space: the GB home's assets first, so its environments win.
HOME_ASSETS="file://$A"
ASSETS="file://$REPO/configurations/assets"
if [ ! -f "$S/space.yaml" ]; then
  cat >"$S/space.yaml" <<EOF
# Written by recipes/granite-switch/skypilot/aws/setup-local-space.sh. A
# standalone space: the environments in your GB home's assets, which hold your
# resource ids, win over the checkout's configurations/assets. Named public so it
# reads the space_secrets/public/ secrets of the default standalone space.
name: public
secret_manager:
  type: local
  config: {}
base_uris:
  - $HOME_ASSETS
  - $ASSETS
EOF
  SPACE_NOTE="written"
elif grep -qF -- "- $HOME_ASSETS" "$S/space.yaml"; then
  SPACE_NOTE="kept (it already lists the assets)"
  grep -qF -- "- $ASSETS" "$S/space.yaml" ||
    warn "$S/space.yaml does not list this checkout's assets, $ASSETS"
else
  SPACE_NOTE="NOT changed"
  warn "$S/space.yaml exists but does not list the assets $HOME_ASSETS; left as is." \
    "Add '- $HOME_ASSETS' as the first entry of its base_uris."
fi

# 3. The parameters file: ENVIRONMENT_URI replaced, other lines kept.
PARAMS="$GB_HOME/local-env/granite-switch.params"
URI="space://environments/skypilot-local/$NAME"
TMP="$(mktemp "$PARAMS.XXXXXX")"
CLEANUP+=("$TMP")
{
  if [ -f "$PARAMS" ]; then grep -v '^ENVIRONMENT_URI=' "$PARAMS" || true; fi
  echo "ENVIRONMENT_URI=$URI"
} >"$TMP"
mv "$TMP" "$PARAMS"

# 4. Environments written before the host AMI (no `host_image_id:`) still run the
#    GPU steps on SkyPilot's default AMI, where an 8-GPU H200 sees no GPUs.
for env_file in "$A"/environments/skypilot-local/aws-gb-shared*/environment.yaml; do
  [ -f "$env_file" ] && ! grep -q 'host_image_id: ami-' "$env_file" || continue
  env_name="$(basename "$(dirname "$env_file")")"
  env_region="$(sed -n 's/^ *region: *\([a-z0-9-]*\) *$/\1/p' "$env_file" | head -n 1)"
  case "$env_name" in
    aws-gb-shared) env_region="${env_region:-us-east-1}" ;;
    aws-gb-shared-usw2) env_region="${env_region:-us-west-2}" ;;
    *) env_region="${env_region:-${env_name#aws-gb-shared-}}" ;;
  esac
  warn "$env_name has no GPU host AMI: its GPU steps run on SkyPilot's default AMI," \
    "where an 8-GPU H200 sees no GPUs. Re-run: $0 $env_region"
done

cat <<EOF
Set up $REGION, with the EFS id from $IDS:
  environment  $DEST
  host AMI     $AMI (from $AMI_FROM)
  space        $S/space.yaml: $SPACE_NOTE
  parameters   $PARAMS: ENVIRONMENT_URI=$URI

Still to do by hand (this script never handles secrets; README.md, step 3):
  - the AWS key, as the secrets GB_AWS_ACCESS_KEY_ID and GB_AWS_SECRET_ACCESS_KEY;
  - an HF_TOKEN secret, if your data is in a private Hugging Face repo.
EOF
if ! grep -q '^SOURCE_DATA_URI=' "$PARAMS" || ! grep -q '^DATA_URI=' "$PARAMS"; then
  cat <<EOF
  - your data, as lines in $PARAMS:
      SOURCE_DATA_URI=<parquet dir>   for answerability-lora
      DATA_URI=<data root>            for answerability-sr
EOF
fi
cat <<EOF

Then start gbserver on the space and run a recipe:
  gbserver standalone --space-dir $S
  cd $HERE/answerability-lora
  gb build start -f build.yaml \$(sed 's/^/--param /' $PARAMS) --param RUN_ID=<unique>
EOF

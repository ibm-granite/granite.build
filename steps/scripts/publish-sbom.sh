#!/bin/sh

# SPDX-License-Identifier: Apache-2.0
#
# publish-sbom.sh <image-ref>
#
# Generate an SPDX 2.3 JSON SBOM of a published image with syft and attach it to the
# image's registry digest as an OCI referrer with oras (#948). The publish targets run
# it right after their push (steps/common.mk publish-image, steps/eval, steps/train/distill,
# autotunex publish-base-image); their sbom* targets run it alone, to retry.
#
#   1. resolve <image-ref> to the digest the registry serves (oras resolve), so the
#      SBOM is attached to exactly what was pushed. A digest that already has an SPDX
#      SBOM attached is left alone (exit 0): a retry after an attach that succeeded
#      must not add a second one, which readers could not tell apart;
#   2. save the image to a tar and scan the tar with syft, as the Makefiles already feed
#      trivy (no podman/docker socket in a container). The local image is used only when
#      it IS the pushed one, which spares a second download of a multi-GB image: its ID
#      is the pushed manifest's config digest (podman, docker's classic store; the
#      comparison `make test` makes) or the pushed digest itself (docker's containerd
#      image store). Otherwise (rebuilt under the same tag since, not local, or the IDs cannot
#      be compared) the pushed digest is pulled and that is scanned, then removed again.
#      A multi-platform index is refused; an index of one image plus attestations (what
#      `docker build` pushes from Docker's containerd image store) counts as that image;
#   3. keep a copy at $SBOM_DIR/<repository, / as _>/<tag or digest>.spdx.json;
#   4. oras attach --artifact-type application/spdx+json <repository>@<digest>. oras
#      uses the registry's referrers API when it has one, else the referrers tag scheme.
#
# Read it back: oras discover <image-ref>, then oras pull <repository>@<sbom-digest>.
#
# syft and oras run as containers pinned by digest (SYFT_IMAGE, ORAS_IMAGE), like the
# trivy and osv-scanner gates, so the result does not depend on what a host has installed.
#
# Environment:
#   DOCKER              container tool (default podman)
#   SYFT_IMAGE          syft image (default: the pin below)
#   ORAS_IMAGE          oras image (default: the pin below)
#   SCAN_CACHE          work dir for the image tar (default $HOME/.cache/gb-image-scan)
#   PLATFORM            platform of the pushed image, for the fallback pull (default
#                       linux/amd64, the Makefiles' default; they pass theirs)
#   SBOM_DIR            where the local copies go (default $SCAN_CACHE/sbom)
#   REGISTRY_USER and REGISTRY_PASSWORD
#                       when both set, oras logs in with them; the password goes to oras
#                       on stdin only, never on a command line
#   REGISTRY_AUTH_FILE  else the first auth file of: this, $XDG_RUNTIME_DIR/containers/auth.json,
#                       ~/.config/containers/auth.json, the docker config ($DOCKER_CONFIG/
#                       config.json, else ~/.docker/config.json; tried second, right after
#                       this one, when DOCKER is docker) that has a plain `auths` entry for
#                       the image (its repository, namespace or host). Only that one entry
#                       is passed on, as a temporary copy: a login kept in a credential
#                       helper cannot be read inside the oras container, so export
#                       REGISTRY_USER/REGISTRY_PASSWORD instead. With none, anonymous.
#   SBOM_CONTAINER_FLAGS extra `<docker> run` flags for the oras container (testing, e.g.
#                       --network host for a registry on localhost)
#   ORAS_FLAGS          extra oras flags (testing, e.g. --plain-http)
#
# Needs python3 on the host (to read the auth file and the pushed manifest).
#
# Exits 0 once the SBOM is attached, non-zero on any failure (nothing is attached unless
# every earlier step succeeded).
set -u

SYFT_PIN=ghcr.io/anchore/syft:v1.57.2@sha256:e97e20b6e6d1699c60296b66ab337941724f9bd06ac279d893eda89601fc4b2a
ORAS_PIN=ghcr.io/oras-project/oras:v1.4.0@sha256:5fabb4e523de1781443c227fca62782a51aeacd044413c07f54dc64935d7f013

DOCKER="${DOCKER:-podman}"
SYFT_IMAGE="${SYFT_IMAGE:-$SYFT_PIN}"
ORAS_IMAGE="${ORAS_IMAGE:-$ORAS_PIN}"
SCAN_CACHE="${SCAN_CACHE:-$HOME/.cache/gb-image-scan}"
SBOM_DIR="${SBOM_DIR:-$SCAN_CACHE/sbom}"
PLATFORM="${PLATFORM:-linux/amd64}"
SBOM_CONTAINER_FLAGS="${SBOM_CONTAINER_FLAGS:-}"
ORAS_FLAGS="${ORAS_FLAGS:-}"
MEDIA_TYPE=application/spdx+json

ref="${1:-}"
if [ -z "$ref" ] || [ "$#" -ne 1 ]; then
  echo "usage: publish-sbom.sh <image-ref>" >&2
  exit 2
fi

say() { echo "[sbom] $*"; }
die() { echo "[sbom] ERROR: $*" >&2; exit 1; }

# <repository>[:<tag>][@<digest>]; a port in the host (localhost:5000/x) is not a tag.
name="${ref%@*}"
pinned=""
[ "$name" != "$ref" ] && pinned="${ref##*@}"
last="${name##*/}"
tag=""
repo="$name"
case "$last" in
  *:*) tag="${last##*:}"; repo="${name%:*}" ;;
esac
[ -n "$tag" ] || [ -n "$pinned" ] || die "$ref names no tag or digest"

command -v python3 >/dev/null 2>&1 || die "python3 is required"
mkdir -p "$SCAN_CACHE" || die "cannot create $SCAN_CACHE"
work=$(mktemp -d "$SCAN_CACHE/sbom-work.XXXXXX") || die "cannot create a work dir under $SCAN_CACHE"
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT TERM

# ---- registry credentials for oras ---------------------------------------------------
auth_mode=anonymous
if [ -n "${REGISTRY_USER:-}" ] && [ -n "${REGISTRY_PASSWORD:-}" ]; then
  auth_mode=password
else
  mkdir -m 700 "$work/auth" || die "cannot create $work/auth"
  # try_auth_file <file>: if <file> has a login for the image, keep it and return 0.
  # Pass on ONE credential, the image's: the `auths` entry for its repository, its
  # namespace or its host (most specific first, as registry-tag-status.sh reads them;
  # `podman login quay.io/my-org` stores a namespace key), rewritten under the host,
  # the only key oras matches. Entries without a credential, credsStore and credHelpers
  # are dropped: they name programs the oras container does not have, and would fail
  # even an anonymous pull. A file that is unreadable or not the expected JSON counts
  # as having no match, so the next one is tried.
  try_auth_file() {
    [ -n "$1" ] && [ -f "$1" ] || return 1
    found=$(umask 077; python3 -I -c '
import json, sys
src, dst, name = sys.argv[1:4]
try:
    with open(src) as fh:
        data = json.load(fh)
except (OSError, ValueError):
    data = {}
auths = data.get("auths") if isinstance(data, dict) else None
host = name.split("/", 1)[0]
best, best_len = None, -1
for key, entry in (auths.items() if isinstance(auths, dict) else ()):
    if not (isinstance(key, str) and isinstance(entry, dict)
            and (entry.get("auth") or entry.get("identitytoken"))):
        continue
    k = key.split("://", 1)[-1].rstrip("/")
    if (name == k or name.startswith(k + "/")) and len(k) > best_len:
        best, best_len = entry, len(k)
if best:
    with open(dst, "w") as fh:
        json.dump({"auths": {host: best}}, fh)
print(1 if best else 0)
' "$1" "$work/auth/config.json" "$repo") || die "python3 failed reading the registry auth file $1"
    [ "$found" = 1 ] || return 1
    auth_mode=authfile
    say "registry credentials: $1"
  }
  docker_cfg="$HOME/.docker/config.json"
  [ -n "${DOCKER_CONFIG:-}" ] && docker_cfg="$DOCKER_CONFIG/config.json"
  podman_run="${XDG_RUNTIME_DIR:+$XDG_RUNTIME_DIR/containers/auth.json}"
  podman_cfg="$HOME/.config/containers/auth.json"
  if [ "$(basename "${DOCKER%% *}")" = docker ]; then
    try_auth_file "${REGISTRY_AUTH_FILE:-}" || try_auth_file "$docker_cfg" \
      || try_auth_file "$podman_run" || try_auth_file "$podman_cfg" || :
  else
    try_auth_file "${REGISTRY_AUTH_FILE:-}" || try_auth_file "$podman_run" \
      || try_auth_file "$podman_cfg" || try_auth_file "$docker_cfg" || :
  fi
fi

# oras "<subcommand words>" <args...>: run the pinned oras with the credentials chosen
# above. The subcommand is ONE argument ("manifest fetch") so that every flag follows
# all of its words: oras rejects `oras manifest --flag fetch`.
# The work dir is mounted read-only at /work (the working directory), which holds the
# auth copy (/work/auth/config.json) and, for attach, the SBOM.
oras() {
  sub="$1"; shift
  case "$auth_mode" in
    password)
      printf '%s' "$REGISTRY_PASSWORD" | $DOCKER run --rm -i $SBOM_CONTAINER_FLAGS -v "$work:/work:ro,Z" -w /work \
        "$ORAS_IMAGE" $sub $ORAS_FLAGS -u "$REGISTRY_USER" --password-stdin "$@" ;;
    authfile)
      $DOCKER run --rm $SBOM_CONTAINER_FLAGS -v "$work:/work:ro,Z" -w /work \
        "$ORAS_IMAGE" $sub $ORAS_FLAGS --registry-config /work/auth/config.json "$@" ;;
    *)
      $DOCKER run --rm $SBOM_CONTAINER_FLAGS -v "$work:/work:ro,Z" -w /work \
        "$ORAS_IMAGE" $sub $ORAS_FLAGS "$@" ;;
  esac
}

# ---- 1. the digest the registry serves -------------------------------------------------
if [ -n "$pinned" ]; then
  digest="$pinned"
else
  digest=$(oras resolve "$ref") || die "could not resolve $ref on its registry (is it pushed, and are you logged in?)"
  digest=$(printf '%s' "$digest" | tr -d '[:space:]')
fi
case "$digest" in
  sha256:*) ;;
  *) die "could not resolve $ref to a digest (got '$digest')" ;;
esac
hex="${digest#sha256:}"
case "$hex" in *[!0-9a-f]*) die "could not resolve $ref to a digest (got '$digest')" ;; esac
[ "${#hex}" -eq 64 ] || die "could not resolve $ref to a digest (got '$digest')"
say "$ref is $repo@$digest"

# Already has one? (`oras discover` reads the referrers API, or quay.io's referrers
# tag.) A check that fails stops here: attaching blind could add a duplicate.
oras discover --artifact-type "$MEDIA_TYPE" --format json --depth 1 "$repo@$digest" \
  > "$work/referrers.json" || die "could not list the SBOMs already attached to $repo@$digest"
existing=$(python3 -I -c '
import json, sys
try:
    with open(sys.argv[1]) as fh:
        refs = json.load(fh).get("referrers")
except (OSError, ValueError, AttributeError):
    sys.exit(1)
if not isinstance(refs, list):
    sys.exit(1)
print(" ".join(r.get("digest", "?") for r in refs
               if isinstance(r, dict) and r.get("artifactType") == sys.argv[2]))
' "$work/referrers.json" "$MEDIA_TYPE") || die "could not read the SBOMs already attached to $repo@$digest"
rm -f "$work/referrers.json"
if [ -n "$existing" ]; then
  say "$repo@$digest already has an SBOM attached ($existing); nothing to do"
  exit 0
fi

# ---- 2. scan the image -----------------------------------------------------------------
# manifest_of <ref>: what <ref>'s manifest is, on one line:
#   config <digest>             an image manifest, and its config digest
#   image <digest> <platform>   an index of ONE image plus only attestation manifests
#                               (what `docker build` pushes from Docker's containerd image
#                               store: provenance, platform unknown/unknown)
#   index                       any other index (multi-platform)
# or nothing when it cannot be read (and then says why, on stderr).
manifest_of() {
  if oras "manifest fetch" "$1" > "$work/manifest.json" 2> "$work/manifest.err"; then
    python3 -I -c '
import json, sys
try:
    with open(sys.argv[1]) as fh:
        m = json.load(fh)
except (OSError, ValueError):
    m = None
if not isinstance(m, dict):
    sys.exit(0)
if "manifests" in m or str(m.get("mediaType", "")).endswith((".index.v1+json", ".list.v2+json")):
    subs = m.get("manifests")
    def attestation(d):
        a = d.get("annotations") if isinstance(d, dict) else None
        return isinstance(a, dict) and a.get("vnd.docker.reference.type") == "attestation-manifest"
    images = [d for d in (subs if isinstance(subs, list) else []) if not attestation(d)]
    one = images[0] if len(images) == 1 and isinstance(images[0], dict) else {}
    p = one.get("platform") if isinstance(one.get("platform"), dict) else {}
    plat = "/".join(str(p[k]) for k in ("os", "architecture", "variant") if p.get(k))
    if isinstance(one.get("digest"), str) and one["digest"] and plat:
        print("image", one["digest"], plat)
    else:
        print("index")
else:
    c = m.get("config")
    if isinstance(c, dict) and isinstance(c.get("digest"), str) and c["digest"]:
        print("config", c["digest"])
' "$work/manifest.json" || :
  else
    say "could not read the manifest of $1 ($(tr '\n' ' ' < "$work/manifest.err")); comparing it with the local image is skipped" >&2
  fi
  rm -f "$work/manifest.json" "$work/manifest.err"
}

# The pushed image's config digest, to tell whether the local image is the pushed one.
# A multi-platform index is refused: one platform's SBOM attached to the whole index
# would misstate what the digest names. An index of one image and its attestations is
# that image: the SBOM describes it and is attached to the index digest (what the tag
# names), and the image must be of PLATFORM. A manifest that cannot be read only costs
# the comparison (the pushed digest is pulled and scanned), and says why.
config=""
info=$(manifest_of "$repo@$digest")
case "$info" in
  index) die "$repo@$digest is a multi-platform index; publish-sbom.sh attaches an SBOM to a single-platform image only" ;;
  "image "*)
    child="${info#image }"; child_platform="${child#* }"; child="${child%% *}"
    [ "$child_platform" = "$PLATFORM" ] \
      || die "$repo@$digest holds a $child_platform image, not $PLATFORM (set PLATFORM to match)"
    say "$repo@$digest is an index of one $PLATFORM image ($child) and its attestations; the SBOM describes that image"
    info=$(manifest_of "$repo@$child")
    case "$info" in "config "*) config="${info#config }" ;; esac ;;
  "config "*) config="${info#config }" ;;
esac
local_id=$($DOCKER image inspect --format '{{.Id}}' "$ref" 2>/dev/null) || local_id=""
local_id="sha256:${local_id#sha256:}"
pulled=""
if [ "$local_id" != "sha256:" ] && { [ "$local_id" = "$config" ] || [ "$local_id" = "$digest" ]; }; then
  scan_ref="$ref"
else
  if [ "$local_id" = "sha256:" ]; then
    say "$ref is not in local storage; pulling the pushed $repo@$digest"
  else
    say "the local $ref is not the pushed image (or cannot be compared to it); pulling $repo@$digest"
  fi
  # Note whether the pull is what brings it into local storage: only then is it removed
  # after the save (a multi-GB image left behind per retry would fill the disk).
  $DOCKER image inspect "$repo@$digest" >/dev/null 2>&1 || pulled=1
  $DOCKER pull --platform "$PLATFORM" "$repo@$digest" >/dev/null || die "could not pull $repo@$digest ($PLATFORM)"
  scan_ref="$repo@$digest"
fi
say "saving $scan_ref"
$DOCKER save -o "$work/image.tar" "$scan_ref" || die "could not save $scan_ref"
if [ -n "$pulled" ]; then
  # Never the image the local tag names (when the IDs could not be compared, it may be
  # the pushed one after all): `docker rmi <repo>@<digest>` deletes the image, tags and all.
  pulled_id=$($DOCKER image inspect --format '{{.Id}}' "$repo@$digest" 2>/dev/null) || pulled_id=""
  if [ -n "$pulled_id" ] && [ "sha256:${pulled_id#sha256:}" != "$local_id" ]; then
    if $DOCKER rmi "$repo@$digest" >/dev/null 2>&1; then
      say "removed the pulled $repo@$digest from local storage"
    else
      say "could not remove the pulled $repo@$digest from local storage; remove it by hand"
    fi
  fi
fi
say "syft: SPDX 2.3 JSON of $scan_ref"
$DOCKER run --rm --network=none -e SYFT_CHECK_FOR_APP_UPDATE=false -v "$work/image.tar:/scan/image.tar:ro,Z" "$SYFT_IMAGE" \
  scan docker-archive:/scan/image.tar -o spdx-json \
  --source-name "$repo" --source-version "${tag:-$digest}" > "$work/sbom.spdx.json" \
  || die "syft failed on $scan_ref"
rm -f "$work/image.tar"
grep -q '"spdxVersion"' "$work/sbom.spdx.json" || die "syft wrote no SPDX document for $scan_ref"

# ---- 3. the local copy -----------------------------------------------------------------
safe_repo=$(printf '%s' "$repo" | tr '/:' '__')
mkdir -p "$SBOM_DIR/$safe_repo" || die "cannot create $SBOM_DIR/$safe_repo"
copy="$SBOM_DIR/$safe_repo/${tag:-$hex}.spdx.json"
cp "$work/sbom.spdx.json" "$copy" || die "cannot write $copy"
say "local copy: $copy"

# ---- 4. attach it to the digest --------------------------------------------------------
say "attaching to $repo@$digest ($MEDIA_TYPE)"
oras attach --artifact-type "$MEDIA_TYPE" \
  "$repo@$digest" "sbom.spdx.json:$MEDIA_TYPE" \
  || die "oras could not attach the SBOM to $repo@$digest (pushing needs write access: log in, or export REGISTRY_USER/REGISTRY_PASSWORD)"
say "attached: oras discover $repo@$digest lists it"

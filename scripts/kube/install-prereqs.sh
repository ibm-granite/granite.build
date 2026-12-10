#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# install-prereqs.sh -- Install the host tools setup-kind.sh needs beyond docker.
#
# Run by `make kube-setup` before setup-kind.sh, so `make extended-tests-setup`
# (and a developer's `make kube-setup`) works without hand-installing anything,
# the way slurm-setup needs only docker:
#
#   * kind and kubectl, pinned and sha256-verified, into the repo venv's bin/ (no
#     sudo). The make targets activate the venv, so these shadow any other kind or
#     kubectl on PATH and every run uses the versions the tests are verified with.
#     KUBECTL_VERSION tracks the Kubernetes version of kind's default node image
#     (within kubectl's +/-1 minor skew); a venv kubectl also sidesteps Rancher
#     Desktop's kuberlr shim (see setup-kind.sh).
#   * socat and GNU netcat, which SkyPilot needs for `kubectl port-forward`,
#     only when missing: with apt-get on Linux (non-interactive sudo, as on CI
#     runners) or Homebrew on macOS. macOS's own /usr/bin/nc is BSD netcat, which
#     SkyPilot rejects, so it counts as missing there.
#
# Anything it cannot install is left for setup-kind.sh's prerequisite check,
# which fails with an install hint. docker is not installed here: it is part of
# a container toolchain the developer already chose.
#
# Usage:
#   bash scripts/kube/install-prereqs.sh
#
# Environment variables:
#   VENV - venv whose bin/ receives kind and kubectl (default: <repo>/.venv)

set -euo pipefail

# Bumping either version means updating all four of its checksums. (Each table is
# a case, not an associative array: macOS's /bin/bash is 3.2.)
KIND_VERSION=v0.33.0
# From the release's published kind-<os>-<arch>.sha256sum files.
kind_sha256() {
  case "$1" in
    linux-amd64) echo aee6151561422756b764a4ae28e7f44cda5af5a9eead3cc9985112b1de8d8e0d ;;
    linux-arm64) echo 20022bee6cfcd5086cb7234d218e3454e6090022f2a8f55d1fa7fcf42c3867a2 ;;
    darwin-amd64) echo 5a99f26f57246dc9319dd294803313197a0f34d33c525b3ea8b655db5916ece0 ;;
    darwin-arm64) echo 0c8c7dbe5e23594a198b786c4bc13dacc101fa6196b0cb0b23a1ca44e61f4b4f ;;
  esac
}

# kind v0.33.0's default node image is Kubernetes v1.37.0.
KUBECTL_VERSION=v1.37.4
# From https://dl.k8s.io/release/<version>/bin/<os>/<arch>/kubectl.sha256.
kubectl_sha256() {
  case "$1" in
    linux-amd64) echo dbb78632a3ce9f64c5dbe98bf4200d3063ef67f806745cdf95caf0e1497f4ca8 ;;
    linux-arm64) echo 266da77a984d697e61062c7e37ddfee81b95804913ea7e564a9188a04784d871 ;;
    darwin-amd64) echo c05ca5243893c412800aae8f5fbec76408775bc4df5bff20c0d174cc8a51f410 ;;
    darwin-arm64) echo 8d1fa50cc2f7d4bce004a0fd91c3e4d25cb4f8af4ba72c0ca2f6087c594b4e70 ;;
  esac
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${VENV:-${REPO_ROOT}/.venv}"

log() { echo "install-prereqs: $*"; }

# Print the host's <os>-<arch> (e.g. darwin-arm64), the key of the checksum tables.
# Returns 1, printing nothing, on a platform with no pinned binaries.
host_platform() {
  local os arch
  case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=darwin ;;
    *) return 1 ;;
  esac
  case "$(uname -m)" in
    x86_64 | amd64) arch=amd64 ;;
    arm64 | aarch64) arch=arm64 ;;
    *) return 1 ;;
  esac
  echo "${os}-${arch}"
}

# Download a binary, verify its sha256 and install it into ${VENV}/bin.
#   $1 - name to install as (e.g. kind)
#   $2 - download URL
#   $3 - expected sha256 hex digest
# Exits non-zero (set -e) on a download failure or checksum mismatch; nothing is
# installed then.
install_verified_binary() {
  local name="$1" url="$2" sha="$3" tmp
  tmp="$(mktemp)"
  curl -fsSL --connect-timeout 30 --max-time 600 -o "$tmp" "$url"
  if command -v sha256sum >/dev/null 2>&1; then
    echo "${sha}  ${tmp}" | sha256sum -c - >/dev/null
  else
    echo "${sha}  ${tmp}" | shasum -a 256 -c - >/dev/null
  fi
  install -m 0755 "$tmp" "${VENV}/bin/${name}"
  rm -f "$tmp"
}

# Install a pinned tool into ${VENV}/bin unless the pinned version is already there.
#   $1 - tool name (kind or kubectl)
#   $2 - pinned version (e.g. v0.33.0)
#   $3 - arguments that make the tool print its version (e.g. "version --client"),
#        word-split; the tool runs as "${VENV}/bin/<name>", quoted, so a venv path
#        with spaces (the default <repo>/.venv in such a clone) still works
#   $4 - grep -F pattern that command's output contains for the pinned version
#   $5 - download URL, with PLATFORM_OS / PLATFORM_ARCH placeholders
#   $6 - function mapping <os>-<arch> to the expected sha256
# Returns 1 if the venv does not exist; skips (returns 0) on unpinned platforms.
install_pinned() {
  local name="$1" version="$2" version_args="$3" pattern="$4" url="$5" sha_fn="$6"
  local platform url_resolved
  if ! platform="$(host_platform)"; then
    log "no pinned ${name} for $(uname -s)/$(uname -m); install ${name} yourself"
    return 0
  fi
  # shellcheck disable=SC2086  # version_args is a list of arguments, split on purpose
  if [ -x "${VENV}/bin/${name}" ] &&
    "${VENV}/bin/${name}" ${version_args} 2>/dev/null | grep -qF "$pattern"; then
    return 0
  fi
  if [ ! -d "${VENV}/bin" ]; then
    log "no venv at ${VENV}; run 'make venv' first"
    return 1
  fi
  url_resolved="${url//PLATFORM_OS/${platform%-*}}"
  url_resolved="${url_resolved//PLATFORM_ARCH/${platform#*-}}"
  log "installing ${name} ${version} (${platform}) into ${VENV}/bin"
  install_verified_binary "$name" "$url_resolved" "$("$sha_fn" "$platform")"
}

# ---- kind ----
install_kind() {
  install_pinned kind "$KIND_VERSION" "version" "kind ${KIND_VERSION} " \
    "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-PLATFORM_OS-PLATFORM_ARCH" \
    kind_sha256
}

# ---- kubectl ----
install_kubectl() {
  install_pinned kubectl "$KUBECTL_VERSION" "version --client" \
    "Client Version: ${KUBECTL_VERSION}" \
    "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/PLATFORM_OS/PLATFORM_ARCH/kubectl" \
    kubectl_sha256
}

# ---- socat + GNU netcat ----
# Same nc test as setup-kind.sh (and SkyPilot's check_port_forward_mode_dependencies).
gnu_nc_ok() {
  local rc=0 err
  command -v nc >/dev/null 2>&1 || return 1
  err="$(nc -h 2>&1 >/dev/null)" || rc=$?
  if [ "$rc" -eq 1 ] && printf '%s' "$err" | grep -qi apple; then
    return 1
  fi
  [ "$rc" -eq 0 ]
}

install_port_forward_tools() {
  local need_socat=0 need_nc=0
  socat -V >/dev/null 2>&1 || need_socat=1
  gnu_nc_ok || need_nc=1
  [ $((need_socat + need_nc)) -gt 0 ] || return 0

  case "$(uname -s)" in
    Linux)
      if command -v apt-get >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
        local pkgs=()
        [ "$need_socat" -eq 1 ] && pkgs+=(socat)
        # Ubuntu 24.04 has no `netcat` package candidate; netcat-openbsd's
        # `nc -h` exits 0, which SkyPilot's check accepts.
        [ "$need_nc" -eq 1 ] && pkgs+=(netcat-openbsd)
        log "installing ${pkgs[*]} with apt-get"
        sudo -n apt-get update -qq
        sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkgs[@]}"
      else
        log "socat/netcat missing and no non-interactive sudo apt-get; install them yourself"
      fi
      ;;
    Darwin)
      if command -v brew >/dev/null 2>&1; then
        local pkgs=()
        [ "$need_socat" -eq 1 ] && pkgs+=(socat)
        [ "$need_nc" -eq 1 ] && pkgs+=(netcat)
        log "installing ${pkgs[*]} with Homebrew"
        # Homebrew 7+ prompts before installing or upgrading dependencies
        # ("Do you want to proceed? [y/n]"); HOMEBREW_NO_ASK keeps setup
        # non-interactive. Older Homebrew ignores the variable, while the
        # equivalent --yes flag would be rejected there.
        HOMEBREW_NO_ASK=1 brew install "${pkgs[@]}"
      else
        log "socat/netcat missing and no Homebrew; install them yourself"
      fi
      ;;
  esac
}

install_kind
install_kubectl
install_port_forward_tools

#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Staged-binding-path guard for the openinstruct-rl step, called from step.yaml's
# setup: and run: blocks (baked into the image at /opt/openinstruct-rl/).
#
# Config-only checks are raise_error()s in step-template.yaml (they fail at step
# creation, before provisioning). What is left is only knowable on the node: the
# staged input paths and the service URLs bound from the rm-server and
# code-server steps. It runs in run: too, which a warm cluster reaches without a
# fresh setup.
#
# CONTRACT
#   openinstruct_rl_guard.sh --base-model <path> [--dataset <path-or-empty>]
#       [--chat-template <file-or-empty>] [--rm-url <url-or-empty>]
#       [--rm-token-file <path-or-empty>]
#       [--code-url <url-or-empty>] [--code-token-file <path-or-empty>]
set -euo pipefail
export LC_ALL=C

base_model=""
dataset=""
chat_template=""
rm_url=""
rm_token_file=""
code_url=""
code_token_file=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --base-model)    base_model="$2";    shift 2 ;;
    --dataset)       dataset="$2";       shift 2 ;;
    --chat-template) chat_template="$2"; shift 2 ;;
    --rm-url)        rm_url="$2";        shift 2 ;;
    --rm-token-file) rm_token_file="$2"; shift 2 ;;
    --code-url)      code_url="$2";      shift 2 ;;
    --code-token-file) code_token_file="$2"; shift 2 ;;
    *) echo "openinstruct-rl: ERROR openinstruct_rl_guard.sh: unknown option '$1'." >&2; exit 1 ;;
  esac
done

fail() { echo "openinstruct-rl: ERROR $*" >&2; exit 1; }

# A misspelled binding name is preserved, not raised, at render time, so it
# arrives as literal "{{ ... }}". A real staged path or URL never contains braces.
check_rendered() {
  case $2 in
    *'{{'*|*'{%'*) fail "$1 still contains an unrendered Jinja expression: '$2' (misspelled binding name?)." ;;
  esac
}

[ -n "$base_model" ] || fail "no base model: bind the target input 'base_model' (hf:// uri or a prior-step binding)."
check_rendered base_model "$base_model"
[ -d "$base_model" ] || fail "base_model '${base_model}' is not a directory on this node."
[ -f "$base_model/config.json" ] || fail "base_model '${base_model}' has no config.json; it is not a Hugging Face model directory."

if [ -n "$dataset" ]; then
  check_rendered dataset "$dataset"
  [ -e "$dataset" ] || fail "dataset '${dataset}' does not exist on this node."
fi

if [ -n "$chat_template" ]; then
  check_rendered chat_template_path "$chat_template"
  # The trainer runs from the open-instruct checkout, not this directory.
  case $chat_template in
    /*) ;;
    *) fail "chat_template_path '${chat_template}' is not an absolute path." ;;
  esac
  [ -f "$chat_template" ] || fail "chat_template_path '${chat_template}' is not a file on this node."
fi

for pair in "rm_url:$rm_url" "code_url:$code_url"; do
  name="${pair%%:*}" url="${pair#*:}"
  [ -n "$url" ] || continue
  check_rendered "$name" "$url"
  case $url in
    http://?*|https://?*) ;;
    *) fail "${name} '${url}' is not an http(s) URL; bind it to the service step's ${name%_url}_url output (its .state)." ;;
  esac
done

# A service's token file: written 0600 by the rm-server or code-server step on
# shared storage, so it must be readable here (same user) and hold a token. Each
# server refuses requests without its token, so a URL needs its token file.
# check_token <prefix: rm|code> <url> <token file> <step>
check_token() {
  local name="$1_token_file" url="$2" file="$3" step="$4"
  if [ -n "$file" ]; then
    check_rendered "$name" "$file"
    [ -n "$url" ] || fail "${name} is set but $1_url is not; bind both to the same ${step} target."
    case $file in
      /*) ;;
      *) fail "${name} '${file}' is not an absolute path; bind it to the ${step} step's ${name} output (its .state)." ;;
    esac
    [ -f "$file" ] || fail "${name} '${file}' is not a file on this node (is the ${step}'s workdir on storage this node shares?)."
    [ -r "$file" ] || fail "${name} '${file}' is not readable by $(id -un)."
    [ -s "$file" ] || fail "${name} '${file}' is empty."
  elif [ -n "$url" ]; then
    fail "$1_url is set but ${name} is not; bind both to the same ${step} target."
  fi
}
check_token rm "$rm_url" "$rm_token_file" rm-server
check_token code "$code_url" "$code_token_file" code-server

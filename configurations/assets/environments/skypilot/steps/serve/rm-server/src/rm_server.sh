#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Start the openinstruct-rl image's rm_server.py as service.sh's server command,
# behind a bearer token.
#
# This script writes a fresh random token to a 0600 file,
# <token-dir>/rm-server.<random>.token, on storage the trainer's node shares
# (default: this run's $GB_BUILD_WORKDIR), and passes the file to rm_server.py,
# which refuses
# every request but GET /health without `Authorization: Bearer <token>`. It prints
# the FILE's path, never the token, as `GB_ARTIFACT_ID:rm_token_file
# GB_ARTIFACT_STATE:<path>`; the trainer binds it, and the patched reward-model
# verifiers in the openinstruct-rl image send the token. The random part of the
# name keeps two rm-server targets of one build (one token directory) apart.
#
# The server runs as a child, not exec'd, so the token file is removed when it
# ends. On TERM or INT the file goes first, then the signal is passed on:
# rm_server.py read the token at startup, and service.sh KILLs the whole group,
# this script included, if the server outlasts its grace.
#
# CONTRACT
#   rm_server.sh --app <rm_server.py> [--token-dir <dir>] -- <rm_server.py args>
#   --token-dir: where the token file goes (empty or absent: $GB_BUILD_WORKDIR);
#   it must be on storage the trainer's node sees.
#   env RM_SERVER_PYTHON  the interpreter (default: python on PATH)
set -u

app=""
token_dir="${GB_BUILD_WORKDIR:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --app)       app="$2"; shift 2 ;;
    --token-dir) [ -z "$2" ] || token_dir="$2"; shift 2 ;;  # empty = the default
    --) shift; break ;;
    *) echo "rm-server: FATAL: rm_server.sh: unknown option '$1'" >&2; exit 1 ;;
  esac
done

token_file=""
fatal() {
  echo "rm-server: FATAL: $*" >&2
  [ -z "$token_file" ] || rm -f "$token_file"
  exit 1
}

[ -n "$app" ] && [ -f "$app" ] || fatal "--app '${app}' is not a file"
[ -n "$token_dir" ] || fatal "no token directory: pass --token-dir, or run where GB_BUILD_WORKDIR is set"
case $token_dir in /*) ;; *) fatal "--token-dir must be an absolute path, got '${token_dir}'" ;; esac
py="${RM_SERVER_PYTHON:-$(command -v python || true)}"
[ -n "$py" ] && [ -x "$py" ] || fatal "no python interpreter found (set RM_SERVER_PYTHON)"

child=""
finish() {
  [ -z "$token_file" ] || rm -f "$token_file"
  exit "$1"
}
on_signal() {
  [ -z "$token_file" ] || rm -f "$token_file"
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child"
  fi
  finish "$1"
}
trap 'on_signal 143' TERM
trap 'on_signal 130' INT

# The token: 32 random bytes, written 0600 before anything else can see the file.
mkdir -p "$token_dir" 2>/dev/null || true
[ -d "$token_dir" ] || fatal "cannot make the token directory ${token_dir}"
name="$("$py" -c 'import secrets; print(secrets.token_hex(8))')" || fatal "cannot generate a file name"
[ -n "$name" ] || fatal "cannot generate a file name"
path="${token_dir%/}/rm-server.${name}.token"
token="$("$py" -c 'import secrets; print(secrets.token_urlsafe(32))')" || fatal "cannot generate a token"
[ -n "$token" ] || fatal "cannot generate a token"
# noclobber: the redirection opens with O_EXCL, so it never writes through
# something put at that path first.
( umask 077 && set -C && printf '%s\n' "$token" > "$path" ) || fatal "cannot write ${path}"
token_file="$path"
unset token
# Its own line: the monitor narrows a line to the first marker it matches.
echo "GB_ARTIFACT_ID:rm_token_file GB_ARTIFACT_STATE:${token_file}"

"$py" "$app" --token-file "$token_file" "$@" &
child=$!
rc=0; wait "$child" || rc=$?
finish "$rc"

#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Start Open-Instruct's code-execution server (open_instruct.code_utils.api, from
# the openinstruct-rl image) as service.sh's server command, behind a bearer token.
#
# The API has no authentication of its own, and it runs code. So this script
# writes a fresh random token to a 0600 file, <token-dir>/code-server.token, on
# storage the trainer's node shares (default: this run's $GB_BUILD_WORKDIR), and
# serves code_server_app:app, upstream's app behind a middleware that refuses every
# request but GET /health without `Authorization: Bearer <token>`. It prints the
# FILE's path, never the token, as `GB_ARTIFACT_ID:code_token_file
# GB_ARTIFACT_STATE:<path>`; the trainer binds it and the patched CodeVerifier in
# the openinstruct-rl image sends the token. The file is removed when the server
# ends.
#
# The server runs model-written Python as this job's user. Open-Instruct's
# reliability_guard is NOT a sandbox (its own docstring says so), so this wrapper
# narrows what that code can reach:
#   * a fresh scratch directory as cwd, HOME and TMPDIR: the server writes its test
#     cache under its cwd, and nothing lands in the image or on shared storage by
#     default;
#   * an empty environment (env -i) apart from PATH, HOME, TMPDIR, PYTHONPATH, the
#     token file's path and a few Python settings, so tokens in the job's
#     environment (HF_TOKEN, cloud credentials) are not readable;
#   * an address-space cap (ulimit -v) on the server and every test process it
#     forks, so a runaway program cannot take the node's memory.
# It does not hide the filesystem the container mounts: see USAGE.md, "Security".
#
# uvicorn runs as a child, not exec'd, so the token file and a scratch directory
# this script made are removed when the server ends; TERM and INT are passed on.
#
# CONTRACT
#   code_server.sh --host <addr> --port <port> [--workers <n>|0] [--memory-mb <n>|0]
#       [--scratch <dir>] [--app-dir <dir>] [--token-dir <dir>]
#   --app-dir: the Open-Instruct checkout (default $OPEN_INSTRUCT_HOME, which the
#   image sets), put on sys.path by uvicorn so the import does not depend on cwd.
#   --token-dir: where code-server.token goes (empty or absent: $GB_BUILD_WORKDIR); it must
#   be on storage the consumer's node sees.
#   --workers 0 = the CPUs this job may use (nproc); --memory-mb 0 = no cap.
#   env CODE_SERVER_PYTHON  the interpreter (default: python on PATH)
set -u

host=""
port=""
workers=0
memory_mb=0
scratch=""
app_dir="${OPEN_INSTRUCT_HOME:-/opt/open-instruct}"
token_dir="${GB_BUILD_WORKDIR:-}"
src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --host)      host="$2";      shift 2 ;;
    --port)      port="$2";      shift 2 ;;
    --workers)   workers="$2";   shift 2 ;;
    --memory-mb) memory_mb="$2"; shift 2 ;;
    --scratch)   scratch="$2";   shift 2 ;;
    --app-dir)   app_dir="$2";   shift 2 ;;
    --token-dir) [ -z "$2" ] || token_dir="$2"; shift 2 ;;  # empty = the default
    *) echo "code-server: FATAL: code_server.sh: unknown option '$1'" >&2; exit 1 ;;
  esac
done

# Once finish is defined (below), a fatal error also removes what this script made.
fatal() {
  echo "code-server: FATAL: $*" >&2
  if [ "$(type -t finish)" = function ]; then finish 1; fi
  exit 1
}

[ -n "$host" ] || fatal "--host is required"
case $port in ''|*[!0-9]*) fatal "--port must be a number, got '${port}'" ;; esac
case $workers in ''|*[!0-9]*) fatal "--workers must be a whole number (0 = nproc), got '${workers}'" ;; esac
case $memory_mb in ''|*[!0-9]*) fatal "--memory-mb must be a whole number of MiB (0 = no cap), got '${memory_mb}'" ;; esac

[ -f "$src_dir/code_server_app.py" ] || fatal "no code_server_app.py next to code_server.sh (${src_dir})"
[ -n "$token_dir" ] || fatal "no token directory: pass --token-dir, or run where GB_BUILD_WORKDIR is set"
case $token_dir in /*) ;; *) fatal "--token-dir must be an absolute path, got '${token_dir}'" ;; esac
[ -f "$app_dir/open_instruct/code_utils/api.py" ] || fatal "no open_instruct/code_utils/api.py under ${app_dir}"
app_dir="$(cd "$app_dir" && pwd)"

py="${CODE_SERVER_PYTHON:-$(command -v python || true)}"
[ -n "$py" ] && [ -x "$py" ] || fatal "no python interpreter found (set CODE_SERVER_PYTHON)"

[ "$workers" -gt 0 ] || workers="$(nproc)"

made_scratch=""
if [ -z "$scratch" ]; then
  scratch="$(mktemp -d "${TMPDIR:-/tmp}/code-server-XXXXXX")" || fatal "cannot make a scratch directory"
  made_scratch=1
fi
mkdir -p "$scratch" || fatal "cannot make the scratch directory ${scratch}"
cd "$scratch" || fatal "cannot enter the scratch directory ${scratch}"

if [ "$memory_mb" -gt 0 ]; then
  ulimit -v $(( memory_mb * 1024 )) || fatal "cannot cap the address space at ${memory_mb} MiB"
fi

child=""
token_file=""
finish() {
  cd / || true
  [ -z "$token_file" ] || rm -f "$token_file"
  [ -z "$made_scratch" ] || rm -rf "$scratch"
  exit "$1"
}
# TERM for either signal: a background child of a non-interactive shell starts
# with SIGINT ignored, and uvicorn shuts down gracefully on TERM.
on_signal() {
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
token_file="${token_dir%/}/code-server.token"
token="$("$py" -c 'import secrets; print(secrets.token_urlsafe(32))')" || fatal "cannot generate a token"
[ -n "$token" ] || fatal "cannot generate a token"
rm -f "$token_file"
# noclobber: the redirection opens with O_EXCL, so it never writes through
# something put at that path after the rm.
( umask 077 && set -C && printf '%s\n' "$token" > "$token_file" ) || { token_file=""; fatal "cannot write ${token_dir%/}/code-server.token"; }
unset token
# Its own line: the monitor narrows a line to the first marker it matches.
echo "GB_ARTIFACT_ID:code_token_file GB_ARTIFACT_STATE:${token_file}"

echo "code-server: ${workers} workers, scratch ${scratch}, address space $( [ "$memory_mb" -gt 0 ] && echo "capped at ${memory_mb} MiB per process" || echo "uncapped")"
env -i \
  PATH="$(dirname "$py"):/usr/local/bin:/usr/bin:/bin" \
  HOME="$scratch" \
  TMPDIR="$scratch" \
  LANG=C.UTF-8 \
  PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$app_dir" \
  CODE_SERVER_TOKEN_FILE="$token_file" \
  "$py" -m uvicorn code_server_app:app --app-dir "$src_dir" \
    --host "$host" --port "$port" --workers "$workers" &
child=$!
rc=0; wait "$child" || rc=$?
finish "$rc"

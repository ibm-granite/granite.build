#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Start Open-Instruct's code-execution server (open_instruct.code_utils.api, from
# the openinstruct-rl image) as service.sh's server command.
#
# The server runs model-written Python as this job's user. Open-Instruct's
# reliability_guard is NOT a sandbox (its own docstring says so), so this wrapper
# narrows what that code can reach:
#   * a fresh scratch directory as cwd, HOME and TMPDIR: the server writes its test
#     cache under its cwd, and nothing lands in the image or on shared storage by
#     default;
#   * an empty environment (env -i) apart from PATH, HOME, TMPDIR and a few Python
#     settings, so tokens in the job's environment (HF_TOKEN, cloud credentials)
#     are not readable;
#   * an address-space cap (ulimit -v) on the server and every test process it
#     forks, so a runaway program cannot take the node's memory.
# It does not hide the filesystem the container mounts: see USAGE.md, "Security".
#
# uvicorn runs as a child, not exec'd, so a scratch directory this script made is
# removed when the server ends; TERM and INT are passed on to it.
#
# CONTRACT
#   code_server.sh --host <addr> --port <port> [--workers <n>|0] [--memory-mb <n>|0]
#       [--scratch <dir>] [--app-dir <dir>]
#   --app-dir: the Open-Instruct checkout (default $OPEN_INSTRUCT_HOME, which the
#   image sets), put on sys.path by uvicorn so the import does not depend on cwd.
#   --workers 0 = the CPUs this job may use (nproc); --memory-mb 0 = no cap.
#   env CODE_SERVER_PYTHON  the interpreter (default: python on PATH)
set -u

host=""
port=""
workers=0
memory_mb=0
scratch=""
app_dir="${OPEN_INSTRUCT_HOME:-/opt/open-instruct}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --host)      host="$2";      shift 2 ;;
    --port)      port="$2";      shift 2 ;;
    --workers)   workers="$2";   shift 2 ;;
    --memory-mb) memory_mb="$2"; shift 2 ;;
    --scratch)   scratch="$2";   shift 2 ;;
    --app-dir)   app_dir="$2";   shift 2 ;;
    *) echo "code-server: FATAL: code_server.sh: unknown option '$1'" >&2; exit 1 ;;
  esac
done

fatal() { echo "code-server: FATAL: $*" >&2; exit 1; }

[ -n "$host" ] || fatal "--host is required"
case $port in ''|*[!0-9]*) fatal "--port must be a number, got '${port}'" ;; esac
case $workers in ''|*[!0-9]*) fatal "--workers must be a whole number (0 = nproc), got '${workers}'" ;; esac
case $memory_mb in ''|*[!0-9]*) fatal "--memory-mb must be a whole number of MiB (0 = no cap), got '${memory_mb}'" ;; esac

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
finish() {
  cd / || true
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

echo "code-server: ${workers} workers, scratch ${scratch}, address space $( [ "$memory_mb" -gt 0 ] && echo "capped at ${memory_mb} MiB per process" || echo "uncapped")"
env -i \
  PATH="$(dirname "$py"):/usr/local/bin:/usr/bin:/bin" \
  HOME="$scratch" \
  TMPDIR="$scratch" \
  LANG=C.UTF-8 \
  PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  "$py" -m uvicorn open_instruct.code_utils.api:app --app-dir "$app_dir" \
    --host "$host" --port "$port" --workers "$workers" &
child=$!
rc=0; wait "$child" || rc=$?
finish "$rc"

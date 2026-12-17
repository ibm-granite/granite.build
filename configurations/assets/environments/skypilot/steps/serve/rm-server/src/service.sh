#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# The SERVICE lifecycle the rm-server and code-server steps share (each ships its
# own copy in src/; a test holds them equal). It starts an HTTP server in the
# background, waits for it to answer, publishes its URL as a mem:// value, and
# then holds the allocation until something ends it.
#
#   1. Print `GB_ARTIFACT_ID:cluster_name GB_ARTIFACT_STATE:<cluster>` (the
#      teardown target's input), on its own line.
#   2. Resolve the node's address the way the distill rollout server does
#      (/etc/hosts, then getent), and start the server command with @ADDR@ and
#      @PORT@ replaced in its argv. Background, not exec: the URL is published
#      only after the server answers.
#   3. Poll http://ADDR:PORT<health-path> until it answers 2xx, failing if the
#      server dies first (kill -0) or the timeout passes.
#   4. Remove a stop file left by an earlier attempt, then print
#      `GB_ARTIFACT_ID:<url-id> GB_ARTIFACT_STATE:http://ADDR:PORT`. A consumer
#      target cannot dispatch before that binding resolves, so the dependency graph
#      is the health gate.
#   5. Hold. EVERY way out exits non-zero (the server died, the lifetime cap, the
#      stop file, a signal), so a dead server is never recorded SUCCESS and handed
#      to a retried consumer. A normal end is the teardown target: gbserver records
#      the cluster as torn down on purpose before downing it, and the monitor ends
#      the target SUCCESS whatever this script's status.
#
# CONTRACT
#   service.sh --name <label> --url-id <output> --port <port>
#       [--health-path /health] [--health-timeout <s>] [--health-poll <s>]
#       [--max-lifetime <s>] [--stop-file <path>] [--stop-poll <s>]
#       -- <server command, with @ADDR@ and @PORT@>
#   env SERVICE_PYTHON  the interpreter for the health probe (default python)
#   env GB_SKYPILOT_CLUSTER_NAME  set by gbserver's launcher
set -u

name="service"
url_id=""
port=""
health_path="/health"
health_timeout=1800
health_poll=10
max_lifetime=0
stop_file=""
stop_poll=30
while [ "$#" -gt 0 ]; do
  case "$1" in
    --name)           name="$2";           shift 2 ;;
    --url-id)         url_id="$2";         shift 2 ;;
    --port)           port="$2";           shift 2 ;;
    --health-path)    health_path="$2";    shift 2 ;;
    --health-timeout) health_timeout="$2"; shift 2 ;;
    --health-poll)    health_poll="$2";    shift 2 ;;
    --max-lifetime)   max_lifetime="$2";   shift 2 ;;
    --stop-file)      stop_file="$2";      shift 2 ;;
    --stop-poll)      stop_poll="$2";      shift 2 ;;
    --)               shift; break ;;
    *) echo "${name}: FATAL: service.sh: unknown option '$1'" >&2; exit 1 ;;
  esac
done

fatal() { echo "${name}: FATAL: $*" >&2; exit 1; }

[ -n "$url_id" ] || fatal "--url-id is required"
case $url_id in *[!a-z0-9_]*) fatal "--url-id must be a lowercase identifier, got '${url_id}'" ;; esac
case $port in ''|*[!0-9]*) fatal "--port must be a number, got '${port}'" ;; esac
[ "$port" -ge 1 ] && [ "$port" -le 65535 ] || fatal "--port must be 1-65535, got ${port}"
for v in "health-timeout:$health_timeout" "health-poll:$health_poll" "stop-poll:$stop_poll"; do
  case ${v#*:} in ''|*[!0-9]*|0) fatal "--${v%%:*} must be a positive number of seconds, got '${v#*:}'" ;; esac
done
case $max_lifetime in ''|*[!0-9]*) fatal "--max-lifetime must be a whole number of seconds (0 = no cap), got '${max_lifetime}'" ;; esac
case $health_path in /*) ;; *) fatal "--health-path must start with /, got '${health_path}'" ;; esac
[ "$#" -gt 0 ] || fatal "no server command after --"
py="${SERVICE_PYTHON:-python}"

# 1. The cluster name, for the teardown target. Its own line: the monitor narrows a
# line to the first marker it matches, so two markers must never share one.
echo "GB_ARTIFACT_ID:cluster_name GB_ARTIFACT_STATE:${GB_SKYPILOT_CLUSTER_NAME:-unknown}"

# 2. The address a consumer in ANOTHER allocation can reach. Loopback entries are
# skipped: Debian and Ubuntu images often map the hostname to 127.0.1.1.
host="$(hostname)"
not_loopback='$1 !~ /^127\./ && $1 != "::1" {print $1; exit}'
addr="$(grep -w "$host" "${SERVICE_HOSTS_FILE:-/etc/hosts}" 2>/dev/null | awk "$not_loopback")"
[ -n "$addr" ] || addr="$(getent ahostsv4 "$host" 2>/dev/null | awk "$not_loopback")"
[ -n "$addr" ] || addr="$host"

cmd=()
for a in "$@"; do
  a="${a//@ADDR@/$addr}"
  cmd+=("${a//@PORT@/$port}")
done
# The signal traps go up before the server starts, so a cancel during a long model
# load stops the server too instead of orphaning it.
server_pid=""
watchdog_pid=""
stop_watch_pid=""
# The watchdogs' flags live in a private directory (mktemp -d makes it 0700), so
# nothing can be put at their paths first; it is removed on every exit.
flag_dir="$(mktemp -d)" || fatal "cannot make a temporary directory"
trap 'rm -rf "$flag_dir"' EXIT
reaped_flag="${flag_dir}/reaped"
stopped_flag="${flag_dir}/stopped"
# stop_server: TERM, wait up to SERVICE_KILL_GRACE seconds (default 30; a server
# cleans up on TERM), then KILL, so a server stuck loading its model never keeps
# the GPU after this script returns. Both go to the server's process group (it is
# started as its own job, below), so a wrapper's children (rm_server.sh's python,
# uvicorn's workers) are never orphaned.
kill_grace="${SERVICE_KILL_GRACE:-30}"
case $kill_grace in ''|*[!0-9]*) fatal "SERVICE_KILL_GRACE must be a whole number of seconds, got '${kill_grace}'" ;; esac
stop_server() {
  [ -n "$server_pid" ] || return 0
  kill -TERM -- "-${server_pid}" 2>/dev/null || true
  local waited=0
  while kill -0 -- "-${server_pid}" 2>/dev/null && [ "$waited" -lt "$kill_grace" ]; do
    sleep 1; waited=$(( waited + 1 ))
  done
  kill -KILL -- "-${server_pid}" 2>/dev/null || true
}
on_signal() {
  echo "${name}: FATAL: received $1; stopping the server. Unless the teardown target sent it, this target fails." >&2
  [ -z "$watchdog_pid" ] || kill "$watchdog_pid" 2>/dev/null || true
  [ -z "$stop_watch_pid" ] || kill "$stop_watch_pid" 2>/dev/null || true
  stop_server
  exit "$2"
}
trap 'on_signal SIGTERM 143' TERM
trap 'on_signal SIGINT 130' INT

# nap <s>: sleep in a way the caller's TERM interrupts (a subshell killed while in a
# plain `sleep` leaves the sleep running, holding the job's stdout open).
nap() {
  sleep "$1" &
  local s=$!
  trap 'kill "$s" 2>/dev/null; exit 0' TERM
  wait "$s"
}

echo "${name}: serving on ${addr}:${port}"
# Job control on for this one start: the server gets its own process group, whose
# id is its pid (the shell sets it before the exec), so stop_server can signal it
# with everything it started.
set -m
"${cmd[@]}" &
server_pid=$!
set +m

# 3. Readiness, with a death check: the server is a direct child, so kill -0 is
# authoritative.
url="http://${addr}:${port}"
start=$(date +%s)
deadline=$(( start + health_timeout ))
while :; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    rc=0; wait "$server_pid" || rc=$?
    stop_server  # the leader is gone; nothing it started outlives this script
    fatal "the server exited with ${rc} before answering ${health_path}"
  fi
  if "$py" -c "
import sys, urllib.request
try:
    urllib.request.urlopen(sys.argv[1], timeout=5)
except Exception:
    sys.exit(1)
" "${url}${health_path}" 2>/dev/null; then
    break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    stop_server
    fatal "the server did not answer ${health_path} within ${health_timeout}s"
  fi
  sleep "$health_poll" & wait $!  # wait, so a TERM is handled at once
done

# 4. Publish.
if [ -n "$stop_file" ] && [ -e "$stop_file" ]; then
  echo "${name}: removing the stale stop file ${stop_file}"
  rm -f "$stop_file"
fi
echo "${name}: healthy after $(( $(date +%s) - start ))s"
echo "GB_ARTIFACT_ID:${url_id} GB_ARTIFACT_STATE:${url}"

# 5. Hold.
echo "${name}: holding the allocation until the teardown target ends it"
if [ "$max_lifetime" -gt 0 ]; then
  echo "${name}: lifetime cap ${max_lifetime}s armed"
  (
    nap "$max_lifetime"
    if kill -0 "$server_pid" 2>/dev/null; then
      : > "$reaped_flag"
      stop_server
    fi
  ) &
  watchdog_pid=$!
fi
if [ -n "$stop_file" ]; then
  echo "${name}: stopping if ${stop_file} appears (checked every ${stop_poll}s)"
  (
    while kill -0 "$server_pid" 2>/dev/null; do
      if [ -e "$stop_file" ]; then
        awk 'NF{printf "%s%s", s, $0; s="; "}' "$stop_file" > "$stopped_flag" 2>/dev/null || : > "$stopped_flag"
        stop_server
        break
      fi
      nap "$stop_poll"
    done
  ) &
  stop_watch_pid=$!
fi
rc=0; wait "$server_pid" || rc=$?
[ -z "$watchdog_pid" ] || kill "$watchdog_pid" 2>/dev/null || true
[ -z "$stop_watch_pid" ] || kill "$stop_watch_pid" 2>/dev/null || true
# The leader is gone, but its group may not be: it exited on its own, or on a
# watchdog's TERM, and killing that watchdog above can cut its stop_server short
# before the KILL. stop_server again, from this shell (it returns at once when the
# group is empty), so nothing the server started outlives this script.
stop_server
if [ -f "$stopped_flag" ]; then
  reason="$(cat "$stopped_flag")"
  rm -f "$stopped_flag" "$reaped_flag"
  fatal "the stop file appeared (${reason:-no reason given}); the server is stopped"
fi
if [ -f "$reaped_flag" ]; then
  rm -f "$reaped_flag"
  fatal "lifetime cap of ${max_lifetime}s reached; releasing the allocation. Nothing tore this server down in time: check whether the consumer target failed."
fi
echo "${name}: FATAL: the server exited (rc=${rc}) before the teardown target ended it" >&2
[ "$rc" -ne 0 ] || rc=1
exit "$rc"

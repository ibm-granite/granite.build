#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# The lm-engine-pretrain entry point: one node's share of one pretraining job.
#
# Every input arrives as an environment variable, exported by the step template's
# `run:` block from `config` (see step-template.yaml); nothing is parsed from argv,
# so the same script serves the manifest and data-check phases, a single-node
# run and a multi-node torchrun. SkyPilot runs it once per node, with its own
# SKYPILOT_NODE_RANK.
#
# Read from the template:
#   TRAIN_DIR             the build-stable training directory (config.train_dir)
#   LME_PHASE             "train" | "data-check" | "manifest"
#   LME_MANIFEST_JSON     config.manifest, as JSON (the manifest phase only,
#                         which reads nothing else below but AWS_*)
#   LME_KNOBS_JSON        config.lme, as JSON
#   LME_RUNGS             config.ckpt_rungs, comma-separated
#   LME_EMIT              "true" to run the rank-0 checkpoint watcher
#   LME_WATCH_INTERVAL    the watcher's poll interval, in seconds
#   LME_RESUME_SRC        config.resume_from_checkpoint_dir ("" = auto-detect)
#   LME_REQUIRE_PROGRESS  "true" to fail an attempt that trained nothing
#   GB_ATTEMPT_TOKEN      a token that CHANGES on every attempt of the build
#   LME_COS_STREAM        "1" when config.lme.cos_stream is on (unset otherwise)
#   AWS_ENDPOINT_URL      config.cos_endpoint, when COS streaming is on, and
#                         always in the manifest phase
#   AWS_REGION            config.cos_region, likewise
#   (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY come from the build's declared
#   secrets, never from the template.)
#
# Read from the environment, with a default:
#   SKYPILOT_NODE_RANK / _NUM_NODES / _NUM_GPUS_PER_NODE / _NODE_IPS  the topology
#   NODE_NAME                   the node name, for the log file name (default:
#                               hostname)
#   LME_DECISION_WAIT_SECONDS   how long a worker waits for rank 0's resume
#                               decision (default 600). An operations and test
#                               knob; the template does not set it.
#   LME_SRC_DIR                 the image's lm-engine source tree (default
#                               /app/src, its WORKDIR). The trainer runs from here,
#                               because lm-engine resolves relative knobs such as
#                               param_groups (configs/param-groups/mup.yml) against
#                               the working directory, and SkyPilot starts the task
#                               somewhere else. A test knob; the template does not
#                               set it.
#   SLURM_JOB_ID                prefixes this job's COS cache under cos_cache_dir
#                               (<job>.<attempt token>.node<rank>; off SLURM just
#                               <attempt token>.node<rank>)
#   LME_COS_CACHE_MIN_KB        the free space, in KB, the COS cache's filesystem
#                               must have (default 25000000, above the ~18 GB a
#                               node caches at the default knobs). An operations
#                               and test knob; the template does not set it.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# -I: the run's working directory holds the step's file mounts, and an isolated
# interpreter cannot import a module out of it. resume.py puts its own directory
# back on sys.path for the one sibling import it needs.
PY=(python -I)

RANK="${SKYPILOT_NODE_RANK:-0}"
NNODES="${SKYPILOT_NUM_NODES:-1}"
GPUS="${SKYPILOT_NUM_GPUS_PER_NODE:-1}"
# SKYPILOT_NODE_IPS is newline-joined and rank-ordered, so its first line is
# rank 0's address, already an IP.
MADDR="$(printf '%s\n' "${SKYPILOT_NODE_IPS:-127.0.0.1}" | head -n1)"

echo "lm-engine: node_rank=$RANK nnodes=$NNODES gpus=$GPUS master=$MADDR node=${NODE_NAME:-$(hostname)}"

if [ "$LME_PHASE" = manifest ]; then
  # Before everything train needs (TRAIN_DIR, the attempt token, the knobs):
  # the template exports none of it for this phase. The output is the manifest
  # directory itself, registered only once cos_manifest.py has written it (its
  # manifest.json last), as data-check registers its own below. A failing build
  # exits here with the builder's status, under set -e, and registers nothing.
  OUT="$("${PY[@]}" -c 'import json,os; v=json.loads(os.environ["LME_MANIFEST_JSON"]).get("out_dir"); v=str("" if v is None else v).strip(); print(v.rstrip("/") or v)')"
  if [ -z "$OUT" ]; then
    echo "lm-engine: the manifest phase needs config.manifest.out_dir" >&2
    exit 1
  fi
  "${PY[@]}" "$HERE/cos_manifest.py" --config "$LME_MANIFEST_JSON"
  echo "GB_ARTIFACT_ID:manifest GB_ARTIFACT_PATH:$OUT"
  exit 0
fi

TOKEN="${GB_ATTEMPT_TOKEN:?GB_ATTEMPT_TOKEN is exported by the step template}"
mkdir -p "$TRAIN_DIR/logs"

if [ "$LME_PHASE" = data-check ]; then
  # Not `exec`: the artifact line must follow a successful check. A binding is the
  # only thing that orders two targets, and an output exists only once its
  # workload has printed GB_ARTIFACT_ID for it -- so without this line a recipe
  # that orders `train` after a `data-check` target would never dispatch `train`.
  # data_check.py stays free of the marker: it is a plain checker, and emitting
  # gbserver's protocol is this launch script's job (as for `checkpoint` below).
  "${PY[@]}" "$HERE/data_check.py" --knobs "$LME_KNOBS_JSON"
  echo "GB_ARTIFACT_ID:data_check GB_ARTIFACT_PATH:$TRAIN_DIR"
  exit 0
fi

# The source tree the trainer runs from (LME_SRC_DIR above). Checked before the
# resume decision, so a wrong image fails before rank 0 writes anything.
LME_SRC="${LME_SRC_DIR:-/app/src}"
if [ ! -d "$LME_SRC" ]; then
  echo "lm-engine: source tree $LME_SRC does not exist; is this the lm-engine image?" >&2
  exit 1
fi
# Upstream train.py (still on main) records the commit at every checkpoint save as
# Repo(Path(__file__).parents[1]) -- the lm_engine/ package, not the clone -- and
# GitPython does not search parent directories, so the first save dies with
# InvalidGitRepositoryError. A gitfile in the package pointing at the clone's
# .git is what GitPython (and git) follow for submodules and worktrees. Until a
# patch lands in the image, write it here, and refuse an image without .git now
# rather than at the first save, after the allocation has been paid for.
if [ ! -d "$LME_SRC/.git" ]; then
  echo "lm-engine: $LME_SRC has no .git; lm-engine records the commit_id at every checkpoint save" >&2
  exit 1
fi
if [ ! -e "$LME_SRC/lm_engine/.git" ]; then
  printf 'gitdir: %s/.git\n' "$LME_SRC" > "$LME_SRC/lm_engine/.git"
fi

# ── the COS cache ─────────────────────────────────────────────────────────────
# cos_cache_dir is node-local scratch that other jobs share, and the trainer's
# COSParquetHandler only evicts its own shards beyond cos_keep, never the
# directory. So each job caches in a subdirectory of its own -- two jobs on one
# node, or a retry onto a node the last attempt left dirty, never read each
# other's shards -- and removes it on every exit path. Created and sized here, so
# a full or unwritable disk fails before rank 0 writes a decision, not as a
# loader error once the allocation has been paid for.
#
# A SIGKILL (or a preemption that ends in one) runs no trap, so such a job
# leaves its subdirectory behind; nothing sweeps those yet.
COS_BASE=""
CACHE=""
WATCH=""
remove_cache() {
  # Only the per-job subdirectory, never the shared base it lives under. A
  # failed removal is a warning: it must never turn a run's status into rm's.
  [ -n "$CACHE" ] && [ "$CACHE" != "$COS_BASE" ] || return 0
  rm -rf -- "$CACHE" ||
    echo "lm-engine: warning: could not remove the COS cache $CACHE" >&2
}
# The checkpoint watcher's release (below); a no-op until it is started.
release_watcher() {
  [ -n "$WATCH" ] || return 0
  : > "$STOP" 2>/dev/null || true
  wait "$WATCH" 2>/dev/null || true
  WATCH=""
}
# A shell has one EXIT trap, so this one does both. It saves the status the
# script is exiting with and exits with it again, so nothing the cleanup runs
# (under set -e, a failing command would exit the trap early) can change it.
on_exit() {
  local rc=$?
  set +e
  release_watcher
  remove_cache
  exit "$rc"
}
if [ "${LME_COS_STREAM:-}" = 1 ]; then
  COS_BASE="$("${PY[@]}" -c 'import json,os; print(json.loads(os.environ["LME_KNOBS_JSON"]).get("cos_cache_dir") or "")')"
  if [ -z "$COS_BASE" ]; then
    echo "lm-engine: cos_stream is on, so cos_cache_dir must be set" >&2
    exit 1
  fi
  # Unique per job (SLURM_JOB_ID, when there is one), per attempt (the token
  # changes on every retry) and per node (two ranks may share a node's disk).
  CACHE="${COS_BASE%/}/${SLURM_JOB_ID:+$SLURM_JOB_ID.}$TOKEN.node$RANK"
  # Before the mkdir: a failure anywhere after it still removes the directory.
  trap on_exit EXIT
  if ! mkdir -p "$CACHE"; then
    echo "lm-engine: cannot create the COS cache $CACHE" >&2
    exit 1
  fi
  avail_kb="$(df -Pk "$CACHE" | awk 'NR == 2 { print $4 }')"
  need_kb="${LME_COS_CACHE_MIN_KB:-25000000}"
  if [ "${avail_kb:-0}" -lt "$need_kb" ]; then
    echo "lm-engine: the COS cache $CACHE has ${avail_kb:-0} KB available; it needs $need_kb KB" >&2
    exit 1
  fi
  echo "lm-engine: COS cache $CACHE (available ${avail_kb} KB)"
  # render_config.py copies the knob into the dataset's class_args, so this is
  # the directory the trainer caches in.
  LME_KNOBS_JSON="$("${PY[@]}" -c 'import json,os,sys; k=json.loads(os.environ["LME_KNOBS_JSON"]); k["cos_cache_dir"]=sys.argv[1]; print(json.dumps(k))' "$CACHE")"
  export LME_KNOBS_JSON
fi

# ── the resume decision ───────────────────────────────────────────────────────
# Rank 0 decides and writes the decision file (atomically); every rank then reads
# it, so no two ranks can disagree about whether this attempt resumes — a split
# decision hangs in the first collective instead of failing.
#
# The decision file is per ATTEMPT: retry_workload relaunches into the same
# builds/<build>/runs/<targetrun> workdir, and this file lives under the
# build-stable train_dir, so a fixed name would let a previous attempt's decision
# be read as this one's.
#
# The state file is per BUILD, deliberately: resume.py compares this attempt's
# progress against the previous attempt's (--require-progress), so its baseline
# must outlive an attempt. It sits in train_dir because that is the lineage it
# describes — a recipe pointed at a fresh train_dir is a fresh run and must start
# with no baseline, and a train_dir that is deleted takes its baseline with it.
DECISION="$TRAIN_DIR/.resume-decision.$TOKEN.json"
STATE="$TRAIN_DIR/.resume-state.json"
if [ "$RANK" = 0 ]; then
  "${PY[@]}" "$HERE/resume.py" --train-dir "$TRAIN_DIR" --resume-src "$LME_RESUME_SRC" \
    --world-size "$((NNODES * GPUS))" --require-progress "$LME_REQUIRE_PROGRESS" \
    --state-file "$STATE" --out "$DECISION"
fi
WAIT_SECONDS="${LME_DECISION_WAIT_SECONDS:-600}"
waited=0
while [ ! -s "$DECISION" ] && [ "$waited" -lt "$WAIT_SECONDS" ]; do
  sleep 1
  waited=$((waited + 1))
done
if [ ! -s "$DECISION" ]; then
  echo "lm-engine: no resume decision at $DECISION after ${WAIT_SECONDS}s" >&2
  exit 1
fi

# ── the lm-engine config ──────────────────────────────────────────────────────
# Per node, not one shared file: render_config.py writes with a plain truncating
# open(), so every node writing one path on the shared filesystem would race.
# The inputs are identical, so the rendered files are too; they are kept for
# diagnosis. A non-empty "error" in the decision is fatal here, on every rank.
CONFIG="$TRAIN_DIR/configs/lme_config.$TOKEN.node$RANK.yml"
mkdir -p "$TRAIN_DIR/configs"
"${PY[@]}" "$HERE/render_config.py" --knobs "$LME_KNOBS_JSON" --train-dir "$TRAIN_DIR" \
  --num-nodes "$NNODES" --gpus-per-node "$GPUS" --decision "$DECISION" --out "$CONFIG"
echo "===== $CONFIG ====="
cat "$CONFIG"

# ── the checkpoint watcher ────────────────────────────────────────────────────
# Rank 0 only, and only when the recipe asked for mid-run artifacts: the watcher
# prints a GB_ARTIFACT_ID line per rung on stdout, which is what makes gbserver
# dispatch the matching export target while training continues.
#
# The watcher stops when the stop file appears. Touching it only on the success
# path would leave it polling until the job was killed, so it is released from an
# EXIT trap as well: every exit path, including a failed trainer and a SIGTERM.
# The watcher is waited for, never killed — its last sweep is what emits a rung
# that completed just before the trainer exited.
STOP="$TRAIN_DIR/.train-exited.$TOKEN"
trap on_exit EXIT

if [ "$RANK" = 0 ] && [ "$LME_EMIT" = true ]; then
  "${PY[@]}" "$HERE/ckpt_watch.py" --train-dir "$TRAIN_DIR" --rungs "$LME_RUNGS" \
    --interval "$LME_WATCH_INTERVAL" --stop-file "$STOP" &
  WATCH=$!
  echo "lm-engine: watching $TRAIN_DIR for rungs '$LME_RUNGS' every ${LME_WATCH_INTERVAL}s (pid $WATCH)"
fi

# ── the trainer ───────────────────────────────────────────────────────────────
# SLURM's pyxis/enroot injects the NVIDIA driver libraries at launch, after the
# image's ld.so.cache was built, so the cache has no libcuda.so and Triton's
# driver discovery (`ldconfig -p` first) fails with "libcuda.so cannot found!".
# No image can fix this (pyxis bypasses ENTRYPOINT); the eval and distill steps
# refresh the cache the same way. Harmless where the cache is already current.
ldconfig 2>/dev/null || true
# A subshell, so only torchrun moves: every path it is handed is absolute.
set +e
(cd "$LME_SRC" && exec torchrun --nnodes="$NNODES" --node_rank="$RANK" \
  --nproc_per_node="$GPUS" --rdzv_backend=c10d --rdzv_endpoint="$MADDR:29500" \
  -m lm_engine.training.train --config "$CONFIG") \
  2>&1 | tee "$TRAIN_DIR/logs/node${RANK}-${NODE_NAME:-$(hostname)}.log"
rc=${PIPESTATUS[0]}
set -e
release_watcher

[ "$rc" = 0 ] || exit "$rc"
# `if`, not `[ "$RANK" = 0 ] && echo`: as the last command of a `set -e` script
# the test's own status would become the script's, so every worker would "fail".
if [ "$RANK" = 0 ]; then
  echo "GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:$TRAIN_DIR"
fi

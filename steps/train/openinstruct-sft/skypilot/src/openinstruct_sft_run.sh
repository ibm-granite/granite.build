#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# SPDX-License-Identifier: Apache-2.0
#
# Run-phase entrypoint for the openinstruct-sft step (baked into the image at
# /opt/openinstruct-sft/). step.yaml computes the VALUES with Jinja and passes
# them as argv; this script does the shell: GPU count, a fresh staging dir,
# ClearML on/off, `accelerate launch finetune.py`, the swap into output_path, and
# the step's two stdout markers.
#
# CONTRACT
#   openinstruct_sft_run.sh --base-model <dir> --output-id <id> --output-path <dir>
#       --mixed-precision <mp> --deepspeed-config <file-or-empty>
#       [--accelerate-config <file-or-empty>]
#       --clearml-mode <auto|on|off> --clearml-project <p-or-empty>
#       --clearml-task <t-or-empty> [--hf-rungs <epoch|step:N,...>]
#       [--rungs-path <dir>] [--rung-watch-interval <seconds>] -- <finetune.py args...>
#
#   --output-path  where the HF model ends up; relative paths are taken from the
#                  step's working dir. Replaced on a re-run, so it must be absent,
#                  empty, or a previous model (config.json at its root).
#   --accelerate-config  a file under accelerate/ next to this script, passed as
#                  accelerate launch --config_file; exclusive with --deepspeed-config.
#   --hf-rungs     epoch:<N>[,<N>...] or step:<N>[,<N>...]: finetune.py also saves a
#                  Hugging Face model at each of these points (patches/
#                  finetune_hf_rungs.py), and a watcher finalizes each one as soon as
#                  it is whole and registers it MID-RUN as <output-id>_epoch_<N> or
#                  <output-id>_step_<N>. Empty: only the final model.
#   --rungs-path   where the rungs go, one epoch_<N>/step_<N> dir each; empty =
#                  <output-path>.rungs. Cleared at the start of every run, so it must
#                  be absent, empty or hold only epoch_*/step_* dirs.
#   --rung-watch-interval  seconds between the watcher's sweeps (default 60).
#   --             everything after it goes to finetune.py verbatim.
#   env OPEN_INSTRUCT_HOME (default /opt/open-instruct): the source tree; cwd for
#                  the launch so configs/ds_configs/ resolves.
#   env SKYPILOT_NUM_GPUS_PER_NODE: GPUs to use (set by SkyPilot from the build's
#                  resources.accelerators); falls back to `nvidia-smi -L`.
set -euo pipefail

base_model=""
output_id=""
output_path=""
mixed_precision=""
deepspeed_config=""
accelerate_config=""
clearml_mode=""
clearml_project=""
clearml_task=""
hf_rungs=""
rungs_path=""
rung_watch_interval="60"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --base-model)       base_model="$2";       shift 2 ;;
    --output-id)        output_id="$2";        shift 2 ;;
    --output-path)      output_path="$2";      shift 2 ;;
    --mixed-precision)  mixed_precision="$2";  shift 2 ;;
    --deepspeed-config) deepspeed_config="$2"; shift 2 ;;
    --accelerate-config) accelerate_config="$2"; shift 2 ;;
    --clearml-mode)     clearml_mode="$2";     shift 2 ;;
    --clearml-project)  clearml_project="$2";  shift 2 ;;
    --clearml-task)     clearml_task="$2";     shift 2 ;;
    --hf-rungs)         hf_rungs="$2";         shift 2 ;;
    --rungs-path)       rungs_path="$2";       shift 2 ;;
    --rung-watch-interval) rung_watch_interval="$2"; shift 2 ;;
    --)                 shift; break ;;
    *) echo "openinstruct-sft: ERROR openinstruct_sft_run.sh: unknown option '$1'." >&2; exit 1 ;;
  esac
done

fail() { echo "openinstruct-sft: ERROR $*" >&2; exit 1; }

# Set-but-empty is invisible to `set -u`, so check the required values explicitly.
: "${base_model:?--base-model is required}"
: "${output_id:?--output-id is required}"
: "${output_path:?--output-path is required}"
: "${mixed_precision:?--mixed-precision is required}"
if [ -n "$deepspeed_config" ] && [ -n "$accelerate_config" ]; then
  fail "--deepspeed-config and --accelerate-config are both set; use one."
fi
case $accelerate_config in */*) fail "--accelerate-config must be a file name under accelerate/, got '${accelerate_config}'." ;; esac
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "$accelerate_config" ] && [ ! -f "${script_dir}/accelerate/${accelerate_config}" ]; then
  fail "accelerate config '${accelerate_config}' not found under ${script_dir}/accelerate/."
fi
case $clearml_mode in auto|on|off) ;; *) fail "--clearml-mode must be auto, on or off, got '${clearml_mode}'." ;; esac
# The marker is space-delimited, so the ID must be one word.
case $output_id in *[[:space:]]*|*'"'*) fail "output id contains whitespace or a double quote: '${output_id}'." ;; esac

# --- rungs -------------------------------------------------------------------------
# rung_names: the epoch_<N>/step_<N> dir (and artifact suffix) of each rung, in order.
rung_names=()
if [ -n "$hf_rungs" ]; then
  rung_unit="${hf_rungs%%:*}"
  rung_list="${hf_rungs#*:}"
  case $hf_rungs in epoch:*|step:*) ;; *) fail "--hf-rungs must be epoch:<N>[,<N>...] or step:<N>[,<N>...], got '${hf_rungs}'." ;; esac
  # The whole list at once: `read -a` would drop an empty list or a trailing comma.
  [[ $rung_list =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] \
    || fail "--hf-rungs: '${rung_list}' in '${hf_rungs}' is not a comma-separated list of positive integers."
  IFS=',' read -r -a _rungs <<<"$rung_list"
  for n in "${_rungs[@]}"; do
    for seen in ${rung_names[@]+"${rung_names[@]}"}; do
      [ "$seen" != "${rung_unit}_${n}" ] || fail "--hf-rungs: ${n} is listed twice in '${hf_rungs}'."
    done
    rung_names+=("${rung_unit}_${n}")
  done
fi
case $rung_watch_interval in ''|*[!0-9]*|0) fail "--rung-watch-interval must be a positive number of seconds, got '${rung_watch_interval}'." ;; esac

oi_home="${OPEN_INSTRUCT_HOME:-/opt/open-instruct}"

# --- GPUs ------------------------------------------------------------------------
num_gpus="${SKYPILOT_NUM_GPUS_PER_NODE:-}"
if [ -z "$num_gpus" ]; then
  num_gpus="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
fi
case $num_gpus in ''|*[!0-9]*) num_gpus=0 ;; esac
if [ "$num_gpus" -lt 1 ]; then
  fail "no GPUs on this node. Request them in the build with launcher_config.resources.accelerators (e.g. \"A10G:1\")."
fi

# --- output locations --------------------------------------------------------------
# Absolute, because the marker is read off-node. finetune.py writes into a fresh
# <output_path>.partial sibling (same filesystem, so the final move is a rename):
# it auto-resumes from any step_*/epoch_* left in its output_dir, so a fresh dir
# per run keeps a warm-cluster re-run from silently resuming an old run.
case $output_path in /*) ;; *) output_path="$(pwd)/${output_path}" ;; esac
output_path="${output_path%/}"
mkdir -p "$(dirname "$output_path")"
out_dir="$(cd "$(dirname "$output_path")" && pwd)/$(basename "$output_path")"
stage="${out_dir}.partial"
# finetune.py caches the tokenized dataset under --dataset_local_cache_dir, default
# ./local_dataset_cache relative to its cwd (/opt/open-instruct, read-only for the
# job user under Pyxis). Keep it next to the output, in the step's working dir.
# --dataset_cache_mode local is pinned: `hf` would push the cache to the Hub as
# <hf_user>/dataset-mix-cached whenever HF_TOKEN is set.
cache_dir="$(pwd)/local_dataset_cache"
case $out_dir in *'"'*) fail "output path contains a double quote: '${out_dir}'." ;; esac

# Symlink-free absolute path; for a path that does not exist yet, its nearest
# existing ancestor's plus the rest.
physical() {
  local p="$1" rest="" d
  while [ ! -d "$p" ]; do
    rest="/$(basename "$p")${rest}"
    p="$(dirname "$p")"
  done
  d="$(cd "$p" && pwd -P)"
  d="${d%/}${rest}"
  printf '%s\n' "${d:-/}"
}
# True when one path is the other or contains it.
overlaps() {
  case "$1/" in "$2/"*) return 0 ;; esac
  case "$2/" in "$1/"*) return 0 ;; esac
  return 1
}
# The base model has a config.json, so it would pass the previous-model check
# below and be deleted by the swap (or by clearing the staging dir).
base_phys="$(physical "$base_model")"
for p in "$out_dir" "$stage"; do
  if overlaps "$(physical "$p")" "$base_phys"; then
    fail "output path ${p} overlaps the base_model ${base_model}; replacing it would delete the input. Point output_path at a different directory."
  fi
done

# Replacing output_path deletes it: refuse anything but nothing / an empty dir /
# a previous model, before any GPU time.
if [ -e "$out_dir" ] && [ ! -d "$out_dir" ]; then
  fail "output path ${out_dir} exists and is not a directory."
fi
if [ -d "$out_dir" ] && [ -n "$(ls -A "$out_dir")" ] && [ ! -f "$out_dir/config.json" ]; then
  fail "output path ${out_dir} is non-empty and not a previous model (no config.json); point output_path at a new or empty directory."
fi
rm -rf "$stage"

# The rungs dir: absolute (its paths are read off-node), never inside or around the
# output, the staging dir or the base model, and cleared of a previous run's rungs.
# Every run starts fresh, so a rung left by an earlier attempt describes a model
# this run did not train.
rungs_dir=""
if [ "${#rung_names[@]}" -gt 0 ]; then
  rungs_dir="${rungs_path:-${out_dir}.rungs}"
  case $rungs_dir in /*) ;; *) rungs_dir="$(pwd)/${rungs_dir}" ;; esac
  rungs_dir="${rungs_dir%/}"
  case $rungs_dir in *'"'*|*[[:space:]]*) fail "rungs path contains whitespace or a double quote: '${rungs_dir}'." ;; esac
  for p in "$out_dir" "$stage" "$base_phys"; do
    if overlaps "$(physical "$rungs_dir")" "$(physical "$p")"; then
      fail "rungs path ${rungs_dir} overlaps ${p}; point it at a directory of its own."
    fi
  done
  if [ -e "$rungs_dir" ] && [ ! -d "$rungs_dir" ]; then
    fail "rungs path ${rungs_dir} exists and is not a directory."
  fi
  if [ -d "$rungs_dir" ]; then
    for e in "$rungs_dir"/* "$rungs_dir"/.[!.]*; do
      [ -e "$e" ] || continue
      case $(basename "$e") in
        epoch_*|step_*) [ -d "$e" ] || fail "rungs path ${rungs_dir} holds ${e}, which is not a rung dir; point it at a new or empty directory." ;;
        *) fail "rungs path ${rungs_dir} holds ${e}, which is not a rung dir; point it at a new or empty directory." ;;
      esac
    done
    rm -rf "$rungs_dir"
  fi
  mkdir -p "$rungs_dir"
fi

# --- tracking ----------------------------------------------------------------------
# finetune.py reads wandb's run URL whenever tracking is on, and calls wandb.login()
# when no --wandb_entity is given. So ClearML runs as accelerate's clearml tracker
# NEXT TO a disabled wandb tracker: WANDB_MODE=disabled makes every wandb call a
# no-op (run.url is None) and --wandb_entity skips the login.
export WANDB_MODE=disabled
clearml_active=0
case $clearml_mode in
  on) clearml_active=1 ;;
  auto)
    if [ -n "${CLEARML_API_HOST:-}" ] && [ -n "${CLEARML_API_ACCESS_KEY:-}" ] && [ -n "${CLEARML_API_SECRET_KEY:-}" ]; then
      clearml_active=1
    fi ;;
esac
tracking=()
if [ "$clearml_active" = 1 ]; then
  export CLEARML_PROJECT="${clearml_project:-openinstruct-sft}"
  export CLEARML_TASK="${clearml_task:-finetune}"
  tracking=(--with_tracking --report_to wandb clearml --wandb_entity none)
  echo "openinstruct-sft: ClearML tracking on (project '${CLEARML_PROJECT}', task '${CLEARML_TASK}')"
else
  echo "openinstruct-sft: ClearML tracking off (clearml_enabled=${clearml_mode})"
fi

# --- train -------------------------------------------------------------------------
launch=(--mixed_precision "$mixed_precision" --num_machines 1 --num_processes "$num_gpus")
if [ -n "$deepspeed_config" ]; then
  launch+=(--use_deepspeed --deepspeed_config_file "configs/ds_configs/${deepspeed_config}")
elif [ -n "$accelerate_config" ]; then
  # The command-line flags above (mixed precision, one machine, the GPU count)
  # override the same keys in the file.
  launch=(--config_file "${script_dir}/accelerate/${accelerate_config}" "${launch[@]}")
fi
# Step-owned flags first, then the build's (template-validated) args.
ft=(
  --model_name_or_path "$base_model"
  --output_dir "$stage"
  --do_not_randomize_output_dir
  --push_to_hub false
  --try_launch_beaker_eval_jobs false
  --try_auto_save_to_beaker false
  --dataset_cache_mode local
  --dataset_local_cache_dir "$cache_dir"
)
if [ -n "$rungs_dir" ]; then
  ft+=(--hf_rungs "$hf_rungs" --hf_rungs_dir "$rungs_dir")
fi

# --- rung watcher --------------------------------------------------------------------
# finetune.py writes each rung's COMPLETED file once the rung is whole. A sweep
# finalizes every whole rung not yet handled (the same finalize the final model
# gets) and prints its artifact marker, which the monitor's periodic log retrieval
# picks up while training continues. Markers on disk, not in shell variables, are
# the watcher subshell's only shared state with this shell: the final sweep and the
# guard below read them.
rung_state="$(mktemp -d)"
watch_stop=""
sweep_rungs() {
  local name d
  for name in ${rung_names[@]+"${rung_names[@]}"}; do
    [ -n "$watch_stop" ] && return 0
    d="${rungs_dir}/${name}"
    [ -e "${rung_state}/${name}" ] || [ -e "${rung_state}/${name}.failed" ] && continue
    [ -f "${d}/COMPLETED" ] || continue
    if python "${script_dir}/openinstruct_sft_finalize.py" --model-dir "$d" --base-model "$base_model"; then
      touch "${rung_state}/${name}"
      echo "openinstruct-sft: rung ${name} finalized"
      echo "GB_ARTIFACT_ID:${output_id}_${name} GB_ARTIFACT_PATH:${d}"
    else
      touch "${rung_state}/${name}.failed"
      echo "openinstruct-sft: ERROR rung ${name} in ${d} could not be finalized; it is not registered, and the step will fail when training ends." >&2
    fi
  done
}
# The TERM trap only sets watch_stop (and kills a pending sleep, so stopping never
# waits out the interval). A sweep checks the flag before each rung, so the rung in
# progress is finalized, marked and registered as one unit, and the main shell's
# final sweep picks up the rest: a TERM can never land between finalizing a rung
# and printing its marker.
watch_rungs() {
  trap 'watch_stop=1; kill $(jobs -p) 2>/dev/null || true' TERM
  while [ -z "$watch_stop" ]; do
    sweep_rungs
    [ -n "$watch_stop" ] && break
    sleep "$rung_watch_interval" </dev/null >/dev/null 2>&1 &
    wait $! || true
  done
}
watch_pid=""
stop_watcher() {
  if [ -n "$watch_pid" ] && kill -0 "$watch_pid" 2>/dev/null; then
    kill "$watch_pid" 2>/dev/null || true
    wait "$watch_pid" 2>/dev/null || true
  fi
  watch_pid=""
}
trap 'stop_watcher; rm -rf "$rung_state"' EXIT
if [ "${#rung_names[@]}" -gt 0 ]; then
  echo "openinstruct-sft: rungs ${hf_rungs} into ${rungs_dir}"
  watch_rungs &
  watch_pid=$!
fi

echo "openinstruct-sft: training on ${num_gpus} GPU(s) into ${stage}"
train_rc=0
(
  cd "$oi_home"
  accelerate launch "${launch[@]}" open_instruct/finetune.py "${ft[@]}" ${tracking[@]+"${tracking[@]}"} "$@"
) || train_rc=$?
# The final sweep registers every rung that is whole, even when training failed: a
# rung written before the failure is still a model its evals can score.
stop_watcher
sweep_rungs
if [ "$train_rc" -ne 0 ]; then
  echo "openinstruct-sft: ERROR training failed (exit ${train_rc})." >&2
  exit "$train_rc"
fi
# A declared rung that was never registered would leave every target bound to it
# waiting forever with no error, so its absence fails the step.
for name in ${rung_names[@]+"${rung_names[@]}"}; do
  if [ -e "${rung_state}/${name}.failed" ]; then
    fail "rung ${name} could not be finalized; see the error above."
  fi
  [ -e "${rung_state}/${name}" ] || fail "training finished but rung ${name} was never written to ${rungs_dir}/${name}."
done

# --- register ----------------------------------------------------------------------
# A run that saved no model must never register an artifact.
[ -f "$stage/config.json" ] || fail "training finished but ${stage} has no config.json; no model was saved."
# Make the saved model ready to serve (base model's dtype, RoPE values at the top
# level of config.json, published tokenizer defaults) before it is registered.
# `python` is the image venv's, first on PATH. See openinstruct_sft_finalize.py.
python "${script_dir}/openinstruct_sft_finalize.py" --model-dir "$stage" --base-model "$base_model" \
  || fail "the saved model in ${stage} could not be finalized; nothing was registered."
rm -rf "$out_dir"
mv "$stage" "$out_dir"
echo "GB_STEP_METADATA_KEY:open_instruct_commit GB_STEP_METADATA_VALUE:${OPEN_INSTRUCT_COMMIT:-unknown}"
# Last line: GB_ is the prefix space://monitors/skypilot matches.
echo "GB_ARTIFACT_ID:${output_id} GB_ARTIFACT_PATH:${out_dir}"

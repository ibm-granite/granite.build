#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0
#
# Run-phase entrypoint for the openinstruct-rl step (baked into the image at
# /opt/openinstruct-rl/). step.yaml computes the VALUES with Jinja and passes them
# as argv; this script does the shell: the GPU split between learners and vLLM
# engines, the dataset conversion, `python grpo_fast.py`, the rung watcher, the
# swap into output_path, and the step's stdout markers.
#
# CONTRACT
#   openinstruct_rl_run.sh --base-model <dir> --output-id <id> --output-path <dir>
#       [--dataset <path>] [--dataset-format native|fork] [--dataset-samples <n>]
#       [--add-general-reward] [--identity-system-prompt <text>]
#       [--identity-keywords <json list>] [--identity-keyword-bonus <float>]
#       [--rm-url <url> --rm-token-file <path>] [--code-url <url> --code-token-file <path>]
#       [--learners <n>] [--engines <n>]
#       [--hf-rungs step:<N>[,<N>...]] [--rungs-path <dir>]
#       [--rung-watch-interval <seconds>] -- <grpo_fast.py args...>
#
#   --output-path  where the final HF model ends up; relative paths are taken from
#                  the step's working dir. Replaced on a re-run, so it must be
#                  absent, empty, or a previous model (config.json at its root).
#   --dataset      the staged dataset input: converted by openinstruct_rl_data.py
#                  (--dataset-format) into <stage>/data/train.jsonl, and passed as
#                  --dataset_mixer_list <stage>/data <--dataset-samples>. Without
#                  it, the grpo_fast args carry --dataset_mixer_list themselves.
#   --rm-url       the rm-server step's URL, exported as RM_API_URL for the
#                  general_rm / general_identity_rm verifiers.
#   --rm-token-file  the rm-server step's token file, exported as
#                  RM_API_TOKEN_FILE; the patched verifiers send its token.
#   --code-url     the code-server step's URL: --code_api_url <url>/test_program.
#   --code-token-file  the code-server step's token file, exported as
#                  CODE_API_TOKEN_FILE; the patched CodeVerifier sends its token.
#   --learners, --engines  GPUs for DeepSpeed learners and for vLLM engines; 0 (the
#                  default) = the GPUs the other side leaves, or, with both 0, half
#                  the GPUs learn (rounded down) and the rest generate. Each side
#                  needs a GPU. On one GPU both share it (--single_gpu_mode).
#   --hf-rungs     step:<N>[,<N>...] (N >= 2): grpo_fast saves a Hugging Face model
#                  every gcd(N...) steps (--save_freq) into
#                  <stage>/<run>_checkpoints/step_<N>; the watcher moves each listed
#                  one into the rungs dir once it is whole (.checkpoint_complete),
#                  finalizes it and registers it MID-RUN as <output-id>_step_<N>.
#   --rungs-path   where the rungs go; empty = <output-path>.rungs. Cleared at the
#                  start of every run, so it must be absent, empty or hold only
#                  step_* dirs.
#   --             everything after it goes to grpo_fast.py verbatim.
#   env OPEN_INSTRUCT_HOME (default /opt/open-instruct): the source tree; cwd for
#                  the launch.
#   env SKYPILOT_NUM_GPUS_PER_NODE: GPUs to use; falls back to `nvidia-smi -L`.
set -euo pipefail

base_model=""
output_id=""
output_path=""
dataset=""
dataset_format="native"
dataset_samples="1.0"
add_general_reward=0
identity_system_prompt=""
identity_keywords=""
identity_keyword_bonus="0"
rm_url=""
rm_token_file=""
code_url=""
code_token_file=""
learners="0"
engines="0"
hf_rungs=""
rungs_path=""
rung_watch_interval="60"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --base-model)       base_model="$2";       shift 2 ;;
    --output-id)        output_id="$2";        shift 2 ;;
    --output-path)      output_path="$2";      shift 2 ;;
    --dataset)          dataset="$2";          shift 2 ;;
    --dataset-format)   dataset_format="$2";   shift 2 ;;
    --dataset-samples)  dataset_samples="$2";  shift 2 ;;
    --add-general-reward) add_general_reward=1; shift ;;
    --identity-system-prompt) identity_system_prompt="$2"; shift 2 ;;
    --identity-keywords)      identity_keywords="$2";      shift 2 ;;
    --identity-keyword-bonus) identity_keyword_bonus="$2"; shift 2 ;;
    --rm-url)           rm_url="$2";           shift 2 ;;
    --rm-token-file)    rm_token_file="$2";    shift 2 ;;
    --code-url)         code_url="$2";         shift 2 ;;
    --code-token-file)  code_token_file="$2";  shift 2 ;;
    --learners)         learners="$2";         shift 2 ;;
    --engines)          engines="$2";          shift 2 ;;
    --hf-rungs)         hf_rungs="$2";         shift 2 ;;
    --rungs-path)       rungs_path="$2";       shift 2 ;;
    --rung-watch-interval) rung_watch_interval="$2"; shift 2 ;;
    --)                 shift; break ;;
    *) echo "openinstruct-rl: ERROR openinstruct_rl_run.sh: unknown option '$1'." >&2; exit 1 ;;
  esac
done

fail() { echo "openinstruct-rl: ERROR $*" >&2; exit 1; }

: "${base_model:?--base-model is required}"
: "${output_id:?--output-id is required}"
: "${output_path:?--output-path is required}"
case $dataset_format in native|fork) ;; *) fail "--dataset-format must be native or fork, got '${dataset_format}'." ;; esac
case $output_id in *[[:space:]]*|*'"'*) fail "output id contains whitespace or a double quote: '${output_id}'." ;; esac
for v in "learners:$learners" "engines:$engines"; do
  case ${v#*:} in ''|*[!0-9]*) fail "--${v%%:*} must be a whole number, got '${v#*:}'." ;; esac
done
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- rungs -------------------------------------------------------------------------
rung_names=()
save_freq="-1"
if [ -n "$hf_rungs" ]; then
  case $hf_rungs in step:*) ;; *) fail "--hf-rungs must be step:<N>[,<N>...] (grpo_fast counts training steps, not epochs), got '${hf_rungs}'." ;; esac
  rung_list="${hf_rungs#step:}"
  [[ $rung_list =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] \
    || fail "--hf-rungs: '${rung_list}' in '${hf_rungs}' is not a comma-separated list of positive integers."
  IFS=',' read -r -a _rungs <<<"$rung_list"
  gcd() { local a=$1 b=$2 t; while [ "$b" -ne 0 ]; do t=$((a % b)); a=$b; b=$t; done; echo "$a"; }
  save_freq=0
  for n in "${_rungs[@]}"; do
    # grpo_fast saves on a save_freq multiple only after step 1.
    [ "$n" -ge 2 ] || fail "--hf-rungs: step ${n} is before grpo_fast's first save (step 2 at the earliest)."
    for seen in ${rung_names[@]+"${rung_names[@]}"}; do
      [ "$seen" != "step_${n}" ] || fail "--hf-rungs: ${n} is listed twice in '${hf_rungs}'."
    done
    rung_names+=("step_${n}")
    save_freq=$(gcd "$save_freq" "$n")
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
[ "$num_gpus" -ge 1 ] || fail "no GPUs on this node. Request them in the build with launcher_config.resources.accelerators (e.g. \"H100:2\")."
split=()
if [ "$num_gpus" -eq 1 ]; then
  [ "$learners" -le 1 ] && [ "$engines" -le 1 ] || fail "one GPU: learners and engines can only share it (1 and 1), got ${learners} and ${engines}."
  learners=1 engines=1
  split=(--single_gpu_mode true)
else
  # 0 = automatic: the GPUs the other side leaves, or half of them when both are 0.
  if [ "$learners" -eq 0 ] && [ "$engines" -eq 0 ]; then
    learners=$((num_gpus / 2))
  fi
  [ "$learners" -gt 0 ] || learners=$((num_gpus - engines))
  [ "$engines" -gt 0 ] || engines=$((num_gpus - learners))
  # A side set to every GPU leaves the automatic other side at 0 (or below).
  [ "$learners" -ge 1 ] && [ "$engines" -ge 1 ] \
    || fail "learners and vLLM engines each need at least one of the ${num_gpus} GPUs on this node, got ${learners} and ${engines}; lower the one you set, or request more GPUs."
  [ $((learners + engines)) -le "$num_gpus" ] \
    || fail "${learners} learners + ${engines} vLLM engines need more than the ${num_gpus} GPUs on this node."
fi
split+=(--num_learners_per_node "$learners" --vllm_num_engines "$engines")

# --- output locations --------------------------------------------------------------
# grpo_fast writes into <output_dir>/<exp_name>__<seed>__<time> (and rungs into that
# path + _checkpoints), so it gets a fresh <output_path>.partial staging dir per run
# and the one model dir it leaves there is moved into output_path.
case $output_path in /*) ;; *) output_path="$(pwd)/${output_path}" ;; esac
output_path="${output_path%/}"
mkdir -p "$(dirname "$output_path")"
out_dir="$(cd "$(dirname "$output_path")" && pwd)/$(basename "$output_path")"
stage="${out_dir}.partial"
cache_dir="$(pwd)/local_dataset_cache"
case $out_dir in *'"'*|*[[:space:]]*) fail "output path contains whitespace or a double quote: '${out_dir}'." ;; esac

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
overlaps() {
  case "$1/" in "$2/"*) return 0 ;; esac
  case "$2/" in "$1/"*) return 0 ;; esac
  return 1
}
base_phys="$(physical "$base_model")"
for p in "$out_dir" "$stage"; do
  if overlaps "$(physical "$p")" "$base_phys"; then
    fail "output path ${p} overlaps the base_model ${base_model}; replacing it would delete the input. Point output_path at a different directory."
  fi
done
if [ -e "$out_dir" ] && [ ! -d "$out_dir" ]; then
  fail "output path ${out_dir} exists and is not a directory."
fi
if [ -d "$out_dir" ] && [ -n "$(ls -A "$out_dir")" ] && [ ! -f "$out_dir/config.json" ]; then
  fail "output path ${out_dir} is non-empty and not a previous model (no config.json); point output_path at a new or empty directory."
fi
# grpo_fast adds a <pad> token when the tokenizer has none (or pads with EOS) and never
# resizes the embeddings; a model with no spare row then dies in its first forward with
# a CUDA index assert. Refuse it here, with the reason.
python "${script_dir}/openinstruct_rl_model_check.py" --base-model "$base_model" \
  || fail "the base model ${base_model} cannot be trained by grpo_fast; see the error above."
rm -rf "$stage"
mkdir -p "$stage"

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
        step_*) [ -d "$e" ] || fail "rungs path ${rungs_dir} holds ${e}, which is not a rung dir; point it at a new or empty directory." ;;
        *) fail "rungs path ${rungs_dir} holds ${e}, which is not a rung dir; point it at a new or empty directory." ;;
      esac
    done
    rm -rf "$rungs_dir"
  fi
  mkdir -p "$rungs_dir"
fi

# --- data ----------------------------------------------------------------------------
data=()
if [ -n "$dataset" ]; then
  # grpo_fast reads each --dataset_mixer_list entry twice: its tool discovery calls
  # datasets.load_dataset(<entry>), which refuses a path to a single file, and the
  # training loader reads a local directory the same way. So the converted file
  # gets a directory of its own (the register step below skips it: no config.json),
  # and the directory is what is passed.
  data_dir="${stage}/data"
  data_file="${data_dir}/train.jsonl"
  conv=(--input "$dataset" --output "$data_file" --format "$dataset_format"
        --identity-system-prompt "$identity_system_prompt"
        --identity-keywords "$identity_keywords"
        --identity-keyword-bonus "$identity_keyword_bonus")
  [ "$add_general_reward" = 0 ] || conv+=(--add-general-reward)
  python "${script_dir}/openinstruct_rl_data.py" "${conv[@]}" || fail "the dataset '${dataset}' could not be converted; see the error above."
  data=(--dataset_mixer_list "$data_dir" "$dataset_samples" --dataset_mixer_list_splits train)
fi

# --- services --------------------------------------------------------------------------
if [ -n "$rm_url" ]; then
  export RM_API_URL="${rm_url%/}"
  echo "openinstruct-rl: reward model at ${RM_API_URL}"
fi
if [ -n "$rm_token_file" ]; then
  [ -n "$rm_url" ] || fail "--rm-token-file needs --rm-url"
  export RM_API_TOKEN_FILE="$rm_token_file"
fi
services=()
if [ -n "$code_url" ]; then
  export CODE_API_URL="${code_url%/}"
  services=(--code_api_url "${CODE_API_URL}/test_program")
  echo "openinstruct-rl: code server at ${CODE_API_URL}"
fi
if [ -n "$code_token_file" ]; then
  [ -n "$code_url" ] || fail "--code-token-file needs --code-url"
  export CODE_API_TOKEN_FILE="$code_token_file"
fi

# --- runtime ---------------------------------------------------------------------------
# grpo_fast calls ray.init() with no address: it starts a Ray instance of its own
# unless RAY_ADDRESS points at another one. Ray's session dir lives under a short,
# fresh RAY_TMPDIR (its socket paths must stay under 107 characters), removed at
# exit. wandb only runs under --with_tracking, which the step turns off;
# WANDB_MODE=disabled keeps any stray call a no-op.
unset RAY_ADDRESS
ray_tmp="$(mktemp -d /tmp/ray-XXXXXX)"
export RAY_TMPDIR="$ray_tmp"
export WANDB_MODE=disabled
# Upstream's launcher (mason.py, DEFAULT_ENV_VARS) sets these for every grpo_fast job.
# vLLM's engine core sends weight-sync results that carry a torch.dtype back over its
# msgpack channel, which refuses one unless pickle fallback is allowed; that channel
# is local to the job (the engine's own sockets, not a network listener). A value
# already in the environment wins.
export VLLM_ALLOW_INSECURE_SERIALIZATION="${VLLM_ALLOW_INSECURE_SERIALIZATION:-1}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export RAY_CGRAPH_get_timeout="${RAY_CGRAPH_get_timeout:-300}"

# --- rung watcher ----------------------------------------------------------------------
rung_state="$(mktemp -d)"
watch_stop=""
sweep_rungs() {
  local name d src
  for name in ${rung_names[@]+"${rung_names[@]}"}; do
    [ -n "$watch_stop" ] && return 0
    d="${rungs_dir}/${name}"
    [ -e "${rung_state}/${name}" ] || [ -e "${rung_state}/${name}.failed" ] && continue
    src=""
    for c in "$stage"/*_checkpoints/"$name"; do
      [ -f "${c}/.checkpoint_complete" ] && src="$c"
    done
    [ -n "$src" ] || continue
    if mv "$src" "$d" && rm -f "${d}/.checkpoint_complete" \
      && python "${script_dir}/openinstruct_rl_finalize.py" --model-dir "$d" --base-model "$base_model"; then
      touch "${rung_state}/${name}"
      echo "openinstruct-rl: rung ${name} finalized"
      echo "GB_ARTIFACT_ID:${output_id}_${name} GB_ARTIFACT_PATH:${d}"
    else
      touch "${rung_state}/${name}.failed"
      echo "openinstruct-rl: ERROR rung ${name} (${src}) could not be moved to ${d} and finalized; it is not registered, and the step will fail when training ends." >&2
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
trap 'stop_watcher; rm -rf "$rung_state" "$ray_tmp"' EXIT
if [ "${#rung_names[@]}" -gt 0 ]; then
  echo "openinstruct-rl: rungs ${hf_rungs} into ${rungs_dir} (saving every ${save_freq} steps)"
  watch_rungs &
  watch_pid=$!
fi

# --- train -----------------------------------------------------------------------------
# Step-owned flags first, then the build's (template-validated) args.
grpo=(
  --model_name_or_path "$base_model"
  --output_dir "$stage"
  --push_to_hub false
  --with_tracking false
  --try_auto_save_to_beaker false
  --try_launch_beaker_eval_jobs_on_weka false
  --dataset_cache_mode local
  --dataset_local_cache_dir "$cache_dir"
  --save_freq "$save_freq"
  --checkpoint_state_freq "$save_freq"
)
echo "openinstruct-rl: training on ${num_gpus} GPU(s): ${learners} learner(s), ${engines} vLLM engine(s), into ${stage}"
train_rc=0
(
  cd "$oi_home"
  python open_instruct/grpo_fast.py "${grpo[@]}" "${split[@]}" ${data[@]+"${data[@]}"} ${services[@]+"${services[@]}"} "$@"
) || train_rc=$?
stop_watcher
sweep_rungs
if [ "$train_rc" -ne 0 ]; then
  echo "openinstruct-rl: ERROR training failed (exit ${train_rc})." >&2
  exit "$train_rc"
fi
for name in ${rung_names[@]+"${rung_names[@]}"}; do
  if [ -e "${rung_state}/${name}.failed" ]; then
    fail "rung ${name} could not be finalized; see the error above."
  fi
  [ -e "${rung_state}/${name}" ] || fail "training finished but rung ${name} was never saved (is step ${name#step_} past the run's last step?)."
done

# --- register --------------------------------------------------------------------------
# The one model dir grpo_fast left in the stage (not a *_checkpoints dir).
final=""
for c in "$stage"/*/; do
  c="${c%/}"
  case $c in *_checkpoints) continue ;; esac
  [ -f "$c/config.json" ] || continue
  [ -z "$final" ] || fail "training left more than one model in ${stage} (${final}, ${c}); nothing was registered."
  final="$c"
done
[ -n "$final" ] || fail "training finished but ${stage} holds no saved model (config.json); nothing was registered."
python "${script_dir}/openinstruct_rl_finalize.py" --model-dir "$final" --base-model "$base_model" \
  || fail "the saved model in ${final} could not be finalized; nothing was registered."
rm -f "$final/.checkpoint_complete"
rm -rf "$out_dir"
mv "$final" "$out_dir"
rm -rf "$stage"
echo "GB_STEP_METADATA_KEY:open_instruct_commit GB_STEP_METADATA_VALUE:${OPEN_INSTRUCT_COMMIT:-unknown}"
echo "GB_ARTIFACT_ID:${output_id} GB_ARTIFACT_PATH:${out_dir}"

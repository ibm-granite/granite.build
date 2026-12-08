# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for ``src/run_pretrain.sh``, the step's entry point.

A render test only proves the template produces the environment; these run the
script, with ``python`` and ``torchrun`` stubbed on ``PATH`` and a throwaway
``TRAIN_DIR``, and check what it does with it: that the checkpoint watcher starts
on rank 0 and only when emission is on, that a worker waits for rank 0's resume
decision instead of writing one, that the trainer's exit code reaches the step,
that the watcher's stop file is written even when the trainer fails, and that a
worker exits 0 rather than inheriting a rank test's status.
"""

import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parent.parent
_SCRIPT = _STEP_DIR / "src" / "run_pretrain.sh"
_TOKEN = "gb-build-tgt-abcdef123456-r2"

# One stub for all four helpers, dispatching on the module name the script
# passes, so the test exercises the real argv the script builds. ``-I`` is
# dropped the way an interpreter would consume it. An inline ``-c`` program (the
# script's knob reads and rewrites) is run by the real interpreter, so the JSON
# handling under test is the script's own.
_PYTHON_STUB = r"""#!/usr/bin/env bash
set -u
args=()
for a in "$@"; do [ "$a" = "-I" ] || args+=("$a"); done
[ "${args[0]}" != "-c" ] || exec "$STUB_REAL_PYTHON" -I "${args[@]}"
mod="$(basename "${args[0]}")"
rest=("${args[@]:1}")
value_of() {
  local want="$1" seen=""
  for a in "${rest[@]}"; do
    if [ -n "$seen" ]; then printf '%s' "$a"; return 0; fi
    [ "$a" = "$want" ] && seen=1
  done
}
echo "stub-python: $mod ${rest[*]}"
case "$mod" in
  cos_manifest.py)
    printf '%s' "$(value_of --config)" > "$STUB_DIR/manifest.config"
    if [ -n "${STUB_MANIFEST_RC:-}" ] && [ "${STUB_MANIFEST_RC}" != 0 ]; then
      echo "error: dataset sub_typo lists no *.parquet shard; nothing written" >&2
      exit "$STUB_MANIFEST_RC"
    fi
    echo "wrote counts.csv and manifest.json"
    ;;
  data_check.py)
    if [ -n "${STUB_DATA_CHECK_RC:-}" ] && [ "${STUB_DATA_CHECK_RC}" != 0 ]; then
      echo "error: dataset_path is empty" >&2
      exit "$STUB_DATA_CHECK_RC"
    fi
    echo "data-check: ok"
    ;;
  resume.py)
    out="$(value_of --out)"
    : > "$STUB_DIR/resume.ran"
    printf '%s' "$(value_of --state-file)" > "$STUB_DIR/resume.state-file"
    if [ -n "${STUB_RESUME_ERROR:-}" ]; then
      printf '%s\n' '{"load": null, "seeded": false, "error": "no progress"}' > "$out"
      echo "error: no progress" >&2
      exit 1
    fi
    printf '%s\n' '{"load": null, "seeded": false, "error": null}' > "$out"
    ;;
  render_config.py)
    printf '%s' "$(value_of --out)" > "$STUB_DIR/render.out-path"
    printf '%s' "$(value_of --knobs)" > "$STUB_DIR/render.knobs"
    printf 'stub: rendered config\n' > "$(value_of --out)"
    ;;
  ckpt_watch.py)
    stop="$(value_of --stop-file)"
    : > "$STUB_DIR/watch.ran"
    echo "stub-watcher: watching for $(value_of --rungs)"
    while [ ! -e "$stop" ]; do sleep 0.05; done
    echo "GB_ARTIFACT_ID:checkpoint_2000 GB_ARTIFACT_PATH:/x/global_step2000"
    ;;
  *)
    echo "stub-python: unexpected module $mod" >&2
    exit 97
    ;;
esac
"""

# Records its call, and whether torchrun had already run, so a test can tell the
# cache was refreshed BEFORE the trainer started.
_LDCONFIG_STUB = r"""#!/usr/bin/env bash
if [ -e "$STUB_DIR/torchrun.ran" ]; then echo after > "$STUB_DIR/ldconfig.ran"
else echo before > "$STUB_DIR/ldconfig.ran"; fi
exit "${STUB_LDCONFIG_RC:-0}"
"""

_TORCHRUN_STUB = r"""#!/usr/bin/env bash
set -u
: > "$STUB_DIR/torchrun.ran"
printf '%s\n' "stub-torchrun: $*" > "$STUB_DIR/torchrun.argv"
printf '%s\n' "$PWD" > "$STUB_DIR/torchrun.cwd"
[ ! -e lm_engine/.git ] || cp lm_engine/.git "$STUB_DIR/torchrun.saw-gitdir"
echo "step = 1 loss = 9.0"
[ -z "${STUB_TORCHRUN_SLEEP:-}" ] || sleep "$STUB_TORCHRUN_SLEEP"
# A cache the EXIT trap cannot remove: a file in a read-only child directory.
if [ -n "${STUB_LOCK_CACHE:-}" ]; then
  mkdir -p "$STUB_LOCK_CACHE/ro" && : > "$STUB_LOCK_CACHE/ro/f"
  chmod 555 "$STUB_LOCK_CACHE/ro"
fi
exit "${STUB_TORCHRUN_RC:-0}"
"""


@pytest.fixture(name="world")
def _world(tmp_path):
    """A stubbed world: ``bin/`` on PATH, an empty TRAIN_DIR, and a runner."""
    if not (bash := subprocess.run(["bash", "-c", "true"]).returncode == 0):
        pytest.skip("bash not available")  # pragma: no cover
    assert bash
    stub_dir = tmp_path / "stub"
    bin_dir = tmp_path / "bin"
    train_dir = tmp_path / "train"
    src_dir = tmp_path / "lm-engine-src"
    for path in (stub_dir, bin_dir, train_dir, src_dir):
        path.mkdir()
    # The image's layout: a clone at src_dir, with its package one level down.
    (src_dir / ".git").mkdir()
    (src_dir / "lm_engine").mkdir()
    for name, body in (
        ("python", _PYTHON_STUB),
        ("torchrun", _TORCHRUN_STUB),
        ("ldconfig", _LDCONFIG_STUB),
    ):
        script = bin_dir / name
        script.write_text(body)
        script.chmod(0o755)

    def environment(
        *, rank="0", emit="false", phase="train", nnodes="1", drop=(), **extra
    ):
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "STUB_DIR": str(stub_dir),
            "STUB_REAL_PYTHON": sys.executable,
            "TRAIN_DIR": str(train_dir),
            "LME_PHASE": phase,
            "LME_KNOBS_JSON": '{"experiment": "e"}',
            "LME_RUNGS": "2000",
            "LME_EMIT": emit,
            "LME_WATCH_INTERVAL": "1",
            "LME_RESUME_SRC": "",
            "LME_REQUIRE_PROGRESS": "true",
            "GB_ATTEMPT_TOKEN": _TOKEN,
            "SKYPILOT_NODE_RANK": rank,
            "SKYPILOT_NUM_NODES": nnodes,
            "SKYPILOT_NUM_GPUS_PER_NODE": "2",
            "SKYPILOT_NODE_IPS": "10.0.0.1\n10.0.0.2",
            "NODE_NAME": "example-node-7",
            "LME_DECISION_WAIT_SECONDS": "3",
            "LME_SRC_DIR": str(src_dir),
        }
        env.update(extra)
        for key in drop:
            env.pop(key, None)
        return env

    def run(**kwargs):
        return subprocess.run(
            ["bash", str(_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
            env=environment(**kwargs),
            timeout=120,
        )

    def popen(**kwargs):
        return subprocess.Popen(
            ["bash", str(_SCRIPT)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,
            env=environment(**kwargs),
        )

    def decide():
        """Pre-write rank 0's decision, as a worker would find it."""
        (train_dir / f".resume-decision.{_TOKEN}.json").write_text(
            '{"load": null, "seeded": false, "error": null}\n'
        )

    return type(
        "World",
        (),
        {
            "run": staticmethod(run),
            "popen": staticmethod(popen),
            "decide": staticmethod(decide),
            "train_dir": train_dir,
            "stub_dir": stub_dir,
            "tmp_path": tmp_path,
        },
    )


# ── the script itself ──────────────────────────────────────────────────────────


def test_the_script_is_valid_bash_and_executable():
    assert subprocess.run(["bash", "-n", str(_SCRIPT)]).returncode == 0
    assert os.access(_SCRIPT, os.X_OK)
    assert _SCRIPT.read_text().startswith("#!/usr/bin/env bash\n# SPDX-License")


# ── rank 0, the happy path ─────────────────────────────────────────────────────


def test_rank_0_renders_a_config_and_emits_the_final_artifact(world):
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    assert "lm-engine: node_rank=0 nnodes=1 gpus=2 master=10.0.0.1" in proc.stdout
    assert "node=example-node-7" in proc.stdout
    assert f"GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:{world.train_dir}" in (
        proc.stdout
    )
    # The rendered config is per node and per attempt, and it is echoed.
    out_path = (world.stub_dir / "render.out-path").read_text()
    assert out_path == f"{world.train_dir}/configs/lme_config.{_TOKEN}.node0.yml"
    assert "stub: rendered config" in proc.stdout
    # The trainer got the same file, and its output was teed per node.
    assert f"--config {out_path}" in (world.stub_dir / "torchrun.argv").read_text()
    assert (world.train_dir / "logs" / "node0-example-node-7.log").is_file()


def test_the_trainer_runs_from_the_lm_engine_source_tree(world, tmp_path):
    """lm-engine resolves relative knobs (param_groups: configs/param-groups/...)
    against the working directory, which SkyPilot moves off the image's WORKDIR."""
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    cwd = (world.stub_dir / "torchrun.cwd").read_text().strip()
    assert cwd == str(tmp_path / "lm-engine-src")


def test_a_missing_source_tree_fails_before_the_trainer_starts(world, tmp_path):
    proc = world.run(LME_SRC_DIR=str(tmp_path / "nowhere"))
    assert proc.returncode != 0
    assert "nowhere" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()


def test_the_linker_cache_is_refreshed_before_the_trainer(world):
    """pyxis injects libcuda after the image's ld.so.cache was built, and Triton
    looks there first ("libcuda.so cannot found!")."""
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    assert (world.stub_dir / "ldconfig.ran").read_text().strip() == "before"


def test_a_failing_ldconfig_does_not_stop_the_trainer(world):
    """Not root, or no cache to write: harmless, the trainer still runs."""
    proc = world.run(STUB_LDCONFIG_RC="1")
    assert proc.returncode == 0, proc.stderr
    assert (world.stub_dir / "torchrun.ran").is_file()


def test_data_check_does_not_touch_the_linker_cache(world):
    proc = world.run(phase="data-check")
    assert proc.returncode == 0, proc.stderr
    assert not (world.stub_dir / "ldconfig.ran").exists()


def test_the_package_points_git_at_the_clone_before_the_trainer(world, tmp_path):
    """Upstream train.py saves commit_id via Repo(<package dir>), which has no .git
    of its own and GitPython does not search upward: the first save would fail."""
    src = tmp_path / "lm-engine-src"
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    assert (world.stub_dir / "torchrun.saw-gitdir").read_text() == (
        f"gitdir: {src}/.git\n"
    )


def test_an_existing_package_git_is_left_alone(world, tmp_path):
    pointer = tmp_path / "lm-engine-src" / "lm_engine" / ".git"
    pointer.write_text("gitdir: /somewhere/else\n")
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    assert pointer.read_text() == "gitdir: /somewhere/else\n"


def test_a_clone_without_git_fails_before_the_trainer(world, tmp_path):
    (tmp_path / "lm-engine-src" / ".git").rmdir()
    proc = world.run()
    assert proc.returncode != 0
    assert "commit_id" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()


def test_rank_0_writes_the_decision_from_a_build_stable_state_file(world):
    proc = world.run()
    assert proc.returncode == 0, proc.stderr
    assert (world.stub_dir / "resume.ran").is_file()
    # Per attempt: the decision file name carries the attempt token.
    assert (world.train_dir / f".resume-decision.{_TOKEN}.json").is_file()
    # Per build: the progress baseline must outlive one attempt, so no token.
    state = (world.stub_dir / "resume.state-file").read_text()
    assert state == f"{world.train_dir}/.resume-state.json"
    assert _TOKEN not in state


def test_a_failing_resume_decision_fails_the_step(world):
    proc = world.run(STUB_RESUME_ERROR="1")
    assert proc.returncode == 1
    assert "no progress" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()


# ── the watcher ────────────────────────────────────────────────────────────────


def test_the_watcher_runs_on_rank_0_when_emission_is_on(world):
    proc = world.run(emit="true")
    assert proc.returncode == 0, proc.stderr
    assert (world.stub_dir / "watch.ran").is_file()
    # Its stdout reaches the step's log, which is what dispatches the export target.
    assert "GB_ARTIFACT_ID:checkpoint_2000" in proc.stdout
    assert (world.train_dir / f".train-exited.{_TOKEN}").is_file()


def test_no_watcher_when_emission_is_off(world):
    proc = world.run(emit="false")
    assert proc.returncode == 0, proc.stderr
    assert not (world.stub_dir / "watch.ran").exists()
    assert not (world.train_dir / f".train-exited.{_TOKEN}").exists()


def test_no_watcher_on_a_worker_even_with_emission_on(world):
    world.decide()
    proc = world.run(rank="1", emit="true", nnodes="2")
    assert proc.returncode == 0, proc.stderr
    assert not (world.stub_dir / "watch.ran").exists()


def test_the_stop_file_is_written_when_the_trainer_fails(world):
    """Otherwise the watcher polls until the whole job is killed."""
    proc = world.run(emit="true", STUB_TORCHRUN_RC="3")
    assert proc.returncode == 3
    assert (world.train_dir / f".train-exited.{_TOKEN}").is_file()
    assert "GB_ARTIFACT_ID:checkpoint_2000" in proc.stdout


def test_the_exit_trap_releases_the_watcher_when_the_script_is_signalled(world):
    """A SIGTERM mid-run must release the watcher too, not only a clean exit."""
    proc = world.popen(emit="true", STUB_TORCHRUN_SLEEP="2")
    for _ in range(200):  # wait for the watcher to be up
        if (world.stub_dir / "watch.ran").exists():
            break
        time.sleep(0.05)
    assert (world.stub_dir / "watch.ran").is_file()
    proc.terminate()
    proc.communicate(timeout=60)
    assert (world.train_dir / f".train-exited.{_TOKEN}").is_file()


# ── exit codes ─────────────────────────────────────────────────────────────────


def test_the_trainers_exit_code_reaches_the_step_and_nothing_is_emitted(world):
    proc = world.run(STUB_TORCHRUN_RC="3")
    assert proc.returncode == 3
    assert "GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:" not in proc.stdout


def test_a_worker_waits_for_the_decision_and_exits_0(world):
    """`[ "$RANK" = 0 ] && echo` as the last line would exit 1 on every worker."""
    world.decide()
    proc = world.run(rank="1", nnodes="2")
    assert proc.returncode == 0, proc.stderr
    # It read rank 0's decision rather than writing one.
    assert not (world.stub_dir / "resume.ran").exists()
    assert "GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:" not in proc.stdout
    assert (world.stub_dir / "torchrun.ran").is_file()
    assert "--node_rank=1" in (world.stub_dir / "torchrun.argv").read_text()


def test_a_worker_times_out_cleanly_without_a_decision(world):
    proc = world.run(rank="1", nnodes="2", LME_DECISION_WAIT_SECONDS="1")
    assert proc.returncode == 1
    assert "no resume decision" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()


# ── the data-check phase ───────────────────────────────────────────────────────


def test_the_data_check_phase_execs_and_never_reaches_the_trainer(world):
    proc = world.run(phase="data-check")
    assert proc.returncode == 0, proc.stderr
    assert "data-check: ok" in proc.stdout
    assert not (world.stub_dir / "torchrun.ran").exists()
    assert not (world.stub_dir / "resume.ran").exists()


def test_a_passing_data_check_emits_its_artifact(world):
    """Without this line `train` never dispatches.

    A binding is the only thing that orders two targets, and an output comes into
    existence only when its workload prints GB_ARTIFACT_ID for it. A recipe that
    orders `train` after a `data-check` target binds this artifact, so a silent
    data-check leaves the build waiting on a target that can never arrive.
    """
    proc = world.run(phase="data-check")
    assert proc.returncode == 0, proc.stderr
    lines = [ln for ln in proc.stdout.splitlines() if "GB_ARTIFACT_ID:" in ln]
    assert lines == [f"GB_ARTIFACT_ID:data_check GB_ARTIFACT_PATH:{world.train_dir}"]
    # the trainer's own artifact must not leak into the check phase
    assert "GB_ARTIFACT_ID:checkpoint " not in proc.stdout


def test_a_failing_data_check_emits_no_artifact(world):
    """A failed check must not publish an output a downstream target can bind."""
    proc = world.run(phase="data-check", STUB_DATA_CHECK_RC="1")
    assert proc.returncode == 1
    assert "GB_ARTIFACT_ID:" not in proc.stdout


# ── the manifest phase ─────────────────────────────────────────────────────────

_MANIFEST_JSON = json.dumps(
    {
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "datasets": ["sub_a"],
        "out_dir": "/shared/manifests/example/",
        "limit": 50,
    }
)
#: What the template does not export for this phase.
_TRAIN_ONLY = (
    "TRAIN_DIR",
    "LME_KNOBS_JSON",
    "LME_RUNGS",
    "LME_EMIT",
    "LME_WATCH_INTERVAL",
    "LME_RESUME_SRC",
    "LME_REQUIRE_PROGRESS",
    "GB_ATTEMPT_TOKEN",
)


def test_the_manifest_phase_builds_and_registers_the_manifest(world):
    proc = world.run(phase="manifest", LME_MANIFEST_JSON=_MANIFEST_JSON)
    assert proc.returncode == 0, proc.stderr
    # The step's config.manifest reaches the builder unchanged, as one argument.
    assert (world.stub_dir / "manifest.config").read_text() == _MANIFEST_JSON
    lines = [ln for ln in proc.stdout.splitlines() if "GB_ARTIFACT_ID:" in ln]
    # At line start, as the monitor parses it; the trailing "/" dropped.
    assert lines == [
        "GB_ARTIFACT_ID:manifest GB_ARTIFACT_PATH:/shared/manifests/example"
    ]
    assert proc.stdout.index("wrote counts.csv") < proc.stdout.index(lines[0])


def test_the_manifest_phase_needs_none_of_trains_environment(world):
    proc = world.run(
        phase="manifest", LME_MANIFEST_JSON=_MANIFEST_JSON, drop=_TRAIN_ONLY
    )
    assert proc.returncode == 0, proc.stderr
    assert "GB_ARTIFACT_ID:manifest " in proc.stdout
    for ran in ("torchrun.ran", "resume.ran", "watch.ran", "ldconfig.ran"):
        assert not (world.stub_dir / ran).exists(), ran
    assert not (world.train_dir / "logs").exists()


@pytest.mark.parametrize("rc", ["1", "2"])
def test_a_failing_manifest_build_propagates_and_registers_nothing(world, rc):
    proc = world.run(
        phase="manifest", LME_MANIFEST_JSON=_MANIFEST_JSON, STUB_MANIFEST_RC=rc
    )
    assert proc.returncode == int(rc)
    assert "GB_ARTIFACT_ID:" not in proc.stdout
    assert "sub_typo" in proc.stderr


@pytest.mark.parametrize("out_dir", ["", "  ", None])
def test_the_manifest_phase_without_an_out_dir_fails_before_the_build(world, out_dir):
    cfg = json.dumps({"bucket": "example-bucket", "out_dir": out_dir})
    proc = world.run(phase="manifest", LME_MANIFEST_JSON=cfg)
    assert proc.returncode == 1
    assert "out_dir" in proc.stderr
    assert not (world.stub_dir / "manifest.config").exists()
    assert "GB_ARTIFACT_ID:" not in proc.stdout


# ── the per-job COS cache ──────────────────────────────────────────────────────


def _cos_knobs(base):
    return json.dumps({"experiment": "e", "cos_stream": True, "cos_cache_dir": base})


def _rendered_knobs(world):
    return json.loads((world.stub_dir / "render.knobs").read_text())


#: The cache subdirectory for SLURM job 42, this attempt, node 0.
_JOB_CACHE = f"42.{_TOKEN}.node0"


def test_cos_cache_is_per_job_and_removed_on_exit(world, tmp_path):
    base = tmp_path / "cache"
    proc = world.run(
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB="1",
    )
    assert proc.returncode == 0, proc.stderr
    knobs = _rendered_knobs(world)
    assert knobs["cos_cache_dir"] == str(base / _JOB_CACHE)
    # Every other knob passes through untouched.
    assert knobs["experiment"] == "e" and knobs["cos_stream"] is True
    assert f"lm-engine: COS cache {base / _JOB_CACHE} (available " in proc.stdout
    assert not (base / _JOB_CACHE).exists()
    assert base.is_dir()


def test_cos_cache_falls_back_to_the_attempt_token(world, tmp_path):
    base = tmp_path / "cache"
    proc = world.run(
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        LME_COS_CACHE_MIN_KB="1",
    )
    assert proc.returncode == 0, proc.stderr
    assert _rendered_knobs(world)["cos_cache_dir"] == str(base / f"{_TOKEN}.node0")
    assert not (base / f"{_TOKEN}.node0").exists()
    assert base.is_dir()


def test_an_uncreatable_cache_fails_before_the_trainer(world, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can create a directory under a read-only one")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    base = locked / "cache"
    try:
        proc = world.run(
            LME_COS_STREAM="1",
            LME_KNOBS_JSON=_cos_knobs(str(base)),
            SLURM_JOB_ID="42",
            LME_COS_CACHE_MIN_KB="1",
        )
    finally:
        locked.chmod(0o755)
    assert proc.returncode == 1
    assert f"cannot create the COS cache {base / _JOB_CACHE}" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()
    assert not (world.stub_dir / "resume.ran").exists()
    assert not (world.train_dir / f".resume-decision.{_TOKEN}.json").exists()


def test_too_little_cache_space_fails_before_the_trainer(world, tmp_path):
    base = tmp_path / "cache"
    need = str(10**15)
    proc = world.run(
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB=need,
    )
    assert proc.returncode == 1
    assert str(base / _JOB_CACHE) in proc.stderr
    assert need in proc.stderr
    # ...and the available figure, which df reported for this filesystem.
    line = next(ln for ln in proc.stderr.splitlines() if need in ln)
    assert any(w.isdigit() and w != need for w in line.replace("(", " ").split())
    assert not (world.stub_dir / "torchrun.ran").exists()
    assert not (world.stub_dir / "resume.ran").exists()
    assert not (base / _JOB_CACHE).exists()


def test_the_cache_is_removed_when_the_trainer_fails(world, tmp_path):
    base = tmp_path / "cache"
    proc = world.run(
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB="1",
        STUB_TORCHRUN_RC="3",
    )
    assert proc.returncode == 3
    assert (world.stub_dir / "torchrun.ran").is_file()
    assert not (base / _JOB_CACHE).exists()
    assert base.is_dir()


def test_the_cache_is_per_node(world, tmp_path):
    base = tmp_path / "cache"
    world.decide()
    proc = world.run(
        rank="1",
        nnodes="2",
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB="1",
    )
    assert proc.returncode == 0, proc.stderr
    assert _rendered_knobs(world)["cos_cache_dir"] == str(base / f"42.{_TOKEN}.node1")


def _unlock(cache):
    ro = cache / "ro"
    if ro.exists():
        ro.chmod(0o755)


@pytest.mark.parametrize("trainer_rc", [3, 0])
def test_a_failed_cache_removal_keeps_the_exit_status(world, tmp_path, trainer_rc):
    if os.geteuid() == 0:
        pytest.skip("root can remove a file under a read-only directory")
    base = tmp_path / "cache"
    cache = base / _JOB_CACHE
    try:
        proc = world.run(
            emit="true",
            LME_COS_STREAM="1",
            LME_KNOBS_JSON=_cos_knobs(str(base)),
            SLURM_JOB_ID="42",
            LME_COS_CACHE_MIN_KB="1",
            STUB_TORCHRUN_RC=str(trainer_rc),
            STUB_LOCK_CACHE=str(cache),
        )
        assert cache.is_dir()  # the removal really failed
    finally:
        _unlock(cache)
    assert proc.returncode == trainer_rc, proc.stderr
    assert f"lm-engine: warning: could not remove the COS cache {cache}" in proc.stderr
    artifact = f"GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:{world.train_dir}"
    assert (artifact in proc.stdout) == (trainer_rc == 0)
    # The watcher was still released and waited for.
    assert (world.train_dir / f".train-exited.{_TOKEN}").is_file()


def test_no_cache_without_cos_stream(world, tmp_path):
    base = tmp_path / "cache"
    knobs = _cos_knobs(str(base))
    proc = world.run(LME_KNOBS_JSON=knobs, SLURM_JOB_ID="42")
    assert proc.returncode == 0, proc.stderr
    assert not base.exists()
    assert (world.stub_dir / "render.knobs").read_text() == knobs
    assert "COS cache" not in proc.stdout


def test_data_check_creates_no_cache(world, tmp_path):
    base = tmp_path / "cache"
    proc = world.run(
        phase="data-check",
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(str(base)),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB="1",
    )
    assert proc.returncode == 0, proc.stderr
    assert not base.exists()


def test_an_empty_cos_cache_dir_fails_before_the_trainer(world):
    proc = world.run(
        LME_COS_STREAM="1",
        LME_KNOBS_JSON=_cos_knobs(""),
        SLURM_JOB_ID="42",
        LME_COS_CACHE_MIN_KB="1",
    )
    assert proc.returncode == 1
    assert "cos_cache_dir" in proc.stderr
    assert not (world.stub_dir / "torchrun.ran").exists()
    assert not (world.stub_dir / "resume.ran").exists()

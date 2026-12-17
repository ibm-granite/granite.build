# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_rl_run.sh.

`python` and `nvidia-smi` are stubs on PATH. The fake python runs the REAL data
converter (src/openinstruct_rl_data.py) with python3, logs and marks a finalize
call (test_openinstruct_rl_finalize.py covers the real finalize), and stands in for
grpo_fast.py: it logs its argv, cwd and env, writes each rung named in FAKE_RUNGS
as grpo_fast does (<output_dir>/<run>_checkpoints/step_<N>, model files, then
.checkpoint_complete), and the final model into <output_dir>/<run>. So these pin
the SHELL the step runs: the GPU split, the conversion, the launch argv and env,
the rung watcher, the staging swap and the markers. Real training is the build
test's job.
"""

import json
import pathlib
import stat
import subprocess

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_SCRIPT = _SRC / "openinstruct_rl_run.sh"

_PYTHON = """#!/usr/bin/env bash
case "$1" in
  *openinstruct_rl_data.py) exec python3 "$@" ;;
  *openinstruct_rl_model_check.py) [ -z "$FAKE_MODEL_CHECK_FAIL" ] || { echo "model check: bad pad" >&2; exit 1; }; exit 0 ;;
esac
python3 - "$@" <<'PY'
import json, os, sys, time
argv = sys.argv[1:]
if argv[0].endswith("openinstruct_rl_finalize.py"):
    d = argv[argv.index("--model-dir") + 1]
    with open(os.environ["FIN_LOG"], "a") as f:
        f.write(d + "\\n")
    if os.environ.get("FAKE_FINALIZE_FAIL"):
        sys.exit(1)
    # FAKE_FINALIZE_SLEEP: a slow rung finalize, so training can end mid-finalize.
    if ".rungs/" in d:
        time.sleep(float(os.environ.get("FAKE_FINALIZE_SLEEP", "0")))
    open(os.path.join(d, "finalized"), "w").write("")
    sys.exit(0)
assert argv[0] == "open_instruct/grpo_fast.py", argv
args = argv[1:]
env = {k: os.environ.get(k) for k in ("RAY_TMPDIR", "RAY_ADDRESS", "WANDB_MODE", "RM_API_URL", "RM_API_TOKEN_FILE", "CODE_API_URL", "CODE_API_TOKEN_FILE", "VLLM_ALLOW_INSECURE_SERIALIZATION", "VLLM_DISABLE_COMPILE_CACHE", "RAY_CGRAPH_get_timeout")}
with open(os.environ["GRPO_LOG"], "w") as f:
    json.dump({"argv": args, "cwd": os.getcwd(), "env": env,
               "ray_tmp_exists": os.path.isdir(env["RAY_TMPDIR"] or "/nonexistent")}, f)
out = args[args.index("--output_dir") + 1]
run = os.path.join(out, "grpo__1__1700000000")
for n in filter(None, os.environ.get("FAKE_RUNGS", "").split(",")):
    d = os.path.join(run + "_checkpoints", "step_" + n)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "config.json"), "w").write("{}")
    if n not in os.environ.get("FAKE_RUNGS_INCOMPLETE", "").split(","):
        open(os.path.join(d, ".checkpoint_complete"), "w").write("")
time.sleep(float(os.environ.get("FAKE_RUN_SECONDS", "0")))
print("FAKE_TRAIN_END", flush=True)
if os.environ.get("FAKE_FAIL"):
    sys.exit(3)
if not os.environ.get("FAKE_NO_MODEL"):
    os.makedirs(run, exist_ok=True)
    open(os.path.join(run, "config.json"), "w").write("{}")
    open(os.path.join(run, ".checkpoint_complete"), "w").write("")
PY
"""


def _exe(path: pathlib.Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _gpus(n: int) -> str:
    return "".join(f'echo "GPU {i}: NVIDIA H100 (UUID: g{i})"\n' for i in range(n))


@pytest.fixture
def node(tmp_path):
    """A fake node: stub bin dir, an OPEN_INSTRUCT_HOME, a work dir, a base model."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _exe(bin_dir / "python", _PYTHON)
    _exe(bin_dir / "nvidia-smi", _gpus(2))
    home = tmp_path / "oi"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    return tmp_path, bin_dir, home, work, base


def _run(node, *extra, env=None, tail=("--total_episodes", "64"), **opts):
    tmp, bin_dir, home, work, base = node
    o = {"base-model": str(base), "output-id": "model", "output-path": "./model_output"}
    o.update({k.replace("_", "-"): v for k, v in opts.items()})
    argv = ["bash", str(_SCRIPT)]
    for k, v in o.items():
        argv += [f"--{k}", v]
    argv += [*extra, "--", *tail]
    e = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp),
        "OPEN_INSTRUCT_HOME": str(home),
        "GRPO_LOG": str(tmp / "grpo.json"),
        "FIN_LOG": str(tmp / "fin.log"),
        "RAY_ADDRESS": "ray://elsewhere:10001",
    }
    e.update(env or {})
    proc = subprocess.run(
        argv, cwd=work, env=e, capture_output=True, text=True, check=False
    )
    log = (
        json.loads((tmp / "grpo.json").read_text())
        if (tmp / "grpo.json").exists()
        else None
    )
    return proc, log


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def _markers(stdout):
    return [ln for ln in stdout.splitlines() if ln.startswith("GB_ARTIFACT_ID:")]


class TestLaunch:
    def test_happy_path(self, node):
        tmp, _, home, work, base = node
        proc, log = _run(node)
        assert proc.returncode == 0, proc.stderr
        a = log["argv"]
        assert log["cwd"] == str(home)
        assert _flag(a, "--model_name_or_path") == str(base)
        assert _flag(a, "--output_dir") == f"{work}/model_output.partial"
        for flag, value in [
            ("--push_to_hub", "false"),
            ("--with_tracking", "false"),
            ("--try_auto_save_to_beaker", "false"),
            ("--try_launch_beaker_eval_jobs_on_weka", "false"),
            ("--dataset_cache_mode", "local"),
            ("--dataset_local_cache_dir", f"{work}/local_dataset_cache"),
            ("--save_freq", "-1"),
            ("--checkpoint_state_freq", "-1"),
        ]:
            assert _flag(a, flag) == value, flag
        # The build's args come last, so the step's flags are set before them.
        assert a[-2:] == ["--total_episodes", "64"]
        assert log["env"]["WANDB_MODE"] == "disabled"
        # Upstream launcher defaults (mason.py); vLLM needs the first one.
        assert log["env"]["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"
        assert log["env"]["VLLM_DISABLE_COMPILE_CACHE"] == "1"
        assert log["env"]["RAY_CGRAPH_get_timeout"] == "300"
        # Ray starts its own instance in a short fresh dir, removed at exit.
        assert log["env"]["RAY_ADDRESS"] is None
        assert log["env"]["RAY_TMPDIR"].startswith("/tmp/ray-")
        assert log["ray_tmp_exists"]
        assert not pathlib.Path(log["env"]["RAY_TMPDIR"]).exists()
        out = work / "model_output"
        assert (out / "config.json").is_file() and (out / "finalized").is_file()
        assert not (out / ".checkpoint_complete").exists()
        assert not (work / "model_output.partial").exists()
        assert _markers(proc.stdout) == [f"GB_ARTIFACT_ID:model GB_ARTIFACT_PATH:{out}"]
        assert (
            proc.stdout.splitlines()[-1]
            == f"GB_ARTIFACT_ID:model GB_ARTIFACT_PATH:{out}"
        )

    @pytest.mark.parametrize(
        "gpus,opts,learners,engines",
        [
            (2, {}, "1", "1"),
            (8, {}, "4", "4"),
            (3, {}, "1", "2"),
            (8, {"learners": "6", "engines": "2"}, "6", "2"),
            (8, {"learners": "2"}, "2", "6"),
            (8, {"engines": "2"}, "6", "2"),
        ],
    )
    def test_gpu_split(self, node, gpus, opts, learners, engines):
        _exe(node[1] / "nvidia-smi", _gpus(gpus))
        proc, log = _run(node, **opts)
        assert proc.returncode == 0, proc.stderr
        assert _flag(log["argv"], "--num_learners_per_node") == learners
        assert _flag(log["argv"], "--vllm_num_engines") == engines
        assert "--single_gpu_mode" not in log["argv"]

    def test_one_gpu_shares(self, node):
        _exe(node[1] / "nvidia-smi", _gpus(1))
        proc, log = _run(node)
        assert proc.returncode == 0, proc.stderr
        assert _flag(log["argv"], "--single_gpu_mode") == "true"
        assert _flag(log["argv"], "--num_learners_per_node") == "1"

    def test_skypilot_gpu_count_wins(self, node):
        proc, log = _run(node, env={"SKYPILOT_NUM_GPUS_PER_NODE": "4"})
        assert _flag(log["argv"], "--vllm_num_engines") == "2"

    def test_split_larger_than_the_node(self, node):
        proc, log = _run(node, learners="2", engines="2")
        assert proc.returncode == 1 and log is None
        assert "need more than the 2 GPUs" in proc.stderr

    @pytest.mark.parametrize(
        "opts, got",
        [
            ({"learners": "2"}, "got 2 and 0"),
            ({"learners": "3"}, "got 3 and -1"),
            ({"engines": "2"}, "got 0 and 2"),
        ],
    )
    def test_a_side_left_without_a_gpu(self, node, opts, got):
        proc, log = _run(node, **opts)
        assert proc.returncode == 1 and log is None
        assert "each need at least one of the 2 GPUs" in proc.stderr
        assert got in proc.stderr

    def test_no_gpus(self, node):
        _exe(node[1] / "nvidia-smi", "true\n")
        proc, log = _run(node)
        assert proc.returncode == 1 and "no GPUs" in proc.stderr

    def test_services(self, node):
        proc, log = _run(
            node,
            rm_url="http://10.0.0.5:8000/",
            rm_token_file="/shared/run/rm-server.token",
            code_url="http://10.0.0.6:1234",
            code_token_file="/shared/run/code-server.token",
        )
        assert proc.returncode == 0, proc.stderr
        assert log["env"]["RM_API_URL"] == "http://10.0.0.5:8000"
        assert log["env"]["RM_API_TOKEN_FILE"] == "/shared/run/rm-server.token"
        assert log["env"]["CODE_API_URL"] == "http://10.0.0.6:1234"
        assert log["env"]["CODE_API_TOKEN_FILE"] == "/shared/run/code-server.token"
        assert (
            _flag(log["argv"], "--code_api_url") == "http://10.0.0.6:1234/test_program"
        )

    def test_no_services(self, node):
        proc, log = _run(node)
        assert log["env"]["RM_API_URL"] is None
        assert log["env"]["RM_API_TOKEN_FILE"] is None
        assert "--code_api_url" not in log["argv"]

    def test_training_failure(self, node):
        proc, _ = _run(node, env={"FAKE_FAIL": "1"})
        assert proc.returncode == 3
        assert not _markers(proc.stdout)

    def test_no_model_saved(self, node):
        proc, _ = _run(node, env={"FAKE_NO_MODEL": "1"})
        assert proc.returncode == 1 and "holds no saved model" in proc.stderr
        assert not _markers(proc.stdout)

    def test_finalize_failure_registers_nothing(self, node):
        proc, _ = _run(node, env={"FAKE_FINALIZE_FAIL": "1"})
        assert proc.returncode == 1 and "could not be finalized" in proc.stderr
        assert not _markers(proc.stdout)

    def test_unsuitable_base_model_refused_before_training(self, node):
        proc, log = _run(node, env={"FAKE_MODEL_CHECK_FAIL": "1"})
        assert proc.returncode == 1 and log is None
        assert (
            "bad pad" in proc.stderr and "cannot be trained by grpo_fast" in proc.stderr
        )
        assert not _markers(proc.stdout)

    def test_output_overlapping_the_base_model_refused(self, node):
        proc, log = _run(node, output_path=str(node[4]))
        assert proc.returncode == 1 and log is None
        assert "overlaps the base_model" in proc.stderr

    def test_non_model_output_dir_refused(self, node):
        (node[3] / "model_output").mkdir()
        (node[3] / "model_output" / "notes.txt").write_text("x")
        proc, log = _run(node)
        assert proc.returncode == 1 and log is None
        assert "not a previous model" in proc.stderr

    def test_previous_model_replaced(self, node):
        out = node[3] / "model_output"
        out.mkdir()
        (out / "config.json").write_text('{"old": 1}')
        proc, _ = _run(node)
        assert proc.returncode == 0, proc.stderr
        assert (out / "config.json").read_text() == "{}"


class TestData:
    def _gsm(self, tmp):
        d = tmp / "ds" / "data"
        d.mkdir(parents=True)
        rows = [
            {
                "messages": [{"role": "user", "content": f"q{i}"}],
                "ground_truth": str(i),
                "dataset": "gsm8k",
            }
            for i in range(3)
        ]
        (d / "train-00000.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        (d / "test-00000.jsonl").write_text(json.dumps(rows[0]) + "\n")
        return tmp / "ds"

    def test_bound_dataset_is_converted(self, node):
        tmp, _, _, work, _ = node
        proc, log = _run(node, dataset=str(self._gsm(tmp)), dataset_samples="2")
        assert proc.returncode == 0, proc.stderr
        a = log["argv"]
        i = a.index("--dataset_mixer_list")
        # A directory, not the file: grpo_fast's tool discovery refuses a file path.
        assert a[i + 1] == f"{work}/model_output.partial/data"
        assert a[i + 2] == "2"
        assert _flag(a, "--dataset_mixer_list_splits") == "train"
        assert "openinstruct-rl: dataset: 3 rows (gsm8k 3)" in proc.stdout

    def test_general_reward_rows(self, node):
        tmp = node[0]
        # A failed run keeps the stage, so the converted file can be read.
        proc, log = _run(
            node,
            "--add-general-reward",
            dataset=str(self._gsm(tmp)),
            rm_url="http://rm:8000",
            env={"FAKE_FAIL": "1"},
        )
        data_file = pathlib.Path(
            log["argv"][log["argv"].index("--dataset_mixer_list") + 1], "train.jsonl"
        )
        row = json.loads(data_file.read_text().splitlines()[0])
        assert row["dataset"] == ["gsm8k", "general_rm"]
        assert json.loads(row["ground_truth"][1]) == {
            "messages": [{"role": "user", "content": "q0"}]
        }
        assert "general_rm 3, gsm8k 3" in proc.stdout

    def test_bad_dataset_fails_before_training(self, node):
        tmp = node[0]
        bad = tmp / "bad.jsonl"
        bad.write_text(
            json.dumps({"messages": [], "ground_truth": "1", "dataset": "gsm8k"}) + "\n"
        )
        proc, log = _run(node, dataset=str(bad))
        assert proc.returncode == 1 and log is None
        assert "could not be converted" in proc.stderr

    def test_bad_format(self, node):
        proc, log = _run(node, dataset_format="tsv")
        assert proc.returncode == 1 and "must be native or fork" in proc.stderr


class TestRungs:
    def test_rungs_register_mid_run(self, node):
        tmp, _, _, work, _ = node
        proc, log = _run(
            node,
            hf_rungs="step:4,6",
            rung_watch_interval="1",
            env={"FAKE_RUNGS": "2,4,6", "FAKE_RUN_SECONDS": "3"},
        )
        assert proc.returncode == 0, proc.stderr
        assert _flag(log["argv"], "--save_freq") == "2"
        assert _flag(log["argv"], "--checkpoint_state_freq") == "2"
        rungs = work / "model_output.rungs"
        lines = proc.stdout.splitlines()
        end = lines.index("FAKE_TRAIN_END")
        for n in (4, 6):
            m = f"GB_ARTIFACT_ID:model_step_{n} GB_ARTIFACT_PATH:{rungs}/step_{n}"
            assert lines.index(m) < end, "registered mid-run"
            assert (rungs / f"step_{n}" / "finalized").is_file()
            assert not (rungs / f"step_{n}" / ".checkpoint_complete").exists()
        # step_2 is a save_freq multiple, not a declared rung: never registered.
        assert not (rungs / "step_2").exists()
        assert "model_step_2" not in proc.stdout
        assert _markers(proc.stdout)[-1].startswith(
            "GB_ARTIFACT_ID:model GB_ARTIFACT_PATH:"
        )

    def test_training_ending_mid_finalize_still_registers_the_rung(self, node):
        # The watcher is stopped while it finalizes step_2, after moving the
        # checkpoint out of grpo_fast's tree: it finishes that rung (finalize, mark,
        # marker) before it exits, or the final sweep would find nothing to move.
        tmp, _, _, work, _ = node
        rungs = work / "model_output.rungs"
        proc, _ = _run(
            node,
            hf_rungs="step:2",
            rung_watch_interval="1",
            env={
                "FAKE_RUNGS": "2",
                "FAKE_RUN_SECONDS": "2",
                "FAKE_FINALIZE_SLEEP": "3",
            },
        )
        assert proc.returncode == 0, proc.stderr
        lines = proc.stdout.splitlines()
        assert lines.index("FAKE_TRAIN_END") < lines.index(
            "openinstruct-rl: rung step_2 finalized"
        ), "the TERM landed mid-finalize"
        marker = f"GB_ARTIFACT_ID:model_step_2 GB_ARTIFACT_PATH:{rungs}/step_2"
        assert lines.count(marker) == 1
        done = (tmp / "fin.log").read_text().split()
        assert done.count(f"{rungs}/step_2") == 1

    def test_rung_never_written_fails(self, node):
        proc, _ = _run(node, hf_rungs="step:4", env={"FAKE_RUNGS": "2"})
        assert proc.returncode == 1
        assert "rung step_4 was never saved" in proc.stderr

    def test_incomplete_rung_not_registered(self, node):
        proc, _ = _run(
            node,
            hf_rungs="step:4",
            env={"FAKE_RUNGS": "4", "FAKE_RUNGS_INCOMPLETE": "4"},
        )
        assert proc.returncode == 1
        assert "model_step_4" not in proc.stdout

    def test_rung_written_before_a_failure_still_registers(self, node):
        proc, _ = _run(
            node, hf_rungs="step:2", env={"FAKE_RUNGS": "2", "FAKE_FAIL": "1"}
        )
        assert proc.returncode == 3
        assert any("model_step_2" in m for m in _markers(proc.stdout))

    @pytest.mark.parametrize(
        "bad,shown",
        [
            ("epoch:1", "must be step:<N>"),
            ("step:1", "before grpo_fast's first save"),
            ("step:2,2", "listed twice"),
            ("step:a", "not a comma-separated list"),
        ],
    )
    def test_bad_rungs(self, node, bad, shown):
        proc, log = _run(node, hf_rungs=bad)
        assert proc.returncode == 1 and log is None
        assert shown in proc.stderr

    def test_old_rungs_cleared(self, node):
        work = node[3]
        old = work / "model_output.rungs" / "step_9"
        old.mkdir(parents=True)
        proc, _ = _run(node, hf_rungs="step:2", env={"FAKE_RUNGS": "2"})
        assert proc.returncode == 0, proc.stderr
        assert not old.exists()

    def test_foreign_rungs_dir_refused(self, node):
        work = node[3]
        (work / "r").mkdir()
        (work / "r" / "keep.txt").write_text("x")
        proc, log = _run(node, hf_rungs="step:2", rungs_path="./r")
        assert proc.returncode == 1 and log is None
        assert "not a rung dir" in proc.stderr

    def test_no_token_file_no_variable(self, node):
        proc, log = _run(node)
        assert proc.returncode == 0, proc.stderr
        assert log["env"]["CODE_API_TOKEN_FILE"] is None

    def test_a_token_file_needs_the_code_url(self, node):
        proc, log = _run(node, code_token_file="/shared/run/code-server.token")
        assert proc.returncode == 1 and log is None
        assert "--code-token-file needs --code-url" in proc.stderr

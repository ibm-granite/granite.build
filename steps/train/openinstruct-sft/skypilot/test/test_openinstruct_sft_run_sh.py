# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_sft_run.sh.

`accelerate`, `nvidia-smi` and `python` are stubs on PATH: the fake accelerate logs
its argv, cwd and tracking env, then (like finetune.py) writes config.json into the
--output_dir it was given, unless told not to; the fake python logs the finalize
call and marks the model it was handed (test_openinstruct_sft_finalize.py covers
the real finalize). So these pin the SHELL the step
runs: the launch argv, ClearML on/off, the staging swap, and the markers. Real
training is the build tests' job.
"""

import json
import pathlib
import stat
import subprocess

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "openinstruct_sft_run.sh"
)

_ACCELERATE = """#!/usr/bin/env bash
python3 - "$@" <<'PY'
import json, os, sys
argv = sys.argv[1:]
rec = {"argv": argv, "cwd": os.getcwd(),
       "env": {k: os.environ.get(k) for k in ("WANDB_MODE", "CLEARML_PROJECT", "CLEARML_TASK")}}
with open(os.environ["ACC_LOG"], "w") as f:
    json.dump(rec, f)
# --hf_rungs: write each rung named in FAKE_RUNGS (as finetune_hf_rungs.py does:
# the model, then COMPLETED), except those in FAKE_RUNGS_INCOMPLETE, which get no
# COMPLETED. FAKE_RUN_SECONDS keeps "training" going after the rungs, so the
# watcher registers them mid-run; FAKE_TRAIN_END marks the end on stdout.
if "--hf_rungs_dir" in argv:
    import time
    rdir = argv[argv.index("--hf_rungs_dir") + 1]
    incomplete = os.environ.get("FAKE_RUNGS_INCOMPLETE", "").split(",")
    for name in filter(None, os.environ.get("FAKE_RUNGS", "").split(",")):
        d = os.path.join(rdir, name)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "config.json"), "w").write("{}")
        if name not in incomplete:
            open(os.path.join(d, "COMPLETED"), "w").write("COMPLETED")
    time.sleep(float(os.environ.get("FAKE_RUN_SECONDS", "0")))
    print("FAKE_TRAIN_END", flush=True)
if os.environ.get("FAKE_FAIL"):
    sys.exit(3)
out = argv[argv.index("--output_dir") + 1]
os.makedirs(out, exist_ok=True)
if not os.environ.get("FAKE_NO_MODEL"):
    open(os.path.join(out, "config.json"), "w").write("{}")
PY
"""

# The image venv's `python`, which the run script calls only for the finalize step.
_PYTHON = """#!/usr/bin/env bash
python3 - "$@" <<'PY'
import json, os, sys
argv = sys.argv[1:]
with open(os.environ["FIN_LOG"], "w") as f:
    json.dump(argv, f)
d = argv[argv.index("--model-dir") + 1]
# Every finalize call, in order (FIN_LOG keeps only the last).
with open(os.environ["FIN_LOG"] + ".all", "a") as f:
    f.write(d + "\\n")
if os.environ.get("FAKE_FINALIZE_FAIL"):
    sys.exit(1)
bad = os.environ.get("FAKE_FINALIZE_FAIL_RUNG")
if bad and d.endswith("/" + bad):
    sys.exit(1)
# FAKE_FINALIZE_SLEEP: a slow rung finalize, so training can end mid-finalize.
if ".rungs/" in d:
    import time
    time.sleep(float(os.environ.get("FAKE_FINALIZE_SLEEP", "0")))
open(os.path.join(d, "finalized"), "w").write("")
PY
"""


def _exe(path: pathlib.Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def node(tmp_path):
    """A fake node: stub bin dir, an OPEN_INSTRUCT_HOME, a work dir."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _exe(bin_dir / "accelerate", _ACCELERATE)
    _exe(bin_dir / "python", _PYTHON)
    _exe(
        bin_dir / "nvidia-smi",
        'echo "GPU 0: NVIDIA A10G (UUID: x)"\necho "GPU 1: NVIDIA A10G (UUID: y)"\n',
    )
    home = tmp_path / "oi"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    return tmp_path, bin_dir, home, work


def _run(
    node, *extra_args, env=None, tail=("--dataset_mixer_list", "ds", "1.0"), **opts
):
    tmp, bin_dir, home, work = node
    o = {
        "base-model": "/staged/base",
        "output-id": "model",
        "output-path": "./model_output",
        "mixed-precision": "bf16",
        "deepspeed-config": "stage3_no_offloading_accelerate.conf",
        "clearml-mode": "off",
        "clearml-project": "",
        "clearml-task": "",
    }
    o.update({k.replace("_", "-"): v for k, v in opts.items()})
    argv = ["bash", str(_SCRIPT)]
    for k, v in o.items():
        argv += [f"--{k}", v]
    argv += [*extra_args, "--", *tail]
    e = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp),
        "OPEN_INSTRUCT_HOME": str(home),
        "ACC_LOG": str(tmp / "acc.json"),
        "FIN_LOG": str(tmp / "finalize.json"),
        "SKYPILOT_NUM_GPUS_PER_NODE": "1",
        "OPEN_INSTRUCT_COMMIT": "26de99604002d6a7b25a2c5f2ee880e388a21dca",
    }
    e.update(env or {})
    e = {k: v for k, v in e.items() if v is not None}
    proc = subprocess.run(
        argv, capture_output=True, text=True, env=e, cwd=work, check=False
    )
    log = tmp / "acc.json"
    rec = json.loads(log.read_text()) if log.exists() else None
    return proc, rec


def _opt(argv, name):
    return argv[argv.index(name) + 1]


def _markers(proc):
    return [ln for ln in proc.stdout.splitlines() if ln.startswith("GB_")]


class TestLaunch:
    def test_launch_argv(self, node):
        proc, rec = _run(node)
        assert proc.returncode == 0, proc.stderr
        argv = rec["argv"]
        assert argv[: argv.index("open_instruct/finetune.py")] == [
            "launch",
            "--mixed_precision",
            "bf16",
            "--num_machines",
            "1",
            "--num_processes",
            "1",
            "--use_deepspeed",
            "--deepspeed_config_file",
            "configs/ds_configs/stage3_no_offloading_accelerate.conf",
        ]
        assert rec["cwd"] == str(node[2])

    def test_step_owned_flags_then_build_args(self, node):
        proc, rec = _run(
            node, tail=("--dataset_mixer_list", "ds", "1.0", "--max_train_steps", "3")
        )
        ft = rec["argv"][rec["argv"].index("open_instruct/finetune.py") + 1 :]
        stage = str(node[3] / "model_output.partial")
        assert ft == [
            "--model_name_or_path",
            "/staged/base",
            "--output_dir",
            stage,
            "--do_not_randomize_output_dir",
            "--push_to_hub",
            "false",
            "--try_launch_beaker_eval_jobs",
            "false",
            "--try_auto_save_to_beaker",
            "false",
            "--dataset_cache_mode",
            "local",
            "--dataset_local_cache_dir",
            str(node[3] / "local_dataset_cache"),
            "--dataset_mixer_list",
            "ds",
            "1.0",
            "--max_train_steps",
            "3",
        ]

    def test_no_deepspeed(self, node):
        _, rec = _run(node, deepspeed_config="")
        assert "--use_deepspeed" not in rec["argv"]

    def test_accelerate_config_file(self, node):
        proc, rec = _run(
            node, deepspeed_config="", accelerate_config="fsdp_full_shard.yaml"
        )
        assert proc.returncode == 0, proc.stderr
        argv = rec["argv"]
        cfg = str(_SCRIPT.parent / "accelerate" / "fsdp_full_shard.yaml")
        # The file first, so the command-line flags override its keys.
        assert argv[: argv.index("open_instruct/finetune.py")] == [
            "launch",
            "--config_file",
            cfg,
            "--mixed_precision",
            "bf16",
            "--num_machines",
            "1",
            "--num_processes",
            "1",
        ]

    def test_accelerate_and_deepspeed_refused(self, node):
        proc, rec = _run(node, accelerate_config="fsdp_full_shard.yaml")
        assert proc.returncode == 1
        assert "both set" in proc.stderr
        assert rec is None

    @pytest.mark.parametrize("bad", ["missing.yaml", "../x.yaml"])
    def test_bad_accelerate_config_refused(self, node, bad):
        proc, rec = _run(node, deepspeed_config="", accelerate_config=bad)
        assert proc.returncode == 1
        assert "openinstruct-sft: ERROR" in proc.stderr
        assert rec is None

    def test_gpu_count_from_skypilot(self, node):
        _, rec = _run(node, env={"SKYPILOT_NUM_GPUS_PER_NODE": "4"})
        assert _opt(rec["argv"], "--num_processes") == "4"

    def test_gpu_count_falls_back_to_nvidia_smi(self, node):
        _, rec = _run(node, env={"SKYPILOT_NUM_GPUS_PER_NODE": None})
        assert _opt(rec["argv"], "--num_processes") == "2"

    def test_no_gpus_fails_before_training(self, node):
        _exe(node[1] / "nvidia-smi", "exit 9\n")
        proc, rec = _run(node, env={"SKYPILOT_NUM_GPUS_PER_NODE": None})
        assert proc.returncode == 1
        assert "no GPUs" in proc.stderr
        assert rec is None


class TestClearml:
    _CREDS = {
        "CLEARML_API_HOST": "https://h",
        "CLEARML_API_ACCESS_KEY": "a",
        "CLEARML_API_SECRET_KEY": "s",
    }

    def test_off_adds_no_tracking_flags(self, node):
        _, rec = _run(node, clearml_mode="off", env=self._CREDS)
        assert "--with_tracking" not in rec["argv"]
        assert rec["env"]["WANDB_MODE"] == "disabled"

    def test_on_tracks_with_wandb_disabled(self, node):
        _, rec = _run(
            node, clearml_mode="on", clearml_project="proj", clearml_task="t1"
        )
        ft = rec["argv"]
        i = ft.index("--with_tracking")
        assert ft[i : i + 6] == [
            "--with_tracking",
            "--report_to",
            "wandb",
            "clearml",
            "--wandb_entity",
            "none",
        ]
        assert rec["env"] == {
            "WANDB_MODE": "disabled",
            "CLEARML_PROJECT": "proj",
            "CLEARML_TASK": "t1",
        }

    def test_on_default_names(self, node):
        _, rec = _run(node, clearml_mode="on")
        assert rec["env"]["CLEARML_PROJECT"] == "openinstruct-sft"
        assert rec["env"]["CLEARML_TASK"] == "finetune"

    def test_auto_needs_all_three_creds(self, node):
        _, rec = _run(node, clearml_mode="auto", env={"CLEARML_API_HOST": "https://h"})
        assert "--with_tracking" not in rec["argv"]
        _, rec = _run(node, clearml_mode="auto", env=self._CREDS)
        assert "--with_tracking" in rec["argv"]

    def test_bad_mode_refused(self, node):
        proc, rec = _run(node, clearml_mode="maybe")
        assert proc.returncode == 1 and rec is None


class TestOutput:
    def test_markers_last_and_absolute(self, node):
        proc, _ = _run(node)
        out = node[3] / "model_output"
        assert _markers(proc) == [
            "GB_STEP_METADATA_KEY:open_instruct_commit GB_STEP_METADATA_VALUE:26de99604002d6a7b25a2c5f2ee880e388a21dca",
            f"GB_ARTIFACT_ID:model GB_ARTIFACT_PATH:{out}",
        ]
        assert proc.stdout.splitlines()[-1].startswith("GB_ARTIFACT_ID:model ")
        assert (out / "config.json").is_file()
        assert not (node[3] / "model_output.partial").exists()

    def test_absolute_output_path(self, node):
        target = node[0] / "shared" / "m"
        proc, _ = _run(node, output_path=str(target) + "/")
        assert f"GB_ARTIFACT_PATH:{target}" in proc.stdout

    def test_rerun_replaces_previous_model(self, node):
        _run(node)
        (node[3] / "model_output" / "old.bin").write_text("x")
        proc, _ = _run(node)
        assert proc.returncode == 0, proc.stderr
        assert not (node[3] / "model_output" / "old.bin").exists()

    def test_stale_partial_is_cleared(self, node):
        stale = node[3] / "model_output.partial"
        (stale / "step_20").mkdir(parents=True)
        proc, _ = _run(node)
        assert proc.returncode == 0
        assert not (node[3] / "model_output" / "step_20").exists()

    def test_refuses_non_model_dir_before_training(self, node):
        d = node[3] / "model_output"
        d.mkdir()
        (d / "precious.txt").write_text("x")
        proc, rec = _run(node)
        assert proc.returncode == 1 and rec is None
        assert "not a previous model" in proc.stderr
        assert (d / "precious.txt").exists()

    @pytest.mark.parametrize(
        "where",
        ["same", "same-trailing-slash", "relative", "via-symlink", "output-inside"],
    )
    def test_refuses_output_overlapping_the_base_model(self, node, where):
        # The base model has a config.json, so it passes the "previous model"
        # check, and a successful run would `rm -rf` it. Refuse before training.
        tmp, _, _, work = node
        base = work / "base"
        base.mkdir()
        (base / "config.json").write_text("{}")
        (tmp / "link").symlink_to(base)
        out = {
            "same": str(base),
            "same-trailing-slash": f"{base}/",
            "relative": "./base",
            "via-symlink": str(tmp / "link"),
            "output-inside": str(base / "sub"),
        }[where]
        proc, rec = _run(node, base_model=str(base), output_path=out)
        assert proc.returncode == 1 and rec is None
        assert "overlaps the base_model" in proc.stderr
        assert (base / "config.json").is_file()

    def test_refuses_base_model_inside_the_output(self, node):
        _, _, _, work = node
        out = work / "model_output"
        (out / "base").mkdir(parents=True)
        (out / "config.json").write_text("{}")
        (out / "base" / "config.json").write_text("{}")
        proc, rec = _run(node, base_model=str(out / "base"), output_path=str(out))
        assert proc.returncode == 1 and rec is None
        assert "overlaps the base_model" in proc.stderr

    def test_refuses_a_base_model_at_the_staging_dir(self, node):
        # <output_path>.partial is cleared before training, so it must not be
        # the base model either.
        _, _, _, work = node
        base = work / "model_output.partial"
        base.mkdir()
        (base / "config.json").write_text("{}")
        proc, rec = _run(node, base_model=str(base))
        assert proc.returncode == 1 and rec is None
        assert "overlaps the base_model" in proc.stderr
        assert (base / "config.json").is_file()

    def test_sibling_with_a_shared_prefix_is_not_an_overlap(self, node):
        _, _, _, work = node
        base = work / "model"
        base.mkdir()
        (base / "config.json").write_text("{}")
        proc, _ = _run(node, base_model=str(base), output_path=str(work / "model2"))
        assert proc.returncode == 0, proc.stderr
        assert (base / "config.json").is_file()

    def test_no_model_saved_means_no_marker(self, node):
        proc, _ = _run(node, env={"FAKE_NO_MODEL": "1"})
        assert proc.returncode == 1
        assert "no config.json" in proc.stderr
        assert _markers(proc) == []

    def test_finalized_before_registering(self, node):
        proc, _ = _run(node)
        assert proc.returncode == 0, proc.stderr
        argv = json.loads((node[0] / "finalize.json").read_text())
        assert argv[0].endswith("/openinstruct_sft_finalize.py")
        assert argv[1:] == [
            "--model-dir",
            str(node[3] / "model_output.partial"),
            "--base-model",
            "/staged/base",
        ]
        # It ran on the staged model, which then became output_path.
        assert (node[3] / "model_output" / "finalized").is_file()

    def test_finalize_failure_registers_nothing(self, node):
        proc, _ = _run(node, env={"FAKE_FINALIZE_FAIL": "1"})
        assert proc.returncode == 1
        assert "could not be finalized" in proc.stderr
        assert _markers(proc) == []
        assert not (node[3] / "model_output").exists()

    def test_no_model_saved_is_not_finalized(self, node):
        _run(node, env={"FAKE_NO_MODEL": "1"})
        assert not (node[0] / "finalize.json").exists()

    def test_training_failure_propagates(self, node):
        proc, _ = _run(node, env={"FAKE_FAIL": "1"})
        assert proc.returncode == 3
        assert _markers(proc) == []

    @pytest.mark.parametrize("bad", ["my model", 'a"b'])
    def test_bad_output_id(self, node, bad):
        proc, rec = _run(node, output_id=bad)
        assert proc.returncode == 1 and rec is None


class TestRungs:
    """--hf-rungs: the watcher finalizes and registers each rung mid-run."""

    @staticmethod
    def _rungs(proc):
        return [m for m in _markers(proc) if "_epoch_" in m or "_step_" in m]

    @staticmethod
    def _final(proc):
        return [m for m in _markers(proc) if m.startswith("GB_ARTIFACT_ID:model ")]

    def test_off_by_default(self, node):
        proc, rec = _run(node)
        assert proc.returncode == 0, proc.stderr
        assert "--hf_rungs" not in rec["argv"]
        assert not (node[3] / "model_output.rungs").exists()

    def test_rungs_registered_then_the_final_model(self, node):
        work = node[3]
        proc, rec = _run(
            node, env={"FAKE_RUNGS": "epoch_1,epoch_2"}, hf_rungs="epoch:1,2"
        )
        assert proc.returncode == 0, proc.stderr
        rungs = work / "model_output.rungs"
        assert _opt(rec["argv"], "--hf_rungs") == "epoch:1,2"
        assert _opt(rec["argv"], "--hf_rungs_dir") == str(rungs)
        assert self._rungs(proc) == [
            f"GB_ARTIFACT_ID:model_epoch_1 GB_ARTIFACT_PATH:{rungs}/epoch_1",
            f"GB_ARTIFACT_ID:model_epoch_2 GB_ARTIFACT_PATH:{rungs}/epoch_2",
        ]
        assert _markers(proc)[-1] == (
            f"GB_ARTIFACT_ID:model GB_ARTIFACT_PATH:{work}/model_output"
        )
        for n in (1, 2):
            assert (rungs / f"epoch_{n}" / "finalized").is_file()
        # Each rung is finalized once, like the final model.
        done = (node[0] / "finalize.json.all").read_text().split()
        assert done == [
            f"{rungs}/epoch_1",
            f"{rungs}/epoch_2",
            f"{work}/model_output.partial",
        ]

    def test_rungs_registered_while_training_runs(self, node):
        proc, _ = _run(
            node,
            env={"FAKE_RUNGS": "step_2", "FAKE_RUN_SECONDS": "4"},
            hf_rungs="step:2",
            rung_watch_interval="1",
        )
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout.splitlines()
        marker = next(i for i, ln in enumerate(out) if "model_step_2" in ln)
        assert marker < out.index("FAKE_TRAIN_END")

    def test_training_ending_mid_finalize_still_registers_the_rung(self, node):
        # The watcher is stopped while it finalizes step_2: it finishes that rung
        # (finalize, mark, marker) before it exits, and the rung is finalized and
        # registered exactly once.
        rungs = node[3] / "model_output.rungs"
        proc, _ = _run(
            node,
            env={
                "FAKE_RUNGS": "step_2",
                "FAKE_RUN_SECONDS": "2",
                "FAKE_FINALIZE_SLEEP": "3",
            },
            hf_rungs="step:2",
            rung_watch_interval="1",
        )
        assert proc.returncode == 0, proc.stderr
        out = proc.stdout.splitlines()
        assert out.index("FAKE_TRAIN_END") < out.index(
            "openinstruct-sft: rung step_2 finalized"
        ), "the TERM landed mid-finalize"
        assert self._rungs(proc) == [
            f"GB_ARTIFACT_ID:model_step_2 GB_ARTIFACT_PATH:{rungs}/step_2"
        ]
        done = (node[0] / "finalize.json.all").read_text().split()
        assert done.count(f"{rungs}/step_2") == 1

    def test_output_id_prefixes_the_rung_ids(self, node):
        proc, _ = _run(
            node, env={"FAKE_RUNGS": "step_3"}, hf_rungs="step:3", output_id="sft"
        )
        assert proc.returncode == 0, proc.stderr
        assert self._rungs(proc)[0].startswith("GB_ARTIFACT_ID:sft_step_3 ")

    def test_rungs_path(self, node):
        work = node[3]
        proc, rec = _run(
            node, env={"FAKE_RUNGS": "epoch_1"}, hf_rungs="epoch:1", rungs_path="r/x"
        )
        assert proc.returncode == 0, proc.stderr
        assert _opt(rec["argv"], "--hf_rungs_dir") == str(work / "r" / "x")

    def test_a_rung_never_written_fails_the_step(self, node):
        proc, _ = _run(node, env={"FAKE_RUNGS": "epoch_1"}, hf_rungs="epoch:1,2")
        assert proc.returncode != 0
        assert "rung epoch_2 was never written" in proc.stderr
        assert self._final(proc) == []

    def test_an_incomplete_rung_is_not_registered(self, node):
        proc, _ = _run(
            node,
            env={"FAKE_RUNGS": "epoch_1", "FAKE_RUNGS_INCOMPLETE": "epoch_1"},
            hf_rungs="epoch:1",
        )
        assert proc.returncode != 0
        assert self._rungs(proc) == []
        assert "rung epoch_1 was never written" in proc.stderr

    def test_a_rung_finalize_failure_fails_the_step(self, node):
        proc, _ = _run(
            node,
            env={
                "FAKE_RUNGS": "epoch_1,epoch_2",
                "FAKE_FINALIZE_FAIL_RUNG": "epoch_1",
            },
            hf_rungs="epoch:1,2",
        )
        assert proc.returncode != 0
        assert "rung epoch_1 in" in proc.stderr
        assert "could not be finalized" in proc.stderr
        assert [m.split()[0] for m in self._rungs(proc)] == [
            "GB_ARTIFACT_ID:model_epoch_2"
        ]
        assert self._final(proc) == []

    def test_rungs_written_before_a_training_failure_are_registered(self, node):
        proc, _ = _run(
            node, env={"FAKE_RUNGS": "epoch_1", "FAKE_FAIL": "1"}, hf_rungs="epoch:1,2"
        )
        assert proc.returncode == 3
        assert "training failed (exit 3)" in proc.stderr
        assert [m.split()[0] for m in self._rungs(proc)] == [
            "GB_ARTIFACT_ID:model_epoch_1"
        ]
        assert self._final(proc) == []

    def test_a_previous_runs_rungs_are_cleared(self, node):
        old = node[3] / "model_output.rungs" / "epoch_9"
        old.mkdir(parents=True)
        (old / "COMPLETED").write_text("COMPLETED")
        proc, _ = _run(node, env={"FAKE_RUNGS": "epoch_1"}, hf_rungs="epoch:1")
        assert proc.returncode == 0, proc.stderr
        assert not old.exists()

    def test_refuses_a_rungs_path_holding_other_files(self, node):
        keep = node[3] / "model_output.rungs" / "notes.txt"
        keep.parent.mkdir()
        keep.write_text("x")
        proc, rec = _run(node, env={"FAKE_RUNGS": "epoch_1"}, hf_rungs="epoch:1")
        assert proc.returncode != 0
        assert "not a rung dir" in proc.stderr
        assert rec is None and keep.is_file()

    @pytest.mark.parametrize(
        "where",
        ["./model_output", "./model_output/r", "./model_output.partial", "/staged"],
    )
    def test_refuses_a_rungs_path_overlapping_output_or_base(self, node, where):
        proc, rec = _run(node, hf_rungs="epoch:1", rungs_path=where)
        assert proc.returncode != 0
        assert "overlaps" in proc.stderr
        assert rec is None

    @pytest.mark.parametrize(
        "bad",
        [
            "epoch",
            "epochs:1",
            "epoch:",
            "epoch:0",
            "epoch:01",
            "step:a",
            "epoch:1,1",
            "epoch:1,",
            "epoch:,1",
            "epoch:1,,2",
            "step:-1",
        ],
    )
    def test_bad_rungs_refused_before_training(self, node, bad):
        proc, rec = _run(node, hf_rungs=bad)
        assert proc.returncode != 0
        assert "--hf-rungs" in proc.stderr
        assert rec is None

    @pytest.mark.parametrize("bad", ["0", "x", ""])
    def test_bad_watch_interval_refused(self, node, bad):
        proc, rec = _run(node, rung_watch_interval=bad)
        assert proc.returncode != 0
        assert "--rung-watch-interval" in proc.stderr
        assert rec is None

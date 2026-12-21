# SPDX-License-Identifier: Apache-2.0

"""Render tests for the lm-engine-pretrain launcher.

The ``run:`` block is filled with gbserver's strict renderer
(``fill_template(..., strict=True)``, the launcher-config fill in
``targetsteprun.py``: StrictUndefined plus the ``raise_error`` global), and the
result is compared against ``golden_run_scripts.json`` for three shapes: a
single-node train, a two-node train with mid-run emission and cluster NCCL
facts, and the data-check phase. The golden file makes an accidental change to
the job's environment visible in review.

The quoting test runs the rendered block for real, with a stub
``src/run_pretrain.sh`` that dumps its environment, so what the script receives
is checked after bash has unquoted it. Mode 1 only (no build).
"""

import json
import pathlib
import re
import subprocess

import pytest
import render_config as rc  # conftest.py puts src/ on sys.path
import yaml

from gbserver.types.stepconfig import StepEnvironmentTypeConfig
from gbserver.utils.template import fill_objtemplate, fill_template

_STEP_DIR = pathlib.Path(__file__).resolve().parent.parent
_TEMPLATE = yaml.safe_load((_STEP_DIR / "step-template.yaml").read_text())
_SKY = _TEMPLATE["environment_configs"]["Skypilot"]
_LAUNCHER = _SKY["launchers"]["lm-engine-pretrain"]["config"]
_GOLDEN_PATH = pathlib.Path(__file__).resolve().parent / "golden_run_scripts.json"
_GOLDEN = json.loads(_GOLDEN_PATH.read_text())

_STUB = (
    "#!/usr/bin/env bash\n"
    "python3 -c 'import json,os; print(json.dumps({k: v for k, v in "
    'os.environ.items() if k.split("_")[0] in ("LME", "TRAIN", "NCCL", "WANDB", "GB")}))\'\n'
)

# The config each golden case renders from, as overrides on the template defaults.
# train_dir is required by the render, so every case sets it.
_CASES = {
    "single_node_train": {
        "image": "quay.io/granitebuild/gb-step-lm-engine:v0.1.0",
        "train_dir": "/shared/runs/g4-350m/train",
        "lme": {"experiment": "g4-350m", "max_steps": 4000},
    },
    "two_node_train_emit": {
        "image": "quay.io/granitebuild/gb-step-lm-engine:v0.1.0",
        "train_dir": "/shared/runs/g4-350m/train",
        "lme": {"experiment": "g4-350m", "max_steps": 4000},
        "ckpt_rungs": "2000,4000",
        "emit_checkpoint_artifacts": True,
        "checkpoint_watch_interval_seconds": 120,
        "resume_from_checkpoint_dir": "/shared/runs/earlier/train",
        "nccl_debug": "INFO",
        "nccl_env": {
            "NCCL_SOCKET_IFNAME": "eth0",
            "NCCL_IB_HCA": "example_hca0,example_hca1",
            "NCCL_CROSS_NIC": 1,
        },
        "wandb": {
            "project": "g4-pretrain",
            "mode": "online",
            "name": "g4-350m",
            "entity": "granite",
        },
        "compute_config": {"num_nodes": 2, "num_gpus_per_node": 8},
    },
    "data_check": {
        "image": "quay.io/granitebuild/gb-step-lm-engine:v0.1.0",
        "train_dir": "/shared/runs/g4-350m/train",
        "phase": "data-check",
        "lme": {"experiment": "g4-350m", "dataset_path": "/shared/corpus"},
    },
}

# The manifest phase: no train_dir, only what cos_manifest.py needs.
_CASES["manifest"] = {
    "image": "quay.io/granitebuild/gb-step-lm-engine:v0.1.0",
    "phase": "manifest",
    "cos_endpoint": "https://s3.example.invalid",
    "cos_region": "example-region",
    "manifest": {
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "datasets": ["sub_a", "sub_b"],
        "out_dir": "/shared/manifests/example",
        "limit": 50,
    },
}

# COS streaming on, with fake site facts. _with_cos merges the lme knobs into the
# case's own, since a plain dict(case, **_COS) would replace the case's lme whole.
_COS = {
    "lme": {"cos_stream": True, "cos_bucket": "example-bucket"},
    "cos_endpoint": "https://s3.example.invalid",
    "cos_region": "example-region",
}


def _with_cos(case: str, **over) -> dict:
    lme = {**_CASES[case]["lme"], **_COS["lme"], **over.pop("lme", {})}
    return {**_CASES[case], **_COS, "lme": lme, **over}


_CASES["cos_train"] = _with_cos("single_node_train")


def _cfg(over: dict | None = None) -> dict:
    cfg = json.loads(json.dumps(_TEMPLATE["config"]))
    for key, value in (over or {}).items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key] = dict(cfg[key], **value)
        else:
            cfg[key] = value
    return cfg


def _render(over: dict | None = None) -> str:
    return fill_template(_LAUNCHER["run"], {"config": _cfg(over)}, strict=True)


def _render_error(over: dict | None = None) -> str:
    """The ``raise_error`` message a failing fill carries."""
    with pytest.raises(RuntimeError) as exc:
        fill_objtemplate(_LAUNCHER, {"config": _cfg(over)}, strict=True)
    err = exc.value
    while err.__cause__ is not None:
        err = err.__cause__
    assert isinstance(err, ValueError), repr(err)
    return str(err)


# ── the goldens ────────────────────────────────────────────────────────────────


def test_the_golden_file_covers_exactly_the_cases():
    assert set(_GOLDEN) == set(_CASES)


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_rendered_run_block_matches_its_golden(case):
    """Regenerate with `python test/golden_run_scripts.py` after a deliberate change."""
    assert _render(_CASES[case]).splitlines() == _GOLDEN[case]


@pytest.mark.parametrize("case", sorted(_CASES))
def test_every_rendered_run_block_is_valid_bash(case):
    proc = subprocess.run(["bash", "-n"], input=_render(_CASES[case]), text=True)
    assert proc.returncode == 0


def test_an_undefined_value_fails_the_render():
    cfg = _cfg(_CASES["single_node_train"])
    del cfg["nccl_debug"]
    with pytest.raises(RuntimeError):
        fill_template(_LAUNCHER["run"], {"config": cfg}, strict=True)


# ── what the environment says ──────────────────────────────────────────────────


def test_a_single_node_run_disables_ib_and_skips_the_cluster_facts():
    run = _render(
        dict(_CASES["single_node_train"], nccl_env={"NCCL_IB_HCA": "example_hca0"})
    )
    assert "export NCCL_IB_DISABLE=1" in run
    assert "NCCL_IB_HCA" not in run


def test_a_multi_node_run_exports_the_cluster_facts_verbatim():
    run = _render(_CASES["two_node_train_emit"])
    assert "export NCCL_IB_DISABLE=1" not in run
    # dictsort, so the goldens and a review diff are stable.
    assert run.index("export NCCL_CROSS_NIC=") < run.index("export NCCL_IB_HCA=")
    assert "export NCCL_SOCKET_IFNAME='eth0'" in run
    assert "export NCCL_DEBUG='INFO'" in run


def test_a_single_node_run_still_gets_the_nccl_run_knobs():
    """nccl_timeout and nccl_debug_subsys are not cluster facts: one node gets them too."""
    run = _render(
        dict(
            _CASES["single_node_train"],
            nccl_timeout="600000",
            nccl_debug_subsys="INIT,ENV",
        )
    )
    assert "export NCCL_IB_DISABLE=1" in run
    assert "export NCCL_TIMEOUT='600000'" in run
    assert "export NCCL_DEBUG_SUBSYS='INIT,ENV'" in run


def test_the_default_nccl_timeout_is_exported_on_one_node():
    assert "export NCCL_TIMEOUT='10800000'" in _render(_CASES["single_node_train"])


@pytest.mark.parametrize("subsys", ["", "  ", None])
def test_an_empty_nccl_debug_subsys_is_not_exported(subsys):
    for case in ("single_node_train", "two_node_train_emit"):
        run = _render(dict(_CASES[case], nccl_debug_subsys=subsys))
        assert "NCCL_DEBUG_SUBSYS" not in run, case


def test_a_set_nccl_debug_subsys_is_exported_on_several_nodes_too():
    run = _render(dict(_CASES["two_node_train_emit"], nccl_debug_subsys="INIT"))
    assert "export NCCL_DEBUG_SUBSYS='INIT'" in run


def test_the_code_facts_are_the_steps_own_defaults():
    run = _render(_CASES["single_node_train"])
    for fact in (
        "export CUDA_DEVICE_MAX_CONNECTIONS=1",
        "export PYTORCH_ALLOC_CONF=expandable_segments:True",
        "export OMP_NUM_THREADS=1",
        "export TOKENIZERS_PARALLELISM=false",
        "export TRITON_CACHE_DIR=/tmp/triton",
        "export HOME=/tmp",
        "export NCCL_IGNORE_CPU_AFFINITY=1",
        "export NCCL_SOCKET_NTHREADS=2",
        "export CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "export CUDA_MODULE_LOADING=LAZY",
        "export NCCL_ALGO=Ring",
    ):
        assert fact in run, fact


def test_wandb_is_rendered_only_when_a_project_is_set():
    assert "WANDB_" not in _render(_CASES["single_node_train"])
    run = _render(_CASES["two_node_train_emit"])
    assert "export WANDB_PROJECT='g4-pretrain'" in run
    assert "export WANDB_MODE='online'" in run
    assert "export WANDB_ENTITY='granite'" in run


def test_the_attempt_token_changes_per_attempt_not_per_build():
    """A relaunch replays the targetrun and launch ids; only the cluster name moves."""
    run = _render(_CASES["single_node_train"])
    line = next(l for l in run.splitlines() if l.startswith("export GB_ATTEMPT_TOKEN="))
    assert "GB_SKYPILOT_CLUSTER_NAME" in line
    assert "GB_TARGETRUN_ID" not in line


def test_the_run_block_hands_off_to_the_entry_point():
    assert _render(_CASES["single_node_train"]).endswith("bash ./src/run_pretrain.sh")
    assert (_STEP_DIR / "src" / "run_pretrain.sh").is_file()


def test_cos_streaming_exports_the_endpoint_region_and_flag():
    run = _render(_CASES["cos_train"])
    assert "export LME_COS_STREAM='1'" in run
    assert "export AWS_ENDPOINT_URL='https://s3.example.invalid'" in run
    assert "export AWS_REGION='example-region'" in run


def test_no_cos_exports_without_cos_stream():
    run = _render(_CASES["single_node_train"])
    assert "LME_COS_STREAM" not in run and "AWS_" not in run


@pytest.mark.parametrize("flag", [False, "false", None, "no", "off", "0", "", "1.0"])
def test_a_false_cos_stream_exports_nothing(flag):
    run = _render(_with_cos("single_node_train", lme={"cos_stream": flag}))
    assert "LME_COS_STREAM" not in run and "AWS_" not in run


def test_cos_stream_given_as_a_string_turns_it_on():
    run = _render(_with_cos("single_node_train", lme={"cos_stream": "true"}))
    assert "export LME_COS_STREAM='1'" in run
    assert "export AWS_ENDPOINT_URL='https://s3.example.invalid'" in run


@pytest.mark.parametrize("flag", ["yes", "TRUE", " On ", "y", "1", 1, True])
def test_cos_stream_spellings_match_render_config(flag):
    # The template and render_config._flag must agree, or the job would get
    # cos_stream in its config but no LME_COS_STREAM / AWS_* (or the reverse).
    assert rc._flag(flag)
    run = _render(_with_cos("single_node_train", lme={"cos_stream": flag}))
    assert "export LME_COS_STREAM='1'" in run


@pytest.mark.parametrize(
    "flag", [True, "yes", "TRUE", "on", "1", False, "no", "False", None, "0"]
)
def test_every_template_flag_follows_render_config(flag):
    want = "true" if rc._flag(flag) else "false"
    over = dict(
        _CASES["single_node_train"],
        emit_checkpoint_artifacts=flag,
        require_progress=flag,
    )
    run = _render(over)
    assert f"export LME_EMIT='{want}'" in run
    assert f"export LME_REQUIRE_PROGRESS='{want}'" in run


def test_the_data_check_phase_gets_the_cos_endpoint_too():
    """data_check.py reads the manifest and footers from COS, so it needs them."""
    run = _render(_with_cos("data_check"))
    assert "export LME_COS_STREAM='1'" in run
    assert "export AWS_ENDPOINT_URL='https://s3.example.invalid'" in run
    assert "export AWS_REGION='example-region'" in run


def test_the_default_cos_region_is_exported():
    over = _with_cos("single_node_train")
    del over["cos_region"]
    assert "export AWS_REGION='us-east'" in _render(over)


def test_the_template_never_sets_a_credential():
    """Declared secrets are the LOWEST env layer: a template export would shadow them."""
    run = _render(_CASES["cos_train"])
    assert "AWS_ACCESS_KEY_ID" not in run and "AWS_SECRET_ACCESS_KEY" not in run
    assert "AWS_ACCESS_KEY_ID" not in _LAUNCHER.get("envs", {})
    assert "AWS_SECRET_ACCESS_KEY" not in _LAUNCHER.get("envs", {})


# ── render-time refusals ───────────────────────────────────────────────────────


def test_an_empty_train_dir_is_refused_when_the_step_is_created():
    assert "config.train_dir is required" in _render_error(
        dict(_CASES["single_node_train"], train_dir="")
    )


def test_an_unknown_phase_is_refused():
    assert "config.phase must be" in _render_error(
        dict(_CASES["single_node_train"], phase="finetune")
    )


def test_a_non_mapping_compute_config_is_refused():
    assert "compute_config must be a mapping" in _render_error(
        dict(_CASES["single_node_train"], compute_config="2")
    )


@pytest.mark.parametrize("endpoint", ["", "  ", None])
def test_cos_streaming_without_an_endpoint_is_refused(endpoint):
    msg = _render_error(_with_cos("single_node_train", cos_endpoint=endpoint))
    assert "cos_endpoint" in msg


# ── the manifest phase ─────────────────────────────────────────────────────────


def _manifest(**over) -> dict:
    case = json.loads(json.dumps(_CASES["manifest"]))
    case["manifest"].update(over.pop("manifest", {}))
    case.update(over)
    return case


def test_the_manifest_phase_exports_only_what_the_builder_needs():
    run = _render(_CASES["manifest"])
    exports = sorted(
        line.split("=", 1)[0].removeprefix("export ")
        for line in run.splitlines()
        if line.startswith("export ")
    )
    assert exports == [
        "AWS_ENDPOINT_URL",
        "AWS_REGION",
        "HOME",
        "LME_MANIFEST_JSON",
        "LME_PHASE",
    ]
    assert "export AWS_ENDPOINT_URL='https://s3.example.invalid'" in run
    assert "export AWS_REGION='example-region'" in run
    assert run.endswith("bash ./src/run_pretrain.sh")


def test_the_manifest_phase_needs_no_train_dir():
    assert "TRAIN_DIR" not in _render(_manifest(train_dir=""))


def test_the_manifest_phase_never_sets_a_credential():
    run = _render(_CASES["manifest"])
    assert "AWS_ACCESS_KEY_ID" not in run and "AWS_SECRET_ACCESS_KEY" not in run


def test_the_manifest_datasets_may_be_a_comma_string():
    run = _render(_manifest(manifest={"datasets": "sub_a,sub_b"}))
    assert '"datasets": "sub_a,sub_b"' in run


@pytest.mark.parametrize("key", ["bucket", "cos_root", "out_dir"])
@pytest.mark.parametrize("value", ["", "  ", None])
def test_the_manifest_phase_refuses_a_missing_key(key, value):
    msg = _render_error(_manifest(manifest={key: value}))
    assert f"config.manifest.{key} is required" in msg


@pytest.mark.parametrize("datasets", ["", "  ", None, []])
def test_the_manifest_phase_refuses_no_datasets(datasets):
    msg = _render_error(_manifest(manifest={"datasets": datasets}))
    assert "config.manifest.datasets is required" in msg


@pytest.mark.parametrize("endpoint", ["", "  ", None])
def test_the_manifest_phase_refuses_no_endpoint(endpoint):
    msg = _render_error(_manifest(cos_endpoint=endpoint))
    assert "phase is manifest, so config.cos_endpoint is required" in msg


def test_the_manifest_json_survives_the_shell(tmp_path):
    over = _manifest(
        manifest={
            "out_dir": "/shared/it's/manifest",
            "datasets": ["a'b", 'say "hi" $HOME `x`'],
            "append": True,
        }
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "run_pretrain.sh").write_text(
        "#!/usr/bin/env bash\n"
        "python3 -c 'import json,os; print(json.dumps({k: os.environ[k] for k in "
        '("LME_PHASE", "LME_MANIFEST_JSON", "AWS_ENDPOINT_URL", "AWS_REGION")}))\'\n'
    )
    proc = subprocess.run(
        ["bash", "-c", "set -eu\n" + _render(over)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    env = json.loads(proc.stdout.strip().splitlines()[-1])
    assert env["LME_PHASE"] == "manifest"
    assert json.loads(env["LME_MANIFEST_JSON"]) == dict(
        _TEMPLATE["config"]["manifest"], **over["manifest"]
    )
    assert env["AWS_ENDPOINT_URL"] == "https://s3.example.invalid"


def test_the_manifest_config_is_what_cos_manifest_accepts():
    """Every key the template's config.manifest holds is a --config key."""
    import cos_manifest  # conftest.py puts src/ on sys.path

    assert set(_TEMPLATE["config"]["manifest"]) == set(cos_manifest._CONFIG_KEYS)


# ── what bash actually receives ────────────────────────────────────────────────


def test_quotes_and_json_survive_the_shell(tmp_path):
    over = dict(
        _CASES["two_node_train_emit"],
        train_dir="/shared/it's/train",
        lme={"experiment": "a'b", "notes": 'say "hi" $HOME `x`'},
        nccl_env={"NCCL_TOPO_FILE": "/etc/topo it's.xml"},
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "run_pretrain.sh").write_text(_STUB)
    proc = subprocess.run(
        ["bash", "-c", "set -eu\n" + _render(over)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    env = json.loads(proc.stdout.strip().splitlines()[-1])
    assert env["TRAIN_DIR"] == "/shared/it's/train"
    assert json.loads(env["LME_KNOBS_JSON"]) == over["lme"]
    assert env["NCCL_TOPO_FILE"] == "/etc/topo it's.xml"
    assert env["LME_EMIT"] == "true"
    assert env["LME_REQUIRE_PROGRESS"] == "true"
    assert env["LME_RUNGS"] == "2000,4000"
    assert env["LME_WATCH_INTERVAL"] == "120"
    assert env["LME_RESUME_SRC"] == "/shared/runs/earlier/train"
    assert env["LME_PHASE"] == "train"
    # Derived in the shell, from the one launch var that carries the attempt.
    assert env["GB_ATTEMPT_TOKEN"] == "local"


def test_the_attempt_token_is_the_cluster_name_when_gbserver_sets_it(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "run_pretrain.sh").write_text(_STUB)
    proc = subprocess.run(
        ["bash", "-c", "set -eu\n" + _render(_CASES["single_node_train"])],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "GB_SKYPILOT_CLUSTER_NAME": "gb-mybuild-pretrain-0123456789ab-r1",
            "GB_SKYPILOT_LAUNCH_ID": "0123456789ab-cdef",
        },
    )
    assert proc.returncode == 0, proc.stderr
    env = json.loads(proc.stdout.strip().splitlines()[-1])
    assert env["GB_ATTEMPT_TOKEN"] == "gb-mybuild-pretrain-0123456789ab-r1"


# ── the monitor ────────────────────────────────────────────────────────────────


def test_the_launcher_wires_up_the_shared_skypilot_monitor():
    assert _SKY["launchers"]["lm-engine-pretrain"]["monitors"] == ["skypilot_monitor"]
    monitor = _SKY["monitors"]["skypilot_monitor"]
    assert monitor["ref"] == "space://monitors/skypilot"
    StepEnvironmentTypeConfig.model_validate(_SKY)


def test_the_monitor_scrapes_the_log_while_the_job_runs():
    """on_completion parses the log once, at terminal status: a rung announced
    mid-run would not dispatch its export target until training ended."""
    config = _SKY["monitors"]["skypilot_monitor"]["config"]
    retrieval = config["log_retrieval"]
    assert "periodic" in retrieval["mode"]
    assert fill_template(retrieval["mode"], {"config": {}}) == "periodic"
    assert fill_template(retrieval["interval_seconds"], {"config": {}}) == "300"
    assert fill_template(config["poll_interval_seconds"], {"config": {}}) == "300"


def test_the_monitor_reports_progress_from_the_job_log():
    events = _SKY["monitors"]["skypilot_monitor"]["config"]["extra_event_configs"]
    assert len(events) == 1
    assert events[0]["event_type"] == "WORKLOAD_STATUS_EVENT"
    regex = events[0]["line_regex"]
    assert "lm-engine: node_rank=" in regex
    assert "step = " in regex
    # The banner run_pretrain.sh prints really does match.
    assert re.search(regex, "lm-engine: node_rank=0 nnodes=2 gpus=8 master=10.0.0.1")
    assert re.search(regex, "step = 100, loss = 4.2")

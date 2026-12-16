# SPDX-License-Identifier: Apache-2.0

"""Render tests for the openinstruct-rl step's step-template.yaml.

Renders the launcher blocks with gbserver's production strict renderer (so a
missing key or a raise_error fails here, as at step creation), then runs them with
the /opt/openinstruct-rl scripts swapped for argv printers. Mode 1 only.
"""

import json
import pathlib
import subprocess

import pytest
import yaml
from libgbtest.step_templates import expanded_step_template

from gbserver.environment.skypilot import validate_launch_num_nodes
from gbserver.types.stepconfig import StepEnvironmentTypeConfig
from gbserver.utils.template import fill_template

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_SOURCE = (_STEP_DIR / "step-template.yaml").read_text()
_TEMPLATE = expanded_step_template(_STEP_DIR / "step-template.yaml")
_LAUNCHER = _TEMPLATE["environment_configs"]["Skypilot"]["launchers"][
    "openinstruct_rl"
]["config"]
_DEFAULTS = _TEMPLATE["config"]["openinstruct_rl_config"]
_ENV = StepEnvironmentTypeConfig.model_validate(
    _TEMPLATE["environment_configs"]["Skypilot"]
)
_MIX = {"allenai/RLVR-GSM": 64}
_BASE = {"base_model": {"binding": {"path": "/staged/base it's"}}}
_DATA = {"dataset": {"binding": {"path": "/staged/ds"}}}
_RM = {
    "rm_url": {"binding": {"state": "http://10.0.0.5:8000\n"}},
    "rm_token_file": {
        "binding": {"state": "/shared/gb/builds/b/runs/r/rm-server.token\n"}
    },
}
_CODE = {
    "code_url": {"binding": {"state": "http://10.0.0.6:1234"}},
    "code_token_file": {
        "binding": {"state": "/shared/gb/builds/b/runs/r/code-server.token\n"}
    },
}
_SCRIPTS = (
    "openinstruct_rl_guard.sh",
    "openinstruct_rl_setup.sh",
    "openinstruct_rl_run.sh",
)
_GPU_REQUEST = object()


def _ctx(bindings=None, launcher_config=_GPU_REQUEST, compute=None, **over):
    cfg = dict(_DEFAULTS, image_id="docker:quay.io/x/img:t", dataset_mixer_list=_MIX)
    cfg.update(over)
    if launcher_config is _GPU_REQUEST:
        launcher_config = {"resources": {"accelerators": "H100:2"}}
    config = {
        "openinstruct_rl_config": cfg,
        "compute_config": compute or {"num_nodes": 1},
    }
    if launcher_config is not None:
        config["launcher_config"] = launcher_config
    return {"config": config, "bindings": _BASE if bindings is None else bindings}


def _bound(*extra, **over):
    """A context with the dataset input bound (and dataset_mixer_list empty)."""
    b = dict(_BASE, **_DATA)
    for e in extra:
        b.update(e)
    return _ctx(bindings=b, dataset_mixer_list={}, **over)


def _render(block, ctx):
    return fill_template(_LAUNCHER[block], ctx, strict=True)


def _render_error(block, ctx) -> str:
    with pytest.raises(RuntimeError) as exc:
        _render(block, ctx)
    return str(exc.value.__cause__)


def _argv(block, ctx, measure):
    """argv the rendered block passes to one /opt script (others are no-ops)."""
    text = _render(block, ctx)
    for s in _SCRIPTS:
        stub = (
            'f() { for a in "$@"; do echo "ARG:$a"; done; }; f'
            if s == measure
            else "true"
        )
        text = text.replace(f"bash /opt/openinstruct-rl/{s}", stub)
    proc = subprocess.run(
        ["bash", "-c", text], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return [ln[4:] for ln in proc.stdout.splitlines() if ln.startswith("ARG:")]


def _opt(argv, name):
    return argv[argv.index(name) + 1]


def _head(argv):
    return argv[: argv.index("--")]


def _tail(argv):
    return argv[argv.index("--") + 1 :]


class TestContract:
    def test_identity(self):
        assert _TEMPLATE["name"] == "openinstruct-rl"
        assert (
            _TEMPLATE["environment_configs"]["Skypilot"]["default_launcher"]
            == "openinstruct_rl"
        )

    def test_io_schema(self):
        assert set(_TEMPLATE["inputs"]["required"]) == {"base_model"}
        opt = _TEMPLATE["inputs"]["optional"]
        assert set(opt) == {
            "dataset",
            "rm_url",
            "rm_token_file",
            "code_url",
            "code_token_file",
        }
        # URLs and the token-file path are mem:// values bound from a SERVICE
        # step, never staged paths.
        for name in ("rm_url", "rm_token_file", "code_url", "code_token_file"):
            assert opt[name]["accept"] == ["binding"]
        assert _TEMPLATE["outputs"]["optional"]["model"]["type"] == "model"

    def test_uses_shared_monitor(self):
        mon = _TEMPLATE["environment_configs"]["Skypilot"]["monitors"][
            "skypilot_monitor"
        ]
        assert mon["ref"] == "space://monitors/skypilot"
        assert "event_configs" not in mon["config"]

    def test_requests_no_gpus_itself(self):
        assert _LAUNCHER["resources"] == {}

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_blocks_include_the_shared_macros(self, block):
        source = yaml.safe_load(_SOURCE)["environment_configs"]["Skypilot"][
            "launchers"
        ]["openinstruct_rl"]["config"][block]
        for marker in (
            "{#- gb-include ../../shared/q.j2 -#}",
            "{#- gb-include ../../shared/trainer_args.j2 -#}",
            "{#- gb-include macros/validate.j2 -#}",
        ):
            assert source.count(marker) == 1, marker
        assert "{%- macro" not in _SOURCE

    def test_template_carries_the_image_ref_token(self):
        assert _DEFAULTS["image_id"] == "docker:${IMAGE_REF}"

    def test_every_default_renders(self):
        _render("run", _ctx())


@pytest.mark.parametrize(
    "given,expected",
    [
        ("docker:quay.io/x/img:t", "docker:quay.io/x/img:t"),
        ("quay.io/x/img:t", "docker:quay.io/x/img:t"),
    ],
)
def test_docker_prefix_added_once(given, expected):
    assert _render("image_id", _ctx(image_id=given)) == expected


@pytest.mark.parametrize("block", ["setup", "run"])
@pytest.mark.parametrize("ctx", [_ctx(), _bound(_RM, _CODE, add_general_reward=True)])
def test_blocks_are_valid_bash(block, ctx):
    assert (
        subprocess.run(["bash", "-n"], input=_render(block, ctx), text=True).returncode
        == 0
    )


class TestValidation:
    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_no_data_source(self, block):
        assert "no training data" in _render_error(block, _ctx(dataset_mixer_list={}))

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_two_data_sources(self, block):
        b = dict(_BASE, **_DATA)
        assert "use one" in _render_error(block, _ctx(bindings=b))

    def test_bad_dataset_format(self):
        assert "dataset_format must be native or fork" in _render_error(
            "run", _bound(dataset_format="ifrl")
        )

    @pytest.mark.parametrize(
        "over",
        [
            {"dataset_format": "fork"},
            {"add_general_reward": True},
            {"identity_system_prompt": "You are X."},
        ],
    )
    def test_conversion_settings_need_a_bound_dataset(self, over):
        assert "apply to the bound `dataset` input only" in _render_error(
            "run", _ctx(**over)
        )

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_general_reward_needs_the_reward_model(self, block):
        assert "the `rm_url` input is not bound" in _render_error(
            block, _bound(add_general_reward=True)
        )

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_rm_url_needs_the_token_file(self, block):
        url = {"rm_url": _RM["rm_url"]}
        assert "`rm_token_file` is not" in _render_error(block, _bound(url))

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_the_rm_token_file_needs_rm_url(self, block):
        tok = {"rm_token_file": _RM["rm_token_file"]}
        assert "but `rm_url` is not" in _render_error(block, _bound(tok))

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_code_url_needs_the_token_file(self, block):
        url = {"code_url": _CODE["code_url"]}
        assert "`code_token_file` is not" in _render_error(block, _bound(url))

    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_the_token_file_needs_code_url(self, block):
        tok = {"code_token_file": _CODE["code_token_file"]}
        assert "but `code_url` is not" in _render_error(block, _bound(tok))

    def test_identity_prompt_needs_the_reward_model(self):
        assert "identity reward is scored by the reward model" in _render_error(
            "run", _bound(dataset_format="fork", identity_system_prompt="You are X.")
        )

    @pytest.mark.parametrize("bad", ["yes", "maybe"])
    def test_bad_add_general_reward(self, bad):
        assert "add_general_reward must be true or false" in _render_error(
            "run", _bound(_RM, add_general_reward=bad)
        )

    @pytest.mark.parametrize("bad", ["ibm", {"a": 1}, ["ok", ""], [1]])
    def test_bad_identity_keywords(self, bad):
        assert "identity_keywords must be a list" in _render_error(
            "run", _bound(_RM, identity_keywords=bad)
        )

    @pytest.mark.parametrize("bad", [0, -1, "all"])
    def test_bad_dataset_samples(self, bad):
        assert "dataset_samples must be a positive" in _render_error(
            "run", _bound(dataset_samples=bad)
        )

    @pytest.mark.parametrize("key", ["learners", "vllm_engines"])
    @pytest.mark.parametrize("bad", [-1, "two", 1.5])
    def test_bad_gpu_split(self, key, bad):
        assert f"openinstruct_rl_config.{key} must be a whole number" in _render_error(
            "run", _ctx(**{key: bad})
        )

    @pytest.mark.parametrize("bad", ["", "my model", 'a"b'])
    def test_bad_output(self, bad):
        assert "openinstruct_rl_config.output" in _render_error("run", _ctx(output=bad))

    @pytest.mark.parametrize("block", ["setup", "run"])
    @pytest.mark.parametrize(
        "launcher_config",
        [None, {}, {"resources": {}}, {"resources": {"accelerators": ""}}],
    )
    def test_no_gpu_request_refused(self, block, launcher_config):
        assert "no GPU request" in _render_error(
            block, _ctx(launcher_config=launcher_config)
        )

    @pytest.mark.parametrize(
        "key",
        [
            "output_dir",
            "model_name_or_path",
            "push_to_hub",
            "with_tracking",
            "save_freq",
            "checkpoint_state_freq",
            "vllm_num_engines",
            "num_learners_per_node",
            "single_gpu_mode",
            "code_api_url",
            "dataset_cache_mode",
            "num_nodes",
        ],
    )
    def test_step_owned_args_refused(self, key):
        assert f"args.{key} is set by the step" in _render_error(
            "run", _ctx(args={key: "x"})
        )

    @pytest.mark.parametrize(
        "key,owned",
        [
            ("output_d", "output_dir"),
            ("push_to", "push_to_hub"),
            ("save_f", "save_freq"),
        ],
    )
    def test_abbreviated_owned_args_refused(self, key, owned):
        assert _render_error("run", _ctx(args={key: "x"})) == (
            f"openinstruct-rl: openinstruct_rl_config.args.{key} abbreviates the "
            f"step-owned flag {owned}; abbreviated flags are not accepted."
        )

    def test_no_complement_keys_refused(self):
        assert "is a no_* flag" in _render_error(
            "run", _ctx(args={"no_load_ref_policy": True})
        )

    def test_args_value_starting_with_a_dash_refused(self):
        assert "starts with '-'" in _render_error(
            "run", _ctx(args={"exp_name": "--output_dir=/evil"})
        )

    def test_relative_chat_template_refused(self):
        # grpo_fast.py runs from the open-instruct checkout, not the step's dir.
        assert "must be an absolute path" in _render_error(
            "run", _ctx(chat_template_path="templates/t.jinja")
        )

    def test_chat_template_twice(self):
        assert "use one" in _render_error(
            "run", _ctx(chat_template_path="/t.jinja", args={"chat_template_name": "x"})
        )


class TestRungs:
    @pytest.mark.parametrize(
        "bad,shown",
        [
            ("epoch:1", "must be step:<N>"),
            ("step:", "is not a positive integer"),
            ("step:0", "is not a positive integer"),
            ("step:2,2", "lists a rung twice"),
            ("step:1", "before grpo_fast's first save"),
        ],
    )
    def test_bad_rungs(self, bad, shown):
        assert shown in _render_error("run", _ctx(hf_rungs=bad))

    def test_rung_past_the_last_step(self):
        # 64 episodes / (4 prompts x 4 samples) = 4 steps.
        args = {
            "total_episodes": 64,
            "num_unique_prompts_rollout": 4,
            "num_samples_per_prompt_rollout": 4,
        }
        _render("run", _ctx(hf_rungs="step:2,4", args=args))
        err = _render_error("run", _ctx(hf_rungs="step:2,5", args=args))
        assert "step 5 is past the run's last step, 4" in err

    def test_default_run_length(self):
        # Upstream defaults: 100000 // (16 * 4) = 1562 steps.
        _render("run", _ctx(hf_rungs="step:1562"))
        assert "last step, 1562" in _render_error("run", _ctx(hf_rungs="step:1563"))

    def test_rungs_path_without_rungs(self):
        assert "rungs_path is set but hf_rungs is empty" in _render_error(
            "run", _ctx(rungs_path="/r")
        )

    def test_rungs_reach_the_run_script(self):
        argv = _argv(
            "run",
            _ctx(
                hf_rungs="step: 2, 4", rungs_path="/r", rung_watch_interval_seconds=15
            ),
            "openinstruct_rl_run.sh",
        )
        assert _opt(argv, "--hf-rungs") == "step:2,4"
        assert _opt(argv, "--rungs-path") == "/r"
        assert _opt(argv, "--rung-watch-interval") == "15"


class TestSingleNode:
    def test_declared(self):
        assert _ENV.single_node is True

    def test_gbserver_refuses_more_than_one_node(self):
        with pytest.raises(ValueError, match="this step is single-node"):
            validate_launch_num_nodes(
                _ENV, _LAUNCHER, {"compute_config": {"num_nodes": 2}}
            )


class TestArgv:
    @pytest.mark.parametrize("block", ["setup", "run"])
    def test_guard_gets_paths_and_trimmed_urls(self, block):
        argv = _argv(block, _bound(_RM, _CODE), "openinstruct_rl_guard.sh")
        assert argv == [
            "--base-model",
            "/staged/base it's",
            "--dataset",
            "/staged/ds",
            "--chat-template",
            "",
            "--rm-url",
            "http://10.0.0.5:8000",
            "--rm-token-file",
            "/shared/gb/builds/b/runs/r/rm-server.token",
            "--code-url",
            "http://10.0.0.6:1234",
            "--code-token-file",
            "/shared/gb/builds/b/runs/r/code-server.token",
        ]

    def test_mixer_run(self):
        argv = _argv("run", _ctx(args={"total_episodes": 64}), "openinstruct_rl_run.sh")
        head = _head(argv)
        assert "--dataset" not in head
        assert _opt(head, "--output-path") == "./model_output"
        assert _opt(head, "--rm-url") == "" and _opt(head, "--code-url") == ""
        assert _opt(head, "--code-token-file") == ""
        assert _opt(head, "--rm-token-file") == ""
        assert _opt(head, "--learners") == "0" and _opt(head, "--engines") == "0"
        assert _tail(argv) == [
            "--dataset_mixer_list",
            "allenai/RLVR-GSM",
            "64",
            "--dataset_mixer_list_splits",
            "train",
            "--total_episodes",
            "64",
        ]

    def test_bound_fork_run(self):
        ctx = _bound(
            _RM,
            _CODE,
            dataset_format="fork",
            dataset_samples=0.5,
            add_general_reward=True,
            identity_system_prompt="Your name is X.",
            identity_keywords=["x", "y z"],
            identity_keyword_bonus=2,
            learners=1,
            vllm_engines=1,
            chat_template_path="/t it's.jinja",
        )
        argv = _argv("run", ctx, "openinstruct_rl_run.sh")
        head = _head(argv)
        assert _opt(head, "--dataset") == "/staged/ds"
        assert _opt(head, "--dataset-format") == "fork"
        assert _opt(head, "--dataset-samples") == "0.5"
        assert "--add-general-reward" in head
        assert _opt(head, "--identity-system-prompt") == "Your name is X."
        assert json.loads(_opt(head, "--identity-keywords")) == ["x", "y z"]
        assert _opt(head, "--identity-keyword-bonus") == "2"
        assert _opt(head, "--rm-url") == "http://10.0.0.5:8000"
        assert (
            _opt(head, "--rm-token-file")
            == "/shared/gb/builds/b/runs/r/rm-server.token"
        )
        assert _opt(head, "--code-url") == "http://10.0.0.6:1234"
        assert (
            _opt(head, "--code-token-file")
            == "/shared/gb/builds/b/runs/r/code-server.token"
        )
        assert _opt(head, "--learners") == "1" and _opt(head, "--engines") == "1"
        assert _tail(argv) == ["--chat_template_name", "/t it's.jinja"]

    def test_general_reward_off_passes_no_flag(self):
        head = _head(_argv("run", _bound(), "openinstruct_rl_run.sh"))
        assert "--add-general-reward" not in head
        assert json.loads(_opt(head, "--identity-keywords")) == []

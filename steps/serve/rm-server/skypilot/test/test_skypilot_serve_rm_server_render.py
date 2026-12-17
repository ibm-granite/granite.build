# SPDX-License-Identifier: Apache-2.0

"""Render tests for the rm-server step's step-template.yaml.

Renders the launcher's run block with gbserver's production strict renderer (so a
missing key or a raise_error fails here, as at step creation), then runs it with
service.sh swapped for an argv printer. Mode 1 only.
"""

import pathlib
import re
import subprocess

import pytest
from libgbtest.step_templates import expanded_step_template

from gbserver.types.stepconfig import StepEnvironmentTypeConfig
from gbserver.utils.template import fill_template

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_REPO = _STEP_DIR.parents[3]
_TEMPLATE = expanded_step_template(_STEP_DIR / "step-template.yaml")
_SKY = _TEMPLATE["environment_configs"]["Skypilot"]
_LAUNCHER = _SKY["launchers"]["rm_server"]["config"]
_DEFAULTS = _TEMPLATE["config"]["rm_server_config"]
_APP = "/opt/openinstruct-rl/rm_server.py"
_GPU = {"resources": {"accelerators": "H100:1"}}


@pytest.fixture
def model(tmp_path):
    d = tmp_path / "rm it's"
    d.mkdir()
    (d / "config.json").write_text("{}")
    return d


@pytest.fixture
def app(tmp_path):
    a = tmp_path / "rm_server.py"
    a.write_text('p.add_argument("--token-file", required=True)\n')
    return a


def _ctx(model_path, launcher_config=_GPU, **over):
    cfg = dict(_DEFAULTS, **over)
    config = {"rm_server_config": cfg}
    if launcher_config is not None:
        config["launcher_config"] = launcher_config
    b = {} if model_path is None else {"model": {"binding": {"path": str(model_path)}}}
    return {"config": config, "bindings": b}


def _render(ctx):
    return fill_template(_LAUNCHER["run"], ctx, strict=True)


def _render_error(ctx) -> str:
    with pytest.raises(RuntimeError) as exc:
        _render(ctx)
    return str(exc.value.__cause__)


def _exec(ctx, app):
    """Run the rendered block with service.sh printing its argv instead."""
    text = _render(ctx).replace(_APP, str(app))
    stub = 'f() { for a in "$@"; do echo "ARG:$a"; done; }; f'
    assert text.count("exec bash ./src/service.sh") == 1
    text = text.replace("exec bash ./src/service.sh", stub)
    return subprocess.run(
        ["bash", "-c", text], capture_output=True, text=True, check=False
    )


def _argv(ctx, app):
    p = _exec(ctx, app)
    assert p.returncode == 0, p.stderr
    return [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ARG:")]


def _opt(argv, name, after=False):
    part = argv[argv.index("--") + 1 :] if after else argv[: argv.index("--")]
    return part[part.index(name) + 1]


class TestContract:
    def test_identity(self):
        assert _TEMPLATE["name"] == "rm-server"
        assert _TEMPLATE["type"] == "SERVICE"
        assert _SKY["default_launcher"] == "rm_server"
        assert _SKY["single_node"] is True
        assert _SKY["subtypes"] == ["slurm"]
        StepEnvironmentTypeConfig.model_validate(_SKY)

    def test_io_schema(self):
        assert set(_TEMPLATE["inputs"]["required"]) == {"model"}
        assert _TEMPLATE["inputs"].get("optional") in (None, {})
        assert _TEMPLATE["inputs"]["required"]["model"]["type"] == "model"
        out = _TEMPLATE["outputs"]["optional"]
        # mem:// values: env:// would normalise http://host:port into a path.
        assert {k: v["type"] for k, v in out.items()} == {
            "rm_url": "dataset",
            "rm_token_file": "dataset",
            "cluster_name": "dataset",
        }

    def test_scripts_ship_with_the_step(self):
        assert _LAUNCHER["file_mounts"] == {"src": "src"}
        assert (_STEP_DIR / "src" / "service.sh").is_file()
        assert (_STEP_DIR / "src" / "rm_server.sh").is_file()

    def test_the_image_is_the_openinstruct_rl_image(self):
        """A pinned openinstruct-rl tag, not necessarily the trainer's current one.

        The trainer's image bumps don't move this step, but the tag must carry an
        rm_server.py that takes --token-file (oi-v0.3.0-7 on).
        """
        mk = (_REPO / "steps/train/openinstruct-rl/skypilot/Makefile").read_text()
        registry = re.search(r"^REGISTRY \?= (\S+)$", mk, re.M)[1]
        m = re.fullmatch(
            rf"docker:{re.escape(registry)}/steps/train/openinstruct-rl/skypilot"
            r":oi-v0\.3\.0-(\d+)",
            _DEFAULTS["image_id"],
        )
        assert m and int(m[1]) >= 7, _DEFAULTS["image_id"]

    def test_the_app_is_baked_into_that_image(self):
        df = (_REPO / "steps/train/openinstruct-rl/skypilot/Dockerfile").read_text()
        assert "COPY src/ /opt/openinstruct-rl/" in df
        assert (
            _REPO / "steps/train/openinstruct-rl/skypilot/src/rm_server.py"
        ).is_file()

    def test_image_id_gets_its_docker_prefix(self):
        tpl = _LAUNCHER["image_id"]
        for given in ("quay.io/x/y:t", "docker:quay.io/x/y:t"):
            ctx = {"config": {"rm_server_config": {"image_id": given}}}
            assert fill_template(tpl, ctx, strict=True) == "docker:quay.io/x/y:t"

    def test_the_monitor_sees_the_health_line(self):
        (mon,) = _SKY["monitors"].values()
        assert mon["ref"] == "space://monitors/skypilot"
        (ev,) = mon["config"]["extra_event_configs"]
        assert re.fullmatch(ev["line_regex"], "rm-server: healthy after 42s")
        script = (_STEP_DIR / "src" / "service.sh").read_text()
        assert 'echo "${name}: healthy after' in script

    def test_every_config_key_reaches_the_run_block(self):
        run = _LAUNCHER["run"]
        for key in _DEFAULTS:
            if key != "image_id":
                assert f"c.{key}" in run, key


class TestRun:
    def test_defaults(self, model, app):
        argv = _argv(_ctx(model), app)
        assert _opt(argv, "--name") == "rm-server"
        assert _opt(argv, "--url-id") == "rm_url"
        assert _opt(argv, "--port") == "8000"
        assert _opt(argv, "--health-path") == "/health"
        assert _opt(argv, "--health-timeout") == "1800"
        assert _opt(argv, "--max-lifetime") == "0"
        assert _opt(argv, "--stop-file") == ""
        server = argv[argv.index("--") + 1 :]
        assert server[:4] == ["bash", "./src/rm_server.sh", "--app", str(app)]
        assert _opt(argv, "--token-dir", after=True) == ""
        assert server[server.index("--") + 1 :][:2] == ["--model", str(model)]
        assert _opt(argv, "--model", after=True) == str(model)
        assert _opt(argv, "--host", after=True) == "@ADDR@"
        assert _opt(argv, "--port", after=True) == "@PORT@"
        assert _opt(argv, "--batch-size", after=True) == "8"
        assert _opt(argv, "--max-length", after=True) == "4096"
        assert _opt(argv, "--dtype", after=True) == "bfloat16"

    def test_overrides(self, model, app):
        argv = _argv(
            _ctx(
                model,
                port=9001,
                batch_size=2,
                max_length=1024,
                dtype="float16",
                max_lifetime_seconds=86400,
                stop_file="/shared/run 1/stop",
                token_dir="/shared/run 1/tok",
            ),
            app,
        )
        assert _opt(argv, "--token-dir", after=True) == "/shared/run 1/tok"
        assert _opt(argv, "--port") == "9001"
        assert _opt(argv, "--max-lifetime") == "86400"
        assert _opt(argv, "--stop-file") == "/shared/run 1/stop"
        assert _opt(argv, "--batch-size", after=True) == "2"
        assert _opt(argv, "--dtype", after=True) == "float16"

    def test_a_model_dir_without_config_json(self, tmp_path, app):
        p = _exec(_ctx(tmp_path), app)
        assert p.returncode == 1
        assert "has no config.json" in p.stderr

    def test_an_unbound_model(self, app):
        p = _exec(_ctx(None), app)
        assert p.returncode == 1
        assert "the model input is not bound" in p.stderr

    def test_the_wrong_image(self, model, tmp_path):
        p = _exec(_ctx(model), tmp_path / "missing.py")
        assert p.returncode == 1
        assert "image_id must be the openinstruct-rl image" in p.stderr

    def test_an_image_without_token_auth(self, model, tmp_path):
        old = tmp_path / "rm_server.py"
        old.write_text('p.add_argument("--model", required=True)\n')
        p = _exec(_ctx(model), old)
        assert p.returncode == 1
        assert "takes no --token-file" in p.stderr


class TestValidation:
    @pytest.mark.parametrize(
        "over, message",
        [
            ({"port": 0}, "rm_server_config.port must be a positive whole number"),
            ({"port": 70000}, "rm_server_config.port must be 1-65535"),
            ({"batch_size": "x"}, "rm_server_config.batch_size must be a positive"),
            ({"max_length": -1}, "rm_server_config.max_length must be a positive"),
            ({"health_poll_seconds": 0}, "health_poll_seconds must be a positive"),
            ({"max_lifetime_seconds": "1h"}, "max_lifetime_seconds must be a whole"),
            ({"dtype": "fp8"}, "dtype must be bfloat16, float16 or float32"),
            ({"token_dir": "rel/dir"}, "token_dir must be an absolute path"),
        ],
    )
    def test_refused(self, model, over, message):
        assert message in _render_error(_ctx(model, **over))

    @pytest.mark.parametrize("lc", [None, {}, {"resources": {}}])
    def test_a_gpu_request_is_required(self, model, lc):
        assert "no GPU request" in _render_error(_ctx(model, launcher_config=lc))

    def test_max_lifetime_zero_is_allowed(self, model):
        _render(_ctx(model, max_lifetime_seconds=0))

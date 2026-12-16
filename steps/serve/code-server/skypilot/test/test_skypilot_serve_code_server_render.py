# SPDX-License-Identifier: Apache-2.0

"""Render tests for the code-server step's step-template.yaml.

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
_LAUNCHER = _SKY["launchers"]["code_server"]["config"]
_DEFAULTS = _TEMPLATE["config"]["code_server_config"]
_CPU = {"resources": {"cpus": "16", "zone": "cpu"}}


@pytest.fixture
def oi_home(tmp_path):
    d = tmp_path / "oi"
    (d / "open_instruct" / "code_utils").mkdir(parents=True)
    (d / "open_instruct" / "code_utils" / "api.py").write_text("")
    return d


def _ctx(launcher_config=_CPU, **over):
    config = {"code_server_config": dict(_DEFAULTS, **over)}
    if launcher_config is not None:
        config["launcher_config"] = launcher_config
    return {"config": config, "bindings": {}}


def _render(ctx):
    return fill_template(_LAUNCHER["run"], ctx, strict=True)


def _render_error(ctx) -> str:
    with pytest.raises(RuntimeError) as exc:
        _render(ctx)
    return str(exc.value.__cause__)


def _exec(ctx, oi_home):
    text = _render(ctx)
    stub = 'f() { for a in "$@"; do echo "ARG:$a"; done; }; f'
    assert text.count("exec bash ./src/service.sh") == 1
    text = text.replace("exec bash ./src/service.sh", stub)
    env = {"PATH": "/usr/bin:/bin", "OPEN_INSTRUCT_HOME": str(oi_home)}
    return subprocess.run(
        ["bash", "-c", text], capture_output=True, text=True, env=env, check=False
    )


def _argv(ctx, oi_home):
    p = _exec(ctx, oi_home)
    assert p.returncode == 0, p.stderr
    return [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ARG:")]


def _opt(argv, name, after=False):
    part = argv[argv.index("--") + 1 :] if after else argv[: argv.index("--")]
    return part[part.index(name) + 1]


class TestContract:
    def test_identity(self):
        assert _TEMPLATE["name"] == "code-server"
        assert _TEMPLATE["type"] == "SERVICE"
        assert _SKY["default_launcher"] == "code_server"
        assert _SKY["single_node"] is True
        assert _SKY["subtypes"] == ["slurm"]
        StepEnvironmentTypeConfig.model_validate(_SKY)

    def test_io_schema(self):
        assert _TEMPLATE["inputs"] == {"allow_unknown": True}
        out = _TEMPLATE["outputs"]["optional"]
        assert {k: v["type"] for k, v in out.items()} == {
            "code_url": "dataset",
            "code_token_file": "dataset",
            "cluster_name": "dataset",
        }

    def test_scripts_ship_with_the_step(self):
        assert _LAUNCHER["file_mounts"] == {"src": "src"}
        for s in ("service.sh", "code_server.sh", "code_server_app.py"):
            assert (_STEP_DIR / "src" / s).is_file()

    def test_service_sh_is_the_rm_server_copy(self):
        rm = _REPO / "steps/serve/rm-server/skypilot/src/service.sh"
        assert (_STEP_DIR / "src/service.sh").read_bytes() == rm.read_bytes()

    def test_the_image_is_the_openinstruct_rl_image(self):
        """A pinned openinstruct-rl tag, not necessarily the trainer's current one.

        The server code in the image hasn't changed since the tag pinned here, so
        the trainer's image bumps don't move this step.
        """
        mk = (_REPO / "steps/train/openinstruct-rl/skypilot/Makefile").read_text()
        registry = re.search(r"^REGISTRY \?= (\S+)$", mk, re.M)[1]
        assert re.fullmatch(
            rf"docker:{re.escape(registry)}/steps/train/openinstruct-rl/skypilot"
            r":oi-v\d+\.\d+\.\d+-\d+",
            _DEFAULTS["image_id"],
        )

    def test_the_image_sets_open_instruct_home(self):
        df = (_REPO / "steps/train/openinstruct-rl/skypilot/Dockerfile").read_text()
        assert "OPEN_INSTRUCT_HOME=/opt/open-instruct" in df

    def test_image_id_gets_its_docker_prefix(self):
        tpl = _LAUNCHER["image_id"]
        for given in ("quay.io/x/y:t", "docker:quay.io/x/y:t"):
            ctx = {"config": {"code_server_config": {"image_id": given}}}
            assert fill_template(tpl, ctx, strict=True) == "docker:quay.io/x/y:t"

    def test_the_monitor_sees_the_health_line(self):
        (mon,) = _SKY["monitors"].values()
        assert mon["ref"] == "space://monitors/skypilot"
        (ev,) = mon["config"]["extra_event_configs"]
        assert re.fullmatch(ev["line_regex"], "code-server: healthy after 3s")

    def test_every_config_key_reaches_the_run_block(self):
        run = _LAUNCHER["run"]
        for key in _DEFAULTS:
            if key != "image_id":
                assert f"c.{key}" in run, key


class TestRun:
    def test_defaults(self, oi_home):
        argv = _argv(_ctx(), oi_home)
        assert _opt(argv, "--name") == "code-server"
        assert _opt(argv, "--url-id") == "code_url"
        assert _opt(argv, "--port") == "1234"
        assert _opt(argv, "--health-path") == "/health"
        assert _opt(argv, "--health-timeout") == "600"
        assert _opt(argv, "--max-lifetime") == "0"
        assert _opt(argv, "--stop-file") == ""
        server = argv[argv.index("--") + 1 :]
        assert server[:2] == ["bash", "./src/code_server.sh"]
        assert _opt(argv, "--host", after=True) == "@ADDR@"
        assert _opt(argv, "--port", after=True) == "@PORT@"
        assert _opt(argv, "--workers", after=True) == "0"
        assert _opt(argv, "--memory-mb", after=True) == "4096"
        # Empty: code_server.sh writes the token under $GB_BUILD_WORKDIR.
        assert _opt(argv, "--token-dir", after=True) == ""

    def test_overrides(self, oi_home):
        argv = _argv(
            _ctx(
                port=4321,
                workers=12,
                memory_mb=0,
                max_lifetime_seconds=3600,
                stop_file="/shared/a b/stop",
                token_dir="/shared/run 1/tok ",
            ),
            oi_home,
        )
        assert _opt(argv, "--token-dir", after=True) == "/shared/run 1/tok"
        assert _opt(argv, "--port") == "4321"
        assert _opt(argv, "--max-lifetime") == "3600"
        assert _opt(argv, "--stop-file") == "/shared/a b/stop"
        assert _opt(argv, "--workers", after=True) == "12"
        assert _opt(argv, "--memory-mb", after=True) == "0"

    def test_the_wrong_image(self, tmp_path):
        p = _exec(_ctx(), tmp_path / "nowhere")
        assert p.returncode == 1
        assert "image_id must be the openinstruct-rl image" in p.stderr


class TestValidation:
    @pytest.mark.parametrize(
        "over, message",
        [
            ({"port": 0}, "code_server_config.port must be a positive whole number"),
            ({"port": 70000}, "code_server_config.port must be 1-65535"),
            ({"health_poll_seconds": "x"}, "health_poll_seconds must be a positive"),
            ({"workers": -2}, "code_server_config.workers must be a whole number"),
            ({"memory_mb": "4G"}, "code_server_config.memory_mb must be a whole"),
            ({"memory_mb": 512}, "memory_mb 512 is below 1024"),
            ({"max_lifetime_seconds": "1d"}, "max_lifetime_seconds must be a whole"),
            ({"token_dir": "rel/dir"}, "token_dir must be an absolute path"),
        ],
    )
    def test_refused(self, over, message):
        assert message in _render_error(_ctx(**over))

    def test_a_gpu_is_refused(self):
        lc = {"resources": {"accelerators": "H100:1"}}
        assert "runs on CPU only" in _render_error(_ctx(launcher_config=lc))

    @pytest.mark.parametrize("lc", [None, {}, {"resources": {}}])
    def test_no_launcher_config_is_fine(self, lc):
        _render(_ctx(launcher_config=lc))

    def test_zero_workers_and_no_cap_are_allowed(self):
        _render(_ctx(workers=0, memory_mb=0, max_lifetime_seconds=0))

# SPDX-License-Identifier: Apache-2.0

"""``requires_templated_env`` decides its skip at test setup, not at import.

gbserver expands ``file://$GB_HOME`` from ``GB_HOME_DIR`` when a build runs, so the
skip must read ``GB_HOME_DIR`` at the same moment: these tests decorate first, then
change ``GB_HOME_DIR``, and check the decision follows the change.
"""

from pathlib import Path

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    LEAK,
    SLURM_TEMPLATE,
    render,
    render_templated_home,
)
from libgbtest.templated_envs import (
    AWS_EC2,
    AWS_EFS,
    AWS_EFS_AP,
    aws_form,
    aws_form_is,
    requires_templated_env,
    skip_unless_templated_env,
    templated_env_dir,
    templated_env_identity_key,
)

_NAME = "skypilot-slurm"

# pytester runs a test file through pytest itself, so pytest calls setup_method.
pytest_plugins = ["pytester"]

# Run by pytest below. ``_Base.setup_method`` requires ``method``, as
# AbstractYamlBuildRunnerTest's does (libgbtest/utils.py).
_PYTEST_FILE = """
from libgbtest.templated_envs import requires_templated_env


class _Base:
    def setup_method(self, method):
        assert method is not None
        self.method_name = method.__name__


@requires_templated_env("skypilot-slurm")
class TestRequiresMethod(_Base):
    def test_it(self):
        assert self.method_name == "test_it"


@requires_templated_env("skypilot-slurm")
class TestNoMethodArg:
    def setup_method(self):
        self.ready = True

    def test_it(self):
        assert self.ready


@requires_templated_env("skypilot-slurm")
class TestNoSetup:
    def test_it(self):
        pass
"""


@requires_templated_env(_NAME)
class _Decorated:
    """A test class whose setup records that it ran."""

    def setup_method(self, method=None):
        """Record that the original setup ran.

        Args:
            method: The test method, as pytest passes it.
        """
        self.set_up = True


@requires_templated_env(_NAME)
class _NoSetup:
    """A test class with no setup_method of its own."""


@requires_templated_env(_NAME)
def _decorated_func(value):
    """Return ``value``, to show the wrapped function still runs.

    Args:
        value: Anything.

    Returns:
        ``value``.
    """
    return value


@pytest.fixture(name="empty_home")
def fixture_empty_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GB_HOME_DIR at an empty home, after the decorators above ran.

    Returns:
        The home directory.
    """
    home = tmp_path / "empty"
    home.mkdir()
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    return home


@pytest.fixture(name="rendered_home")
def fixture_rendered_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GB_HOME_DIR at a home with the templated environments rendered.

    Returns:
        The home directory.
    """
    home = tmp_path / "rendered"
    render_templated_home(home)
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    return home


def test_class_skips_before_setup_when_not_rendered(empty_home: Path) -> None:
    """The class skips at setup, before its own setup_method creates anything."""
    obj = _Decorated()
    with pytest.raises(pytest.skip.Exception, match="make templated-envs"):
        obj.setup_method(None)
    assert not hasattr(obj, "set_up")


def test_class_runs_setup_when_rendered(rendered_home: Path) -> None:
    """With the environment rendered, the original setup_method runs."""
    obj = _Decorated()
    obj.setup_method(None)
    assert obj.set_up


def test_class_without_setup_method(empty_home: Path) -> None:
    """A class with no setup_method still gets the setup-time check."""
    with pytest.raises(pytest.skip.Exception):
        _NoSetup().setup_method(None)  # type: ignore[attr-defined]
    render_templated_home(empty_home)
    _NoSetup().setup_method(None)  # type: ignore[attr-defined]


def test_function_follows_gb_home_dir(empty_home: Path) -> None:
    """A decorated function skips or runs by GB_HOME_DIR at call time."""
    with pytest.raises(pytest.skip.Exception, match=_NAME):
        _decorated_func(1)
    render_templated_home(empty_home)
    assert _decorated_func(1) == 1


def test_skip_message_names_the_missing_file(empty_home: Path) -> None:
    """The skip says which file is missing and how to create it."""
    with pytest.raises(pytest.skip.Exception) as info:
        skip_unless_templated_env(_NAME)
    message = str(info.value)
    assert str(empty_home) in message
    assert f"<dir>/{_NAME}.yaml" in message
    assert "old GB home layout" not in message


def test_skip_message_points_at_an_old_layout_copy(empty_home: Path) -> None:
    """A home still in the pre-#886 layout is named, so re-running the setup moves it."""
    old = empty_home / "local-space/overlay/home/environments" / _NAME
    old.mkdir(parents=True)
    (old / "environment.yaml").write_text("name: x\n")
    with pytest.raises(pytest.skip.Exception) as info:
        skip_unless_templated_env(_NAME)
    message = str(info.value)
    assert "old GB home layout" in message
    assert str(old) in message


def test_pytest_runs_decorated_classes_when_rendered(
    pytester: pytest.Pytester, rendered_home: Path
) -> None:
    """Through pytest, each class's own setup_method gets the arguments it declares."""
    pytester.makepyfile(_PYTEST_FILE)
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=3)


def test_pytest_skips_decorated_classes_when_not_rendered(
    pytester: pytest.Pytester, empty_home: Path
) -> None:
    """Through pytest, every decorated class skips at setup."""
    pytester.makepyfile(_PYTEST_FILE)
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(skipped=3)


def _render_slurm(tmp_path: Path, **overrides: str) -> dict:
    """Render the skypilot-slurm template from its example parameters.

    Args:
        tmp_path: Where to write the parameter file and the rendered environment.
        **overrides: Parameter values replacing the example's.

    Returns:
        The rendered environment, loaded.

    Raises:
        AssertionError: If the template does not render.
    """
    params = _example_params()
    params.update(overrides)
    site = tmp_path / "params.yaml"
    site.write_text(yaml.safe_dump(params), encoding="utf-8")
    out = tmp_path / "environment.yaml"
    proc = render(site, out)
    assert proc.returncode == 0, proc.stderr
    return yaml.safe_load(out.read_text(encoding="utf-8"))


def _example_params() -> dict:
    """The skypilot-slurm template's example parameters."""
    return yaml.safe_load(
        (SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE).read_text(encoding="utf-8")
    )


def _partitions(env: dict) -> dict:
    """The ``partition_configs`` of the rendered environment's one cluster."""
    (cluster,) = env["config"]["cloud_config"]["slurm"]["cluster_configs"].values()
    return cluster["partition_configs"]


def test_constraint_is_on_the_gpu_partition_only(tmp_path: Path) -> None:
    """GPU_CONSTRAINT reaches GPU-partition jobs only, not every job."""
    params = _example_params()
    env = _render_slurm(tmp_path)
    assert "sbatch_options" not in env["config"]
    parts = _partitions(env)
    gpu, cpu = params["GPU_PARTITION"], params["CPU_PARTITION"]
    assert parts[gpu]["sbatch_options"]["constraint"] == params["GPU_CONSTRAINT"]
    assert "constraint" not in parts[cpu]["sbatch_options"]


def test_cpu_steps_set_only_the_cpu_zone(tmp_path: Path) -> None:
    """The CPU-only step types need no constraint cleared: the CPU partition has none.

    The auto-queued HF and S3 I/O steps also get a short SLURM time limit so the
    backfill scheduler can start them; dpk does not, since a real data-processing job
    can run far longer and a build can set its own limit.
    """
    steps = _render_slurm(tmp_path)["config"]["steps"]
    cpu = _example_params()["CPU_PARTITION"]
    for slug in ("hfpull", "hfpush", "s3pull", "s3push"):
        assert steps[slug] == {
            "zone": cpu,
            "launcher_config": {"sbatch_options": {"time": "00:45:00"}},
        }, slug
    assert steps["dpk"] == {"zone": cpu}


def test_io_time_limit_parameter_overrides_the_default(tmp_path: Path) -> None:
    """IO_TIME_LIMIT sets the four I/O steps' SLURM time limit, and only theirs."""
    steps = _render_slurm(tmp_path, IO_TIME_LIMIT="02:00:00")["config"]["steps"]
    for slug in ("hfpull", "hfpush", "s3pull", "s3push"):
        sbatch = steps[slug]["launcher_config"]["sbatch_options"]
        assert sbatch == {"time": "02:00:00"}, slug
    assert "launcher_config" not in steps["dpk"]


def test_empty_gpu_constraint_renders_no_constraint(tmp_path: Path) -> None:
    """GPU_CONSTRAINT "" renders no constraint and no empty GPU partition block."""
    env = _render_slurm(tmp_path, GPU_CONSTRAINT="")
    assert "sbatch_options" not in env["config"]
    assert _example_params()["GPU_PARTITION"] not in _partitions(env)
    assert "constraint" not in str(env["config"])


def test_one_partition_keeps_qos_and_constraint(tmp_path: Path) -> None:
    """A site whose CPU and GPU partitions are one gets one block with both."""
    params = _example_params()
    gpu = params["GPU_PARTITION"]
    env = _render_slurm(tmp_path, CPU_PARTITION=gpu)
    assert _partitions(env)[gpu]["sbatch_options"] == {
        "qos": params["CPU_QOS"],
        "constraint": params["GPU_CONSTRAINT"],
    }
    # PyYAML keeps the last of two duplicate keys silently: count them in the text.
    text = (tmp_path / "environment.yaml").read_text(encoding="utf-8")
    assert text.count(f"\n            {gpu}:\n") == 1, text


def test_eval_partition_gets_the_constraint(tmp_path: Path) -> None:
    """An eval partition keeps the GPU constraint the env-wide setting gave it."""
    env = _render_slurm(tmp_path, EVAL_PARTITION="eval", EVAL_QOS="evalq")
    assert _partitions(env)["eval"]["sbatch_options"] == {
        "qos": "evalq",
        "constraint": _example_params()["GPU_CONSTRAINT"],
    }


def test_identity_key_read_from_rendered_env(rendered_home: Path) -> None:
    """The SSH key secret name comes from the rendered env's IdentityKey."""
    assert templated_env_identity_key(_NAME) == "CLUSTER_SSH_PRIVATE_KEY"


def test_identity_key_none_when_not_rendered(empty_home: Path) -> None:
    """An unrendered environment gives None instead of skipping (safe at import)."""
    assert templated_env_identity_key(_NAME) is None


@pytest.mark.parametrize(
    # Built from parts so the old names stay out of `git grep`.
    "text",
    ["Blue" + "Vela", "blue" + "vela", "login3." + "blue" + "vela", "B" + "V_SSH_HOST"],
)
def test_leak_guard_still_matches_old_site_names(text: str) -> None:
    """The leak guard keeps catching the old site's names after its rewording."""
    assert LEAK.search(text)


_AWS = "skypilot-aws"
_EC2_ENV = {"name": "a", "type": "Skypilot", "subtype": "aws", "config": {}}
_EFS_MOUNT: dict = {
    "provider": "efs",
    "mount_point": "/mnt/gb-shared",
    "efs": {"file_system_id": "fs-0abc123", "region": "us-east-1"},
}
_EFS_ENV = {**_EC2_ENV, "config": {"shared_filesystem": _EFS_MOUNT}}
_EFS_AP_ENV = {
    **_EC2_ENV,
    "config": {
        "shared_filesystem": {
            **_EFS_MOUNT,
            "efs": {**_EFS_MOUNT["efs"], "access_point_id": "fsap-0abc123"},
        }
    },
}


def _write_aws_env(home: Path, env: dict) -> None:
    """Write ``env`` as the rendered skypilot-aws environment in GB home ``home``.

    Args:
        home: The GB home (GB_HOME_DIR).
        env: The environment mapping to write.
    """
    env_dir = home / "configurations/assets/home/environments" / _AWS
    env_dir.mkdir(parents=True, exist_ok=True)
    (env_dir / "environment.yaml").write_text(yaml.safe_dump(env), encoding="utf-8")


@requires_templated_env(_AWS, check=aws_form_is(AWS_EC2))
class _NeedsEc2:
    """A test class that needs the plain-EC2 form."""

    def setup_method(self, method=None):
        """Record that the original setup ran.

        Args:
            method: The test method, as pytest passes it.
        """
        self.set_up = True


@pytest.mark.parametrize(
    "env, form",
    [
        (_EC2_ENV, AWS_EC2),
        (_EFS_ENV, AWS_EFS),
        (_EFS_AP_ENV, AWS_EFS_AP),
        ({**_EC2_ENV, "config": {"shared_filesystem": [_EFS_MOUNT]}}, AWS_EFS),
        ({"name": "a"}, AWS_EC2),
    ],
)
def test_aws_form(env: dict, form: str) -> None:
    """The form follows shared_filesystem (a mapping or a list) and access_point_id."""
    assert aws_form(env) == form


def test_check_skips_with_its_reason(empty_home: Path) -> None:
    """A rendered environment of another form skips, naming the keys to change."""
    _write_aws_env(empty_home, _EFS_ENV)
    with pytest.raises(pytest.skip.Exception) as info:
        skip_unless_templated_env(_AWS, aws_form_is(AWS_EC2))
    message = str(info.value)
    assert "needs the ec2 form" in message
    assert "rendered as efs" in message
    assert "EFS_FILE_SYSTEM_ID" in message
    assert "make templated-envs" in message


def test_check_lets_its_form_run(empty_home: Path) -> None:
    """A rendered environment of the wanted form runs."""
    _write_aws_env(empty_home, _EFS_AP_ENV)
    skip_unless_templated_env(_AWS, aws_form_is(AWS_EFS_AP))


def test_check_is_not_called_when_not_rendered(empty_home: Path) -> None:
    """Without the file, the usual 'not rendered' skip wins and the check never runs."""

    def boom(env: dict) -> None:
        raise AssertionError(f"check called with {env}")

    with pytest.raises(pytest.skip.Exception, match="make templated-envs"):
        skip_unless_templated_env(_AWS, boom)


def test_class_check_runs_before_setup(empty_home: Path) -> None:
    """On a class, the check runs at setup, before the class's own setup_method."""
    _write_aws_env(empty_home, _EFS_ENV)
    obj = _NeedsEc2()
    with pytest.raises(pytest.skip.Exception, match="ec2 form"):
        obj.setup_method(None)
    assert not hasattr(obj, "set_up")
    _write_aws_env(empty_home, _EC2_ENV)
    obj.setup_method(None)
    assert obj.set_up


def test_aws_form_is_rejects_an_unknown_form() -> None:
    """A typo in a test's form fails at import, not as a silent skip."""
    with pytest.raises(ValueError, match="unknown skypilot-aws form"):
        aws_form_is("ec3")

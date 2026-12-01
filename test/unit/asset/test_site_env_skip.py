# SPDX-License-Identifier: Apache-2.0

"""libgbtest.site_env: when a build test on a site-file environment can run.

A site-env fixture's environment is rendered by `make test-env` into
<fixture>/site-env/environment.yaml. The shared skip reports why a test can't run:
the file is missing or unreadable, or the local space lacks an SSH key secret that the
environment names as IdentityKey.
"""

import os
import stat
from unittest import mock

import pytest
import yaml
from libgbtest import site_env
from libgbtest.site_template import REPO_ROOT, SLURM_TEMPLATE

# Fake values only: the file test_step_test_env.py renders too.
_EXAMPLE_SITE = (
    REPO_ROOT
    / "recipes"
    / "granite-switch"
    / "skypilot"
    / "slurm"
    / "answerability-lora"
    / "site.example.yaml"
)

_ENV = """\
name: example
type: Skypilot
subtype: slurm
config:
  cluster_ssh_configs:
    slurm:
      - Host: c1
        IdentityKey: KEY_ONE
      - Host: c2
        IdentityFile: ~/.ssh/k
      - Host: c3
        IdentityKey: KEY_TWO
"""


@pytest.fixture(autouse=True)
def _no_site_file_env(monkeypatch):
    # The tests must not depend on the caller's GBTEST_SITE_FILE.
    monkeypatch.delenv("GBTEST_SITE_FILE", raising=False)


def _render(fixture_dir, text=_ENV):
    out = fixture_dir / "site-env" / "environment.yaml"
    out.parent.mkdir(parents=True)
    out.write_text(text, encoding="utf-8")
    return out


def test_the_names_are_the_ones_the_fixtures_use():
    assert site_env.SITE_ENV_DIR == "site-env"
    assert site_env.SITE_ENV_URI == "file:site-env"
    assert site_env.site_env_file("/x/slurm-site").as_posix() == (
        "/x/slurm-site/site-env/environment.yaml"
    )


def test_ssh_key_secrets_lists_every_identity_key():
    import yaml

    assert site_env.ssh_key_secrets(yaml.safe_load(_ENV)) == ["KEY_ONE", "KEY_TWO"]
    assert site_env.ssh_key_secrets({}) == []
    assert site_env.ssh_key_secrets({"config": {"cluster_ssh_configs": None}}) == []


def test_skip_names_make_test_env_when_not_rendered(tmp_path):
    reason = site_env.site_env_skip_reason(tmp_path)
    assert reason is not None
    assert "make test-env SITE=<site file>" in reason
    assert str(tmp_path / "site-env" / "environment.yaml") in reason
    assert "GBTEST_SITE_FILE=<site file>" in reason


def test_skip_when_the_rendered_file_is_not_yaml(tmp_path):
    _render(tmp_path, "a: [unclosed\n")
    reason = site_env.site_env_skip_reason(tmp_path)
    assert reason is not None and "make test-env" in reason


def test_skip_on_bad_yaml_does_not_quote_the_file(tmp_path):
    # A YAML error message quotes the offending line; the skip reason must not.
    _render(tmp_path, "host: site-secret-host.example\nbad: [unclosed: x\n  - y\n")
    reason = site_env.site_env_skip_reason(tmp_path)
    assert reason is not None
    assert "site-secret-host" not in reason and "unclosed" not in reason
    assert "Error" in reason and "line " in reason and "column " in reason


def test_skip_names_the_missing_secrets(tmp_path):
    _render(tmp_path)
    with mock.patch.object(
        site_env, "local_secret_present", side_effect=lambda n: n == "KEY_ONE"
    ):
        reason = site_env.site_env_skip_reason(tmp_path)
    assert reason is not None
    assert "KEY_TWO" in reason and "KEY_ONE" not in reason
    assert "'public' space" in reason


def test_no_skip_when_rendered_and_every_secret_is_present(tmp_path):
    _render(tmp_path)
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(tmp_path) is None


def test_site_env_skip_reads_the_test_data_mirror_of_the_test(tmp_path):
    test_file = tmp_path / "test" / "slurm-site" / "test_x.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("")
    fixture = tmp_path / "test-data" / "slurm-site"
    fixture.mkdir(parents=True)

    mark = site_env.site_env_skip(str(test_file)).mark
    assert mark.name == "skipif" and mark.args == (True,)
    assert "make test-env" in mark.kwargs["reason"]

    _render(fixture)
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        mark = site_env.site_env_skip(str(test_file)).mark
    assert mark.args == (False,)


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_site_file_env_renders_a_missing_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("GBTEST_SITE_FILE", str(_EXAMPLE_SITE))
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(tmp_path) is None
    env_file = tmp_path / "site-env" / "environment.yaml"
    assert env_file.is_file()
    assert _mode(env_file) == 0o600
    assert _mode(env_file.parent) == 0o700
    assert yaml.safe_load(env_file.read_text(encoding="utf-8"))["type"] == "Skypilot"


def test_site_file_env_naming_a_missing_file_skips(tmp_path, monkeypatch):
    missing = tmp_path / "no-such-site.yaml"
    monkeypatch.setenv("GBTEST_SITE_FILE", str(missing))
    reason = site_env.site_env_skip_reason(tmp_path)
    assert reason is not None
    assert "GBTEST_SITE_FILE=" in reason and "no such file" in reason
    assert not (tmp_path / "site-env").exists()


def test_site_file_env_render_failure_skips_without_quoting(tmp_path, monkeypatch):
    site = tmp_path / "site.yaml"
    site.write_text("ENV_NAME: site-secret-value-x\n", encoding="utf-8")
    monkeypatch.setenv("GBTEST_SITE_FILE", str(site))
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    reason = site_env.site_env_skip_reason(fixture)
    assert reason is not None
    assert "failed (exit" in reason and "make test-env" in reason
    assert "site-secret-value-x" not in reason
    assert not (fixture / "site-env" / "environment.yaml").exists()
    assert not (fixture / "site-env").exists()


def test_site_file_env_tightens_an_existing_loose_dir(tmp_path, monkeypatch):
    loose = tmp_path / "site-env"
    loose.mkdir()
    loose.chmod(0o755)
    monkeypatch.setenv("GBTEST_SITE_FILE", str(_EXAMPLE_SITE))
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(tmp_path) is None
    assert _mode(loose) == 0o700
    assert _mode(loose / "environment.yaml") == 0o600


def _example_env_name():
    return yaml.safe_load(_EXAMPLE_SITE.read_text(encoding="utf-8"))["ENV_NAME"]


def _rendered_name(env_file):
    return yaml.safe_load(env_file.read_text(encoding="utf-8"))["name"]


def test_site_file_env_re_renders_even_a_newer_render(tmp_path, monkeypatch):
    env_file = _render(tmp_path, "name: old\n")
    new = max(_EXAMPLE_SITE.stat().st_mtime, SLURM_TEMPLATE.stat().st_mtime) + 3600
    os.utime(env_file, (new, new))
    monkeypatch.setenv("GBTEST_SITE_FILE", str(_EXAMPLE_SITE))
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(tmp_path) is None
    assert _rendered_name(env_file) == _example_env_name() != "old"


def test_site_file_env_switching_sites_takes_effect(tmp_path, monkeypatch):
    monkeypatch.setenv("GBTEST_SITE_FILE", str(_EXAMPLE_SITE))
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(fixture) is None
    env_file = fixture / "site-env" / "environment.yaml"
    assert _rendered_name(env_file) == _example_env_name()

    # Site B: the example with another ENV_NAME, last edited before the A render.
    site_b = tmp_path / "site-b.yaml"
    site_b.write_text(
        _EXAMPLE_SITE.read_text(encoding="utf-8").replace(
            f'ENV_NAME: "{_example_env_name()}"', 'ENV_NAME: "site-b-env"'
        ),
        encoding="utf-8",
    )
    assert yaml.safe_load(site_b.read_text(encoding="utf-8"))["ENV_NAME"] == (
        "site-b-env"
    )
    old = env_file.stat().st_mtime - 3600
    os.utime(site_b, (old, old))
    monkeypatch.setenv("GBTEST_SITE_FILE", str(site_b))
    with mock.patch.object(site_env, "local_secret_present", return_value=True):
        assert site_env.site_env_skip_reason(fixture) is None
    assert _rendered_name(env_file) == "site-b-env"

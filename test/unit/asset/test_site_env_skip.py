# SPDX-License-Identifier: Apache-2.0

"""libgbtest.site_env: when a build test on a site-file environment can run.

A site-env fixture's environment is rendered by `make test-env` into
<fixture>/site-env/environment.yaml. The shared skip reports why a test can't run:
the file is missing or unreadable, or the local space lacks an SSH key secret that the
environment names as IdentityKey.
"""

from unittest import mock

from libgbtest import site_env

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

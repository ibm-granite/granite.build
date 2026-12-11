# SPDX-License-Identifier: Apache-2.0

"""gbtest's pytest arguments: the timeout default and the all-skipped guard."""

import pytest
from libgbtest.buildrunner import gbtest
from libgbtest.buildrunner.buildtest import BuildTestSpecification


def _spec(tmp_path, text="space_uri: .\n"):
    path = tmp_path / "buildtest.yaml"
    path.write_text(text)
    return path


def test_timeout_comes_from_the_spec(tmp_path):
    args = gbtest._pytest_args(_spec(tmp_path, "timeout_minutes: 90\n"), [], None)
    assert "--timeout=5700" in args


def test_timeout_default_matches_the_spec_model_default(tmp_path):
    assert (
        gbtest.DEFAULT_TIMEOUT_MINUTES
        == BuildTestSpecification.model_fields["timeout_minutes"].default
    )
    args = gbtest._pytest_args(_spec(tmp_path), [], None)
    assert f"--timeout={30 * 60 + gbtest.TIMEOUT_MARGIN_SECONDS}" in args


def test_a_given_timeout_wins(tmp_path):
    args = gbtest._pytest_args(_spec(tmp_path), ["--timeout=42"], None)
    assert [a for a in args if a.startswith("--timeout")] == ["--timeout=42"]


def test_skip_guard_is_on_unless_allow_skips(tmp_path):
    assert "--fail-if-all-skipped" in gbtest._pytest_args(_spec(tmp_path), [], None)
    args = gbtest._pytest_args(_spec(tmp_path), ["--allow-skips", "-vv"], None)
    assert "--fail-if-all-skipped" not in args and "--allow-skips" not in args
    assert "-vv" in args


def test_the_build_yaml_override_is_passed_last(tmp_path):
    other = tmp_path / "other.yaml"
    other.write_text("x: 1\n")
    args = gbtest._pytest_args(_spec(tmp_path), [], str(other))
    assert args[-1] == f"--build-yaml={other.resolve()}"


@pytest.mark.parametrize(
    "text, message",
    [
        ("- a list\n", "must be a mapping"),
        ("timeout_minutes:\n", "timeout_minutes must be a number"),
        ("timeout_minutes: true\n", "timeout_minutes must be a number"),
    ],
)
def test_a_bad_spec_is_a_one_line_error(tmp_path, monkeypatch, capsys, text, message):
    monkeypatch.setattr("sys.argv", ["gbtest", str(_spec(tmp_path, text))])
    assert gbtest.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("gbtest: ") and message in err and "Traceback" not in err

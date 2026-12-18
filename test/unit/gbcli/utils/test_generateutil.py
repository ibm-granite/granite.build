# SPDX-License-Identifier: Apache-2.0

"""Shared template rendering / writing for the ``generate`` commands."""

import os
import stat
from pathlib import Path

import pytest

from gbcli.utils.buildutil import render_parameters, undefined_parameters
from gbcli.utils.generateutil import (
    GenerateError,
    render_template_file,
    write_generated,
)

_BASE = "base-parameters.yaml"


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_render_parameters_leaves_runtime_templating():
    out = render_parameters("a: $${X}\nb: '{{ config.y }}'\n", {"X": 1})
    assert out == "a: 1\nb: '{{ config.y }}'"


def test_undefined_parameters_lists_all_absent_names():
    text = "a: $${A}\nb: $${B.c}\nc: $${C}\n"
    assert undefined_parameters(text, {"B": {"c": 1}}) == ["A", "C"]


def test_undefined_parameters_skips_optional_ones():
    # `| default(...)`, a false `<% if %>` and a short-circuited `and` make a
    # parameter optional: only what the render reaches counts.
    text = (
        "a: $${A | default('x')}\n"
        "<%- if FLAG %>\nb: $${B}\n<%- endif %>\n"
        "<%- if Q | default('') and P != 'p' %>\nc: 1\n<%- endif %>\n"
    )
    assert undefined_parameters(text, {"FLAG": False}) == []
    assert undefined_parameters(text, {"FLAG": True}) == ["B"]


def test_render_accepts_optional_parameters(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: $${A | default('dflt')}\n")
    assert render_template_file(tmpl, _BASE) == "a: dflt\n"


def test_render_loops_over_list_and_map_parameters(tmp_path):
    tmpl = _write(
        tmp_path / "t.yaml",
        "hosts:\n<%- for h in HOSTS %>\n  - $${h}\n<%- endfor %>\n"
        "mounts:\n<%- for m in MOUNTS %>\n  $${m.src}: $${m.dst}\n<%- endfor %>\n",
    )
    params = _write(
        tmp_path / "site.yaml",
        "HOSTS: [h1, h2]\nMOUNTS:\n  - {src: /a, dst: /b}\n",
    )
    out = render_template_file(tmpl, _BASE, [params])
    assert out == "hosts:\n  - h1\n  - h2\nmounts:\n  /a: /b\n"


def test_render_ignores_keys_the_template_does_not_use(tmp_path):
    # One site file can feed both generate and `gb build start`.
    tmpl = _write(tmp_path / "t.yaml", "a: $${A}\n")
    site = _write(tmp_path / "site.yaml", "A: 1\nENVIRONMENT_URI: x\nRUN_ID: r\n")
    assert render_template_file(tmpl, _BASE, [site]) == "a: 1\n"


def test_render_layer_replaces_a_list_whole(tmp_path):
    tmpl = _write(
        tmp_path / "t.yaml", "h:\n<%- for h in HOSTS %>\n  - $${h}\n<%- endfor %>\n"
    )
    _write(tmp_path / _BASE, "HOSTS: [base1, base2]\n")
    layer = _write(tmp_path / "layer.yaml", "HOSTS: [mine]\n")
    assert render_template_file(tmpl, _BASE, [layer]) == "h:\n  - mine\n"


def test_render_layers_base_then_files_then_params(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: $${A}\nb: $${B}\nc: $${C}\n")
    _write(tmp_path / _BASE, "A: base\nB: base\nC: base\n")
    layer = _write(tmp_path / "layer.yaml", "B: layer\nC: layer\n")
    out = render_template_file(tmpl, _BASE, [layer], ["C=cli"])
    assert out == "a: base\nb: layer\nc: cli\n"


def test_render_without_base_file(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: $${n.x}\n")
    assert render_template_file(tmpl, _BASE, None, ["n.x=1"]) == "a: 1\n"


def test_render_names_every_missing_parameter(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: $${A}\nb: $${B}\n")
    with pytest.raises(GenerateError, match="A, B"):
        render_template_file(tmpl, _BASE)


def test_render_rejects_non_mapping_param_file(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: 1\n")
    bad = _write(tmp_path / "bad.yaml", "- x\n")
    with pytest.raises(GenerateError, match="mapping"):
        render_template_file(tmpl, _BASE, [bad])


def test_render_rejects_bad_param_syntax(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: 1\n")
    with pytest.raises(GenerateError, match="key=value"):
        render_template_file(tmpl, _BASE, None, ["novalue"])


def test_write_generated_is_owner_only(tmp_path):
    out = tmp_path / "env.yaml"
    write_generated("x: 1\n", str(out), [])
    assert out.read_text() == "x: 1\n"
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600


def test_write_generated_refuses_existing_without_overwrite(tmp_path):
    out = tmp_path / "env.yaml"
    out.write_text("old")
    with pytest.raises(GenerateError, match="--overwrite"):
        write_generated("new", str(out), [])
    write_generated("new", str(out), [], overwrite=True)
    assert out.read_text() == "new"


def test_write_generated_never_overwrites_an_input(tmp_path):
    tmpl = _write(tmp_path / "t.yaml", "a: 1\n")
    with pytest.raises(GenerateError, match="input"):
        write_generated("x", tmpl, [tmpl], overwrite=True)
    assert Path(tmpl).read_text() == "a: 1\n"


def test_write_generated_makes_missing_dirs_owner_only(tmp_path):
    out = tmp_path / "a" / "b" / "env.yaml"
    write_generated("x", str(out), [])
    assert out.read_text() == "x"
    assert stat.S_IMODE(os.stat(out.parent).st_mode) == 0o700


def test_write_generated_leaves_no_temp_file_on_failure(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a dir")
    with pytest.raises(GenerateError):
        write_generated("x", str(blocker / "env.yaml"), [])
    assert [p.name for p in tmp_path.iterdir()] == ["file"]


def test_write_failure_is_a_clean_error_and_leaves_no_temp(tmp_path, monkeypatch):
    def full_disk(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full_disk)
    with pytest.raises(GenerateError, match="No space left"):
        write_generated("x", str(tmp_path / "env.yaml"), [])
    assert list(tmp_path.iterdir()) == []

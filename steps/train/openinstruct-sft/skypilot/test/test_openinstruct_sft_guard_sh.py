# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_sft_guard.sh: the staged-binding-path check.

Runs the real script with a clean env, both directions: a bad staged path is
refused with an `openinstruct-sft:` reason, a valid one passes silently.
"""

import pathlib
import subprocess

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "openinstruct_sft_guard.sh"
)


def _run(
    base_model: str, dataset: str = "", *extra: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--base-model",
            base_model,
            "--dataset",
            dataset,
            *extra,
        ],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": "/tmp"},
        check=False,
    )


def _model(tmp_path: pathlib.Path) -> pathlib.Path:
    d = tmp_path / "base"
    d.mkdir()
    (d / "config.json").write_text("{}")
    return d


def test_valid_model_passes_silently(tmp_path):
    proc = _run(str(_model(tmp_path)))
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""


def test_valid_model_and_dataset_pass(tmp_path):
    ds = tmp_path / "ds"
    ds.mkdir()
    assert _run(str(_model(tmp_path)), str(ds)).returncode == 0


def test_empty_base_model_refused():
    proc = _run("")
    assert proc.returncode == 1
    assert "openinstruct-sft: ERROR no base model" in proc.stderr


def test_unrendered_jinja_refused(tmp_path):
    proc = _run("{{ bindings.base_modle.binding.path }}")
    assert proc.returncode == 1
    assert "unrendered" in proc.stderr


def test_missing_model_dir_refused(tmp_path):
    proc = _run(str(tmp_path / "nope"))
    assert proc.returncode == 1
    assert "is not a directory" in proc.stderr


def test_model_without_config_json_refused(tmp_path):
    d = tmp_path / "base"
    d.mkdir()
    proc = _run(str(d))
    assert proc.returncode == 1
    assert "config.json" in proc.stderr


def test_missing_dataset_refused(tmp_path):
    proc = _run(str(_model(tmp_path)), str(tmp_path / "nods"))
    assert proc.returncode == 1
    assert "dataset" in proc.stderr


def test_unknown_option_refused():
    proc = subprocess.run(
        ["bash", str(_SCRIPT), "--bogus", "x"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "unknown option" in proc.stderr


def _saved_dataset(
    tmp_path: pathlib.Path, marker: str = "dataset_info.json"
) -> pathlib.Path:
    d = tmp_path / "tok"
    d.mkdir()
    (d / marker).write_text("{}")
    return d


def test_tokenized_dataset_passes(tmp_path):
    for marker in ("dataset_info.json", "dataset_dict.json"):
        sub = tmp_path / marker
        sub.mkdir()
        ds = _saved_dataset(sub, marker)
        proc = _run(str(_model(sub)), "", "--tokenized-dataset", str(ds))
        assert proc.returncode == 0, proc.stderr


def test_tokenized_dataset_not_saved_with_datasets_refused(tmp_path):
    ds = tmp_path / "tok"
    ds.mkdir()
    proc = _run(str(_model(tmp_path)), "", "--tokenized-dataset", str(ds))
    assert proc.returncode == 1
    assert "not a dataset saved with datasets.save_to_disk" in proc.stderr


def test_tokenized_dataset_missing_refused(tmp_path):
    proc = _run(
        str(_model(tmp_path)), "", "--tokenized-dataset", str(tmp_path / "nope")
    )
    assert proc.returncode == 1
    assert "is not a directory" in proc.stderr


def test_unrendered_tokenized_dataset_refused(tmp_path):
    proc = _run(
        str(_model(tmp_path)),
        "",
        "--tokenized-dataset",
        "{{ bindings.x.binding.path }}",
    )
    assert proc.returncode == 1
    assert "unrendered Jinja" in proc.stderr


def test_chat_template_file_passes(tmp_path):
    tmpl = tmp_path / "t.jinja"
    tmpl.write_text("{{ messages }}")
    proc = _run(str(_model(tmp_path)), "", "--chat-template", str(tmpl))
    assert proc.returncode == 0, proc.stderr


def test_chat_template_missing_refused(tmp_path):
    proc = _run(str(_model(tmp_path)), "", "--chat-template", str(tmp_path / "t.jinja"))
    assert proc.returncode == 1
    assert "chat_template_path" in proc.stderr


def test_chat_template_relative_refused(tmp_path):
    # finetune.py runs from the open-instruct checkout, so a relative path is refused
    # even when it names a file from here.
    (tmp_path / "t.jinja").write_text("{{ messages }}")
    proc = subprocess.run(
        [
            "bash",
            str(_SCRIPT),
            "--base-model",
            str(_model(tmp_path)),
            "--chat-template",
            "t.jinja",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert proc.returncode == 1
    assert "is not an absolute path" in proc.stderr

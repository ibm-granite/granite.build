# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_rl_data.py, the dataset converter.

The fork rows below have the shape of the IBM fork's IF-RL mix (a JSON-string
list of IFEvalG constraint ids, extra_info keyed by id, a float ground_truth);
the ids and kwargs are ones that mix uses. The converted ifeval label is read
back with ast.literal_eval, as upstream's IFEvalVerifier reads it.
"""

import ast
import importlib.util
import json
import pathlib

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[1] / "src" / "openinstruct_rl_data.py"
_spec = importlib.util.spec_from_file_location("openinstruct_rl_data", _PATH)
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)

_IDENTITY = "Your name is Granite."


def _jsonl(path: pathlib.Path, rows) -> pathlib.Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _grpo_prompt(messages):
    """The prompt grpo_fast's rlvr_tokenize_v1 (open-instruct 26de9960) takes."""
    return messages if len(messages) == 1 else messages[:-1]


def _convert(tmp_path, rows, *argv):
    src = _jsonl(tmp_path / "in.jsonl", rows)
    out = tmp_path / "out.jsonl"
    rc = data.main(["--input", str(src), "--output", str(out), *argv])
    lines = out.read_text().splitlines() if out.exists() else []
    return rc, [json.loads(ln) for ln in lines]


def _fork_row(ids, kwargs, system=None):
    messages = [{"role": "user", "content": "Write about cats."}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return {
        "messages": messages,
        "dataset": json.dumps(ids),
        "ground_truth": 1.0,
        "extra_info": json.dumps(
            {i: {"instruction_kwargs": k} for i, k in zip(ids, kwargs)}
        ),
        "score": 0.0,
        "thinking_row": 0,
    }


class TestNative:
    def test_string_verifier_is_wrapped(self, tmp_path):
        rc, rows = _convert(
            tmp_path,
            [
                {
                    "messages": [{"role": "user", "content": "1+1?"}],
                    "ground_truth": "2",
                    "dataset": "gsm8k",
                }
            ],
        )
        assert rc == 0
        assert rows == [
            {
                "messages": [{"role": "user", "content": "1+1?"}],
                "ground_truth": ["2"],
                "dataset": ["gsm8k"],
            }
        ]

    def test_code_asserts_become_one_json_label(self, tmp_path):
        tests = ["assert f(1) == 2", "assert f(2) == 3"]
        rc, rows = _convert(
            tmp_path,
            [
                {
                    "messages": [{"role": "user", "content": "f"}],
                    "ground_truth": tests,
                    "dataset": "code",
                }
            ],
        )
        assert rc == 0
        # One label per verifier, a string, so the column has one type; the code
        # server's decode_tests() reads the JSON back.
        assert rows[0]["dataset"] == ["code"]
        assert json.loads(rows[0]["ground_truth"][0]) == tests

    def test_trailing_assistant_reply_dropped(self, tmp_path):
        msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        rc, rows = _convert(
            tmp_path, [{"messages": msgs, "ground_truth": "1", "dataset": "gsm8k"}]
        )
        assert rows[0]["messages"] == msgs[:1]

    @pytest.mark.parametrize(
        "prompt",
        [
            [{"role": "user", "content": "q"}],
            [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
            ],
        ],
    )
    def test_grpo_fast_reads_back_the_whole_prompt(self, tmp_path, prompt):
        msgs = [*prompt, {"role": "assistant", "content": "reply"}]
        rc, rows = _convert(
            tmp_path, [{"messages": msgs, "ground_truth": "1", "dataset": "gsm8k"}]
        )
        assert rc == 0 and _grpo_prompt(rows[0]["messages"]) == prompt

    def test_add_general_reward(self, tmp_path):
        rc, rows = _convert(
            tmp_path,
            [
                {
                    "messages": [{"role": "user", "content": "q"}],
                    "ground_truth": "1",
                    "dataset": "gsm8k",
                }
            ],
            "--add-general-reward",
        )
        assert rows[0]["dataset"] == ["gsm8k", "general_rm"]
        assert json.loads(rows[0]["ground_truth"][1]) == {
            "messages": [{"role": "user", "content": "q"}]
        }

    @pytest.mark.parametrize(
        "row,shown",
        [
            ({"ground_truth": "1", "dataset": "gsm8k"}, "no 'messages' column"),
            (
                {"messages": [], "ground_truth": "1", "dataset": "gsm8k"},
                "non-empty list",
            ),
            (
                {
                    "messages": [{"role": "user"}],
                    "ground_truth": "1",
                    "dataset": "gsm8k",
                },
                "role and a content",
            ),
            (
                {
                    "messages": [{"role": "user", "content": "q"}],
                    "ground_truth": ["1"],
                    "dataset": ["a", "b"],
                },
                "as long as",
            ),
            (
                {
                    "messages": [{"role": "user", "content": "q"}],
                    "ground_truth": "1",
                    "dataset": "",
                },
                "name a verifier",
            ),
        ],
    )
    def test_bad_rows(self, tmp_path, capsys, row, shown):
        rc, _ = _convert(tmp_path, [row])
        assert rc == 1
        assert shown in capsys.readouterr().err

    def test_no_partial_file_left(self, tmp_path):
        rc, rows = _convert(tmp_path, [{"messages": []}])
        assert rc == 1 and rows == []
        assert not (tmp_path / "out.jsonl.partial").exists()


class TestFork:
    def test_constraints_become_one_ifeval_label(self, tmp_path):
        ids = [
            "keywords:existence",
            "length_constraints:number_paragraphs",
            "combination:repeat_prompt",
        ]
        kwargs = [
            {"keywords": ["cat", "dog"]},
            {"num_paragraphs": 3},
            {"prompt_to_repeat": "Write about cats."},
        ]
        rc, rows = _convert(tmp_path, [_fork_row(ids, kwargs)], "--format", "fork")
        assert rc == 0
        assert rows[0]["dataset"] == ["ifeval"]
        # upstream IFEvalVerifier: ast.literal_eval(label)[0]
        spec = ast.literal_eval(rows[0]["ground_truth"][0])[0]
        assert spec == {"instruction_id": ids, "kwargs": kwargs}

    def test_none_kwarg_is_a_python_literal(self, tmp_path):
        rc, rows = _convert(
            tmp_path,
            [_fork_row(["detectable_format:title"], [{"x": None, "y": True}])],
            "--format",
            "fork",
        )
        assert ast.literal_eval(rows[0]["ground_truth"][0])[0]["kwargs"] == [
            {"x": None, "y": True}
        ]

    def test_missing_kwargs_are_empty(self, tmp_path):
        row = _fork_row(["detectable_format:title"], [{}])
        row["extra_info"] = "{}"
        rc, rows = _convert(tmp_path, [row], "--format", "fork")
        assert ast.literal_eval(rows[0]["ground_truth"][0])[0]["kwargs"] == [{}]

    def test_general_row(self, tmp_path):
        row = _fork_row(["general"], [{}], system="Be brief.")
        rc, rows = _convert(tmp_path, [row], "--format", "fork")
        assert rows[0]["dataset"] == ["general_rm"]
        assert json.loads(rows[0]["ground_truth"][0])["messages"] == row["messages"]

    def test_if_row_with_general_reward(self, tmp_path):
        rc, rows = _convert(
            tmp_path,
            [_fork_row(["detectable_format:title"], [{}])],
            "--format",
            "fork",
            "--add-general-reward",
        )
        assert rows[0]["dataset"] == ["ifeval", "general_rm"]

    def test_identity_row(self, tmp_path):
        row = _fork_row(["general_identity"], [{}], system="Old system prompt.")
        rc, rows = _convert(
            tmp_path,
            [row],
            "--format",
            "fork",
            "--add-general-reward",
            "--identity-system-prompt",
            _IDENTITY,
            "--identity-keywords",
            json.dumps(["ibm", "granite"]),
            "--identity-keyword-bonus",
            "2",
        )
        assert rc == 0
        # Identity replaces the general reward; the policy's prompt is unchanged.
        assert rows[0]["dataset"] == ["general_identity_rm"]
        # grpo_fast cuts the last message: the placeholder reply, not the question.
        assert rows[0]["messages"] == [*row["messages"], data.PLACEHOLDER_REPLY]
        assert _grpo_prompt(rows[0]["messages"]) == row["messages"]
        label = json.loads(rows[0]["ground_truth"][0])
        assert label == {
            "messages": [
                {"role": "system", "content": _IDENTITY},
                {"role": "user", "content": "Write about cats."},
            ],
            "keywords": ["ibm", "granite"],
            "keyword_bonus": 2.0,
        }

    def test_identity_row_without_a_prompt_refused(self, tmp_path, capsys):
        rc, _ = _convert(
            tmp_path, [_fork_row(["general_identity"], [{}])], "--format", "fork"
        )
        assert rc == 1
        assert "no identity system prompt" in capsys.readouterr().err

    def test_bad_keywords_refused(self, tmp_path, capsys):
        rc, _ = _convert(
            tmp_path,
            [_fork_row(["general"], [{}])],
            "--format",
            "fork",
            "--identity-keywords",
            '"ibm"',
        )
        assert rc == 1 and "--identity-keywords" in capsys.readouterr().err

    def test_list_dataset_column(self, tmp_path):
        row = _fork_row(["detectable_format:title"], [{}])
        row["dataset"] = ["detectable_format:title"]
        rc, rows = _convert(tmp_path, [row], "--format", "fork")
        assert rows[0]["dataset"] == ["ifeval"]


class TestInputs:
    def _row(self, i):
        return {
            "messages": [{"role": "user", "content": str(i)}],
            "ground_truth": "1",
            "dataset": "gsm8k",
        }

    def test_dir_keeps_the_split_files(self, tmp_path):
        d = tmp_path / "ds"
        (d / "data").mkdir(parents=True)
        _jsonl(d / "data" / "train-0.jsonl", [self._row(0), self._row(1)])
        _jsonl(d / "data" / "test-0.jsonl", [self._row(9)])
        # Hidden dirs (an hf download's .cache) are not data.
        (d / ".cache").mkdir()
        _jsonl(d / ".cache" / "train-x.jsonl", [self._row(8)])
        out = tmp_path / "out.jsonl"
        assert data.main(["--input", str(d), "--output", str(out)]) == 0
        assert [
            json.loads(x)["messages"][0]["content"]
            for x in out.read_text().splitlines()
        ] == ["0", "1"]

    @pytest.mark.parametrize(
        "rel, kept",
        [
            ("data/train-0.parquet", True),
            ("train/x.jsonl", True),
            ("train.jsonl", True),
            ("gsm8k_train.jsonl", True),
            ("gsm8k-train.jsonl", True),
            ("pretrain-0.jsonl", False),
            ("constrained/x.jsonl", False),
            ("trainer.jsonl", False),
        ],
    )
    def test_split_matches_a_component_or_stem(self, rel, kept):
        assert data._names_split(pathlib.Path(rel), "train") is kept

    def test_substring_named_files_are_not_the_split(self, tmp_path):
        d = tmp_path / "ds"
        d.mkdir()
        _jsonl(d / "train.jsonl", [self._row(0)])
        _jsonl(d / "pretrain.jsonl", [self._row(7)])
        out = tmp_path / "out.jsonl"
        assert data.main(["--input", str(d), "--output", str(out)]) == 0
        assert [
            json.loads(x)["messages"][0]["content"]
            for x in out.read_text().splitlines()
        ] == ["0"]

    def test_dir_without_split_names_reads_all(self, tmp_path, capsys):
        d = tmp_path / "ds"
        d.mkdir()
        _jsonl(d / "a.jsonl", [self._row(0)])
        _jsonl(d / "b.jsonl", [self._row(1)])
        out = tmp_path / "out.jsonl"
        assert data.main(["--input", str(d), "--output", str(out)]) == 0
        assert len(out.read_text().splitlines()) == 2
        # Said, with the files, so a test split read as train is visible.
        err = capsys.readouterr().err
        assert "WARNING no file under" in err and "names the split 'train'" in err
        assert "a.jsonl, b.jsonl" in err

    def test_the_fallback_list_is_capped(self, tmp_path, capsys):
        d = tmp_path / "ds"
        d.mkdir()
        for i in range(12):
            _jsonl(d / f"part{i:02d}.jsonl", [self._row(i)])
        data.input_files(d, "train")
        err = capsys.readouterr().err
        assert "part07.jsonl" in err and "part08.jsonl" not in err
        assert "and 4 more" in err

    def test_a_split_match_says_nothing(self, tmp_path, capsys):
        d = tmp_path / "ds"
        d.mkdir()
        _jsonl(d / "train.jsonl", [self._row(0)])
        _jsonl(d / "test.jsonl", [self._row(1)])
        data.input_files(d, "train")
        assert capsys.readouterr().err == ""

    def test_json_list_file(self, tmp_path):
        src = tmp_path / "rows.json"
        src.write_text(json.dumps([self._row(0)]))
        out = tmp_path / "out.jsonl"
        assert data.main(["--input", str(src), "--output", str(out)]) == 0

    def test_parquet(self, tmp_path):
        pq = pytest.importorskip("pyarrow.parquet")
        import pyarrow as pa

        src = tmp_path / "train.parquet"
        pq.write_table(pa.Table.from_pylist([self._row(0)]), src)
        out = tmp_path / "out.jsonl"
        assert data.main(["--input", str(src), "--output", str(out)]) == 0
        assert json.loads(out.read_text())["dataset"] == ["gsm8k"]

    @pytest.mark.parametrize("name", ["missing", "empty_dir", "notes.txt"])
    def test_no_data(self, tmp_path, capsys, name):
        p = tmp_path / name
        if name == "empty_dir":
            p.mkdir()
        elif name == "notes.txt":
            p.write_text("x")
        assert (
            data.main(["--input", str(p), "--output", str(tmp_path / "o.jsonl")]) == 1
        )
        assert "openinstruct-rl: ERROR dataset:" in capsys.readouterr().err

    def test_empty_file(self, tmp_path, capsys):
        p = tmp_path / "train.jsonl"
        p.write_text("\n")
        assert (
            data.main(["--input", str(p), "--output", str(tmp_path / "o.jsonl")]) == 1
        )
        assert "holds no rows" in capsys.readouterr().err

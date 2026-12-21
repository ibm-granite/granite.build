# SPDX-License-Identifier: Apache-2.0

"""Turn the bound RL dataset into the one JSONL file grpo_fast trains on.

grpo_fast reads a local dataset only as a single ``.jsonl`` or ``.parquet`` file
(``--dataset_mixer_list <file> <fraction>``), and every row as ``messages`` (the
prompt; see grpo_messages), ``ground_truth`` and ``dataset``
(the verifier that scores the reply against that ground truth; both may be lists,
one label per verifier, rewards summed). This script reads the step's ``dataset``
input, a file or a directory of ``.jsonl`` / ``.json`` / ``.parquet`` files (an
``hf://`` dataset as staged), and writes that file, with every label a string so
the column has one type however the verifiers mix (a code row's list of asserts
becomes its JSON; the code server decodes it).

``--format native``: rows already in upstream's format; only normalized.

``--format fork``: rows in the IBM fork's format (the open_instruct fork the LSF
RL recipes ran): ``dataset`` is a list (or its JSON) of IFEval constraint ids
(``keywords:existence``, ...) plus, optionally, ``general`` or
``general_identity``, and ``extra_info`` (a dict or its JSON) maps each id to
``{"instruction_kwargs": {...}}``. Each row becomes

* ``ifeval`` with the label ``[{"instruction_id": [ids], "kwargs": [kwargs]}]``
  (upstream's IFEval verifier: the reward is the fraction of constraints met,
  times ``--verification_reward``, as the fork's average of 0-or-full per
  constraint; with a reward-model reward too, upstream sums where the fork
  averaged), when the row has constraint ids;
* ``general_rm`` (patches/rm_reward.py: the reward model's score, unscaled) for
  ``general``, and for every row under ``--add-general-reward``;
* ``general_identity_rm`` for ``general_identity``: the reward model scores the
  reply under ``--identity-system-prompt`` (in place of the row's system prompt;
  the policy's prompt is unchanged), plus ``--identity-keyword-bonus`` times the
  share of ``--identity-keywords`` the reply contains.

The fork's ``ground_truth``, ``score`` and ``thinking_row`` columns are not used.
Prints one summary line: rows written and rows per verifier.

CONTRACT
  openinstruct_rl_data.py --input <file-or-dir> --output <file.jsonl>
      [--format native|fork] [--split train] [--add-general-reward]
      [--identity-system-prompt <text>] [--identity-keywords <json list>]
      [--identity-keyword-bonus <float>]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import Any, Iterator

_SUFFIXES = (".jsonl", ".json", ".parquet")
GENERAL_IDS = ("general", "general_identity")


class DataError(ValueError):
    """A row or input the converter refuses; the message names it."""


def input_files(path: pathlib.Path, split: str) -> list[pathlib.Path]:
    """The data files under ``path``: itself, or those of the split under a dir.

    :param path: A data file, or a directory searched recursively (hidden entries
        such as ``.cache`` are skipped).
    :param split: Under a directory with files for several splits, keep the files
        whose path names this split: a directory named it, or a file name whose
        stem is it or starts or ends with it at a ``-``, ``_`` or ``.`` boundary
        (``train`` keeps ``data/train-0.parquet``, ``train/x.jsonl`` and
        ``gsm8k_train.jsonl``, not ``pretrain-0.jsonl`` or ``constrained/x.jsonl``).
        When no file names it, every file is read, and a warning on stderr names
        them (a test or validation file would otherwise be trained on unseen).
    :returns: The files, sorted.
    :raises DataError: When there is no data file.
    """
    if path.is_file():
        if path.suffix not in _SUFFIXES:
            raise DataError(f"{path} is not a .jsonl, .json or .parquet file")
        return [path]
    if not path.is_dir():
        raise DataError(f"{path} does not exist")
    files = sorted(
        p
        for p in path.rglob("*")
        if p.is_file()
        and p.suffix in _SUFFIXES
        and not any(part.startswith(".") for part in p.relative_to(path).parts)
    )
    if not files:
        raise DataError(f"{path} holds no .jsonl, .json or .parquet file")
    named = [p for p in files if _names_split(p.relative_to(path), split)]
    if named:
        return named
    shown = [str(p.relative_to(path)) for p in files[:_SHOWN]]
    more = f", and {len(files) - _SHOWN} more" if len(files) > _SHOWN else ""
    print(
        f"openinstruct-rl: WARNING no file under {path} names the split "
        f"'{split}'; reading all {len(files)}: {', '.join(shown)}{more}",
        file=sys.stderr,
    )
    return files


# How many files the no-split warning names.
_SHOWN = 8


def _names_split(rel: pathlib.Path, split: str) -> bool:
    """Whether ``rel`` names ``split``, as a directory or in its file name."""
    if split in rel.parts[:-1]:
        return True
    stem = rel.name.split(".", 1)[0]
    return any(
        stem == split or stem.startswith(split + sep) or stem.endswith(sep + split)
        for sep in "-_"
    )


def read_rows(files: list[pathlib.Path]) -> Iterator[dict[str, Any]]:
    """Yield the rows of ``files`` in order (JSON Lines, a JSON list, or Parquet)."""
    for f in files:
        if f.suffix == ".parquet":
            import pyarrow.parquet as pq  # in the image; not needed for JSON

            for batch in pq.ParquetFile(f).iter_batches():
                yield from batch.to_pylist()
            continue
        text = f.read_text(encoding="utf-8")
        stripped = text.lstrip()
        if f.suffix == ".json" and stripped.startswith("["):
            rows = json.loads(text)
            if not isinstance(rows, list):
                raise DataError(f"{f}: expected a JSON list of rows")
            yield from rows
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise DataError(f"{f}:{n}: not JSON: {e}") from None


def _maybe_json(value: Any) -> Any:
    """``value``, or what it decodes to when it is a JSON list/object string."""
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def _label(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


# The placeholder reply grpo_messages appends; its content is never read.
PLACEHOLDER_REPLY = {"role": "assistant", "content": ""}


def grpo_messages(prompt: list[dict[str, str]]) -> list[dict[str, str]]:
    """``prompt`` as grpo_fast must read it back.

    grpo_fast's rlvr_tokenize_v1 takes a row of one message as the prompt, and of
    more than one as everything but the last message, whatever its role: it assumes
    the last is the reply. A ``[system, user]`` prompt would lose its question. So a
    prompt of two or more messages gets a placeholder reply for grpo_fast to cut.
    """
    return prompt if len(prompt) == 1 else [*prompt, dict(PLACEHOLDER_REPLY)]


def prompt_messages(messages: Any, where: str) -> list[dict[str, str]]:
    """The prompt: ``messages`` without a trailing assistant reply (as grpo_fast)."""
    messages = _maybe_json(messages)
    if not isinstance(messages, list) or not messages:
        raise DataError(f"{where}: messages must be a non-empty list")
    for m in messages:
        if not isinstance(m, dict) or "role" not in m or "content" not in m:
            raise DataError(f"{where}: every message needs a role and a content")
    if len(messages) > 1 and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]


def native_row(row: dict[str, Any], where: str) -> dict[str, Any]:
    """An upstream-format row, normalized to list[str] ground_truth and dataset."""
    for key in ("messages", "ground_truth", "dataset"):
        if key not in row:
            raise DataError(f"{where}: no '{key}' column (--format native)")
    messages = prompt_messages(row["messages"], where)
    dataset, truth = row["dataset"], row["ground_truth"]
    if isinstance(dataset, str):
        dataset, truth = [dataset], [truth]
    if (
        not isinstance(dataset, list)
        or not dataset
        or not all(isinstance(d, str) and d for d in dataset)
    ):
        raise DataError(f"{where}: dataset must name a verifier, or be a list of them")
    if not isinstance(truth, list) or len(truth) != len(dataset):
        raise DataError(
            f"{where}: ground_truth must be a list as long as the dataset list"
        )
    return {
        "messages": messages,
        "ground_truth": [_label(t) for t in truth],
        "dataset": dataset,
    }


def fork_row(
    row: dict[str, Any],
    where: str,
    *,
    add_general_reward: bool,
    identity_system_prompt: str,
    identity_keywords: list[str],
    identity_keyword_bonus: float,
) -> dict[str, Any]:
    """A fork-format row as upstream's (see the module docstring)."""
    for key in ("messages", "dataset"):
        if key not in row:
            raise DataError(f"{where}: no '{key}' column (--format fork)")
    messages = prompt_messages(row["messages"], where)
    ids = _maybe_json(row["dataset"])
    if isinstance(ids, str):
        ids = [ids]
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(i, str) and i for i in ids)
    ):
        raise DataError(
            f"{where}: dataset must be a list of constraint ids (or its JSON)"
        )
    extra = _maybe_json(row.get("extra_info") or {})
    if not isinstance(extra, dict):
        raise DataError(f"{where}: extra_info must be an object (or its JSON)")

    constraints = [i for i in ids if i not in GENERAL_IDS]
    dataset: list[str] = []
    truth: list[str] = []
    if constraints:
        kwargs = []
        for i in constraints:
            info = _maybe_json(extra.get(i) or {})
            kw = info.get("instruction_kwargs") if isinstance(info, dict) else None
            kw = _maybe_json(kw) or {}
            if not isinstance(kw, dict):
                raise DataError(
                    f"{where}: extra_info[{i!r}].instruction_kwargs must be an object"
                )
            kwargs.append(kw)
        dataset.append("ifeval")
        # upstream's IFEvalVerifier reads the label with ast.literal_eval: a Python
        # literal (None, True), not JSON (null, true).
        truth.append(repr([{"instruction_id": constraints, "kwargs": kwargs}]))
    if "general_identity" in ids:
        if not identity_system_prompt:
            raise DataError(
                f"{where}: a general_identity row, but no identity system prompt is set "
                "(openinstruct_rl_config.identity_system_prompt)"
            )
        rm_messages = [m for m in messages if m["role"] != "system"]
        rm_messages = [
            {"role": "system", "content": identity_system_prompt}
        ] + rm_messages
        dataset.append("general_identity_rm")
        truth.append(
            json.dumps(
                {
                    "messages": rm_messages,
                    "keywords": identity_keywords,
                    "keyword_bonus": identity_keyword_bonus,
                }
            )
        )
    elif "general" in ids or add_general_reward:
        dataset.append("general_rm")
        truth.append(json.dumps({"messages": messages}))
    if not dataset:
        raise DataError(f"{where}: no constraint ids and no general reward")
    return {"messages": messages, "ground_truth": truth, "dataset": dataset}


def convert(args: argparse.Namespace) -> collections.Counter:
    """Write ``args.output``; return the rows per verifier (and ``rows``)."""
    keywords = json.loads(args.identity_keywords) if args.identity_keywords else []
    if not isinstance(keywords, list) or not all(
        isinstance(k, str) and k for k in keywords
    ):
        raise DataError("--identity-keywords must be a JSON list of non-empty strings")
    files = input_files(pathlib.Path(args.input), args.split)
    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    counts: collections.Counter = collections.Counter()
    try:
        _write(tmp, files, args, keywords, counts)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if not counts["rows"]:
        tmp.unlink()
        raise DataError(f"{args.input} holds no rows")
    tmp.replace(out)
    return counts


def _write(tmp: pathlib.Path, files, args, keywords, counts) -> None:
    """Write the converted rows of ``files`` to ``tmp``, counting them."""
    with tmp.open("w", encoding="utf-8") as fh:
        for n, row in enumerate(read_rows(files), 1):
            where = f"row {n}"
            if not isinstance(row, dict):
                raise DataError(f"{where}: not an object")
            if args.format == "fork":
                new = fork_row(
                    row,
                    where,
                    add_general_reward=args.add_general_reward,
                    identity_system_prompt=args.identity_system_prompt,
                    identity_keywords=keywords,
                    identity_keyword_bonus=args.identity_keyword_bonus,
                )
            else:
                new = native_row(row, where)
                if args.add_general_reward and "general_rm" not in new["dataset"]:
                    new["dataset"].append("general_rm")
                    new["ground_truth"].append(
                        json.dumps({"messages": new["messages"]})
                    )
            new["messages"] = grpo_messages(new["messages"])
            fh.write(json.dumps(new, ensure_ascii=False) + "\n")
            counts["rows"] += 1
            counts.update(new["dataset"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], allow_abbrev=False
    )
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--format", choices=["native", "fork"], default="native")
    p.add_argument("--split", default="train")
    p.add_argument("--add-general-reward", action="store_true")
    p.add_argument("--identity-system-prompt", default="")
    p.add_argument("--identity-keywords", default="")
    p.add_argument("--identity-keyword-bonus", type=float, default=0.0)
    args = p.parse_args(argv)
    try:
        counts = convert(args)
    except DataError as e:
        print(f"openinstruct-rl: ERROR dataset: {e}", file=sys.stderr)
        return 1
    rows = counts.pop("rows")
    per = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    print(f"openinstruct-rl: dataset: {rows} rows ({per}) -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

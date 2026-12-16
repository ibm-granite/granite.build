# SPDX-License-Identifier: Apache-2.0

"""Make the model finetune.py saved into one that is ready to publish and serve.

Run by openinstruct_sft_run.sh on the staged model directory, after training saved
it and before the step moves it to output_path and registers it. It edits the
directory in place and prints one line per change.

What finetune.py saves is right for the trainer, and five things in it are wrong
for a consumer:

1. The weights are float32. FSDP keeps float32 master weights and saves those, so
   a bf16 base model comes out twice the size, and vLLM serves a float32
   checkpoint in float16 by default. The weights are cast back to the base
   model's dtype.
2. transformers 5 writes RoPE settings only inside a nested ``rope_parameters``
   dict. vLLM and other consumers on the transformers 4 schema read the top-level
   ``rope_theta``, do not find it and take the class default: granite 4 is then
   served at RoPE base 10,000 instead of 10,000,000. Every numeric value in a
   nested ``*_parameters`` dict is copied to the top level, and the nested dict
   is kept.
3. ``tokenizer_config.json`` has ``padding_side: left`` and load-time keys
   (``is_local``, ``local_files_only``) that are not tokenizer configuration.
4. ``tokenizer.json`` can carry the trainer's live truncation and padding state.
5. With tied embeddings, the gathered FSDP state dict stores the shared matrix
   twice, as ``lm_head.weight`` and the input embedding (205 MB of a 910 MB bf16
   350m model). Consumers of a ``tie_word_embeddings: true`` config use the input
   embedding for both, so a stored ``lm_head.weight`` is either redundant (when it
   is bit-identical; it is dropped) or silently ignored (when it differs; the
   model is refused, because what would be served is not what was trained).

The config and tokenizer rules are the ones space://steps/aux/hf-export applies
to a training checkpoint (steps/aux/hf-export/skypilot/src/export_hf_model.py;
its comments record why each one matters). This step's image does not contain
that module, so the rules are restated here, and
test/test_openinstruct_sft_finalize.py checks they still give the same result
as hf-export's.

``tokenizer_class`` is left as the base model had it, except for transformers 5's
``TokenizersBackend`` name, which transformers 4 cannot load (hf-export does the
same).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

NESTED_PARAM_SUFFIX = "_parameters"
FLOAT_SENTINEL_KEY = "__float__"
STRIP_TOKENIZER_KEYS = ("local_files_only", "is_local")
TOKENIZER_CLASS_REWRITES = {"TokenizersBackend": "PreTrainedTokenizerFast"}
STRIP_TOKENIZER_JSON_RUNTIME_KEYS = ("truncation", "padding")
PUBLISHED_PADDING_SIDE = "right"
# config.json spellings of the dtypes a base model is stored in.
DTYPES = ("bfloat16", "float16", "float32")


class FinalizeError(Exception):
    pass


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _has_float_sentinel(value: Any) -> bool:
    if isinstance(value, dict):
        return FLOAT_SENTINEL_KEY in value or any(
            _has_float_sentinel(v) for v in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_has_float_sentinel(v) for v in value)
    return False


def config_dtype(cfg: dict[str, Any]) -> str | None:
    """The dtype a config.json records: ``dtype`` (transformers 5) or ``torch_dtype``."""
    for key in ("dtype", "torch_dtype"):
        value = cfg.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def normalise_model_config(
    raw: dict[str, Any], *, dtype: str | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Return (config.json to publish, changes made).

    Copies numeric values out of nested ``*_parameters`` dicts to the top level,
    turns ``use_cache`` back on, drops keys holding transformers 5's
    non-finite-float sentinel, and, when ``dtype`` is given, records it under both
    ``dtype`` and ``torch_dtype``. Refuses when a top-level key and its nested copy
    disagree, because the two transformers generations would then serve different
    models.
    """
    out = dict(raw)
    changes: list[str] = []
    for parent, nested in sorted(raw.items()):
        if not (parent.endswith(NESTED_PARAM_SUFFIX) and isinstance(nested, dict)):
            continue
        for key, value in sorted(nested.items()):
            if not _is_number(value):
                continue
            if key in out:
                if out[key] != value:
                    raise FinalizeError(
                        f"config.json: {parent}.{key}={value!r} disagrees with top-level "
                        f"{key}={out[key]!r}; not guessing which one consumers should get."
                    )
                continue
            out[key] = value
            changes.append(
                f"config.json: copied {parent}.{key}={value!r} to top-level {key}"
            )
    if out.get("use_cache") is False:
        out["use_cache"] = True
        changes.append("config.json: use_cache False -> True")
    for key in [k for k, v in sorted(out.items()) if _has_float_sentinel(v)]:
        out.pop(key)
        changes.append(
            f"config.json: dropped {key} (a transformers 5 {FLOAT_SENTINEL_KEY!r} value)"
        )
    if dtype is not None:
        for key in ("dtype", "torch_dtype"):
            if out.get(key) != dtype:
                changes.append(f"config.json: {key} {out.get(key)!r} -> {dtype!r}")
                out[key] = dtype
    return out, changes


def assert_config_portable(cfg: dict[str, Any]) -> None:
    """Raise unless every nested numeric value is also at the top level, and no
    key holds a sentinel only transformers 5 can read."""
    for parent, nested in sorted(cfg.items()):
        if not (parent.endswith(NESTED_PARAM_SUFFIX) and isinstance(nested, dict)):
            continue
        for key, value in sorted(nested.items()):
            if _is_number(value) and cfg.get(key) != value:
                raise FinalizeError(
                    f"config.json: {parent}.{key}={value!r} but top-level {key}="
                    f"{cfg.get(key)!r}; a transformers 4 consumer would serve the wrong value."
                )
    for key, value in sorted(cfg.items()):
        if _has_float_sentinel(value):
            raise FinalizeError(
                f"config.json: {key}={value!r} holds a {FLOAT_SENTINEL_KEY!r} value."
            )


def normalise_tokenizer_config(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    out = dict(raw)
    changes: list[str] = []
    for key in STRIP_TOKENIZER_KEYS:
        if key in out:
            del out[key]
            changes.append(f"tokenizer_config.json: removed {key}")
    current = out.get("tokenizer_class")
    portable = TOKENIZER_CLASS_REWRITES.get(current) if current else None
    if portable is not None:
        out["tokenizer_class"] = portable
        changes.append(
            f"tokenizer_config.json: tokenizer_class {current!r} -> {portable!r}"
        )
    if out.get("padding_side") != PUBLISHED_PADDING_SIDE:
        changes.append(
            f"tokenizer_config.json: padding_side {out.get('padding_side')!r} -> "
            f"{PUBLISHED_PADDING_SIDE!r}"
        )
        out["padding_side"] = PUBLISHED_PADDING_SIDE
    return out, changes


def normalise_tokenizer_json(raw: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    out = dict(raw)
    changes: list[str] = []
    for key in STRIP_TOKENIZER_JSON_RUNTIME_KEYS:
        if out.get(key) is not None:
            out[key] = None
            changes.append(f"tokenizer.json: cleared {key}")
    return out, changes


LM_HEAD = "lm_head.weight"
# Bytes per element for the safetensors dtype names the index's total_size counts.
_SAFETENSORS_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _weight_files(model_dir: Path) -> dict[str, Path]:
    """Tensor name -> the safetensors file holding it."""
    from safetensors import safe_open  # noqa: PLC0415

    where: dict[str, Path] = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), "pt") as f:
            for name in f.keys():
                where[name] = path
    return where


def _rewrite_index(model_dir: Path) -> None:
    """Make a sharded index's weight_map and total_size match the files on disk."""
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file():
        return
    from safetensors import safe_open  # noqa: PLC0415

    data = json.loads(index.read_text())
    weight_map: dict[str, str] = {}
    total = 0
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), "pt") as f:
            for name in f.keys():
                sl = f.get_slice(name)
                numel = 1
                for dim in sl.get_shape():
                    numel *= dim
                total += numel * _SAFETENSORS_ITEMSIZE[sl.get_dtype()]
                weight_map[name] = path.name
    data["weight_map"] = dict(sorted(weight_map.items()))
    data.setdefault("metadata", {})["total_size"] = total
    index.write_text(json.dumps(data, indent=2) + "\n")


def drop_tied_lm_head(model_dir: Path, cfg: dict[str, Any]) -> list[str]:
    """Drop a stored lm_head.weight that a tied config ignores, or refuse the model.

    Only when config.json says ``tie_word_embeddings: true`` (absent is left alone:
    its default differs by model class). The input embedding is the one other
    tensor whose name contains ``embed`` and whose shape matches; with none or
    several, nothing is changed and the reason is reported.
    """
    if cfg.get("tie_word_embeddings") is not True:
        return []
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    where = _weight_files(model_dir)
    if LM_HEAD not in where:
        return []

    def tensor(name: str) -> "torch.Tensor":
        with safe_open(str(where[name]), "pt") as f:
            return f.get_tensor(name)

    def shape(name: str) -> tuple[int, ...]:
        with safe_open(str(where[name]), "pt") as f:
            return tuple(f.get_slice(name).get_shape())

    head = tensor(LM_HEAD)
    candidates = [
        n
        for n in where
        if n != LM_HEAD and "embed" in n and shape(n) == tuple(head.shape)
    ]
    if len(candidates) != 1:
        return [
            f"weights: kept {LM_HEAD} (tie_word_embeddings is true, but "
            f"{len(candidates)} input embeddings of shape {tuple(head.shape)} were found, "
            "not one)"
        ]
    embed = candidates[0]
    if not torch.equal(head, tensor(embed)):
        raise FinalizeError(
            f"tie_word_embeddings is true but {LM_HEAD} differs from {embed}. Consumers "
            f"would use {embed} for both and serve a model that was not trained; the "
            "tie broke during training."
        )
    path = where[LM_HEAD]
    rest = {n: t for n, t in load_file(str(path)).items() if n != LM_HEAD}
    if rest:
        tmp = path.with_name(path.name + ".tmp")
        save_file(rest, str(tmp), metadata={"format": "pt"})
        tmp.replace(path)
    else:
        path.unlink()
    _rewrite_index(model_dir)
    return [
        f"weights: dropped {LM_HEAD} (bit-identical to {embed}; tie_word_embeddings is true)"
    ]


def cast_weights(model_dir: Path, dtype: str) -> list[str]:
    """Cast every floating-point tensor in the directory's safetensors files to dtype.

    One file at a time, so peak memory is the largest shard, not the model. The
    index's total_size is rewritten to match.
    """
    import torch  # noqa: PLC0415 - only this function needs the image's torch
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    target = getattr(torch, dtype)
    changes: list[str] = []
    for path in sorted(model_dir.glob("*.safetensors")):
        tensors = load_file(str(path))
        before = {str(t.dtype).removeprefix("torch.") for t in tensors.values()}
        cast = {
            name: (
                t.to(target) if t.is_floating_point() and t.dtype != target else t
            ).contiguous()
            for name, t in tensors.items()
        }
        if any(cast[n].dtype != tensors[n].dtype for n in tensors):
            tmp = path.with_name(path.name + ".tmp")
            save_file(cast, str(tmp), metadata={"format": "pt"})
            tmp.replace(path)
            changes.append(f"{path.name}: {'/'.join(sorted(before))} -> {dtype}")
    if changes:
        _rewrite_index(model_dir)
    return changes


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise FinalizeError(f"{path} could not be read as JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise FinalizeError(f"{path} is not a JSON object")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def finalize(model_dir: Path, base_model: Path) -> list[str]:
    cfg_path = model_dir / "config.json"
    cfg = _load_json(cfg_path)
    base_cfg_path = base_model / "config.json"
    base_dtype = (
        config_dtype(_load_json(base_cfg_path)) if base_cfg_path.is_file() else None
    )
    if base_dtype is not None and base_dtype not in DTYPES:
        raise FinalizeError(
            f"base model {base_model} records dtype {base_dtype!r}, not one of {list(DTYPES)}."
        )

    if not list(model_dir.glob("*.safetensors")):
        raise FinalizeError(f"{model_dir} has no *.safetensors weights.")
    # Before the cast, so the cast does not rewrite a tensor about to be dropped.
    changes = drop_tied_lm_head(model_dir, cfg)
    if base_dtype is None:
        changes.append(f"weights: kept as saved (no dtype in {base_cfg_path})")
    else:
        changes += cast_weights(model_dir, base_dtype)

    cfg, cfg_changes = normalise_model_config(cfg, dtype=base_dtype)
    assert_config_portable(cfg)
    _write_json(cfg_path, cfg)
    changes += cfg_changes

    for name, normalise in (
        ("tokenizer_config.json", normalise_tokenizer_config),
        ("tokenizer.json", normalise_tokenizer_json),
    ):
        path = model_dir / name
        if path.is_file():
            data, more = normalise(_load_json(path))
            if more:
                _write_json(path, data)
                changes += more
    return changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        changes = finalize(args.model_dir, args.base_model)
    except FinalizeError as exc:
        print(f"openinstruct-sft: ERROR finalize: {exc}", file=sys.stderr)
        return 1
    for line in changes or ["nothing to change"]:
        print(f"openinstruct-sft: finalize: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

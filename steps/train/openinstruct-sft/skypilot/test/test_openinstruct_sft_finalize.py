# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_sft_finalize.py.

The config and tokenizer rules need only the standard library. The weight cast
needs torch and safetensors, so those tests skip in the repo venv; run them in the
image, with this step directory mounted, after a build:

    podman run --rm --platform linux/amd64 --entrypoint bash \\
      -v "$PWD:/step:ro" <IMAGE_REF> \\
      -c 'python -m pytest -p no:cacheprovider /step/test/test_openinstruct_sft_finalize.py'

The parity tests check that the rules give the same result as
space://steps/aux/hf-export's (steps/aux/hf-export/skypilot/src/export_hf_model.py),
which they restate; they skip where that source is absent (in the image).
"""

import importlib.util
import json
import pathlib
import sys

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
# steps/aux/hf-export/skypilot/src in a checkout; absent where the step dir is
# mounted on its own (in the image).
_HF_EXPORT_SRC = (
    _STEP_DIR.parents[2] / "aux" / "hf-export" / "skypilot" / "src"
    if len(_STEP_DIR.parents) > 2
    else _STEP_DIR / "_no_hf_export"
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fin = _load(
    "openinstruct_sft_finalize", _STEP_DIR / "src" / "openinstruct_sft_finalize.py"
)

# config.json as transformers 5.4.0 wrote it for granite-4.0-350m in the SLURM
# smoke run (the keys these rules touch), and the base model's.
_SAVED_CONFIG = {
    "architectures": ["GraniteMoeHybridForCausalLM"],
    "dtype": "float32",
    "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": True,
    "use_cache": False,
    "time_step_limit": [0.0, {"__float__": "Infinity"}],
}
_BASE_CONFIG = {"torch_dtype": "bfloat16", "rope_theta": 10000000}
_SAVED_TOKENIZER_CONFIG = {
    "backend": "tokenizers",
    "is_local": True,
    "padding_side": "left",
    "tokenizer_class": "GPT2Tokenizer",
}


class TestModelConfig:
    def test_smoke_config(self):
        out, changes = fin.normalise_model_config(_SAVED_CONFIG, dtype="bfloat16")
        assert out["rope_theta"] == 10000000
        assert out["rope_parameters"] == _SAVED_CONFIG["rope_parameters"]
        assert "rope_type" not in out
        assert out["use_cache"] is True
        assert "time_step_limit" not in out
        assert out["dtype"] == out["torch_dtype"] == "bfloat16"
        assert len(changes) == 5
        fin.assert_config_portable(out)

    def test_without_dtype_leaves_it(self):
        out, _ = fin.normalise_model_config(_SAVED_CONFIG)
        assert out["dtype"] == "float32" and "torch_dtype" not in out

    def test_agreeing_top_level_kept(self):
        out, changes = fin.normalise_model_config(
            {"rope_theta": 5, "rope_parameters": {"rope_theta": 5}}
        )
        assert out["rope_theta"] == 5 and changes == []

    def test_disagreeing_top_level_refused(self):
        with pytest.raises(fin.FinalizeError, match="disagrees"):
            fin.normalise_model_config(
                {"rope_theta": 1, "rope_parameters": {"rope_theta": 5}}
            )

    def test_bool_is_not_copied(self):
        out, _ = fin.normalise_model_config({"x_parameters": {"flag": True}})
        assert "flag" not in out

    @pytest.mark.parametrize(
        "cfg",
        [
            {"rope_parameters": {"rope_theta": 5}},
            {"rope_theta": 1, "rope_parameters": {"rope_theta": 5}},
            {"limit": [0.0, {"__float__": "Infinity"}]},
        ],
    )
    def test_portability_check_refuses(self, cfg):
        with pytest.raises(fin.FinalizeError):
            fin.assert_config_portable(cfg)

    @pytest.mark.parametrize(
        "cfg, want",
        [
            ({"dtype": "bfloat16"}, "bfloat16"),
            ({"torch_dtype": "float16"}, "float16"),
            ({"dtype": "bfloat16", "torch_dtype": "float32"}, "bfloat16"),
            ({}, None),
        ],
    )
    def test_config_dtype(self, cfg, want):
        assert fin.config_dtype(cfg) == want


class TestTokenizer:
    def test_smoke_tokenizer_config(self):
        out, changes = fin.normalise_tokenizer_config(_SAVED_TOKENIZER_CONFIG)
        assert out == {
            "backend": "tokenizers",
            "padding_side": "right",
            "tokenizer_class": "GPT2Tokenizer",
        }
        assert len(changes) == 2

    def test_transformers5_backend_class_rewritten(self):
        out, _ = fin.normalise_tokenizer_config(
            {"tokenizer_class": "TokenizersBackend"}
        )
        assert out["tokenizer_class"] == "PreTrainedTokenizerFast"

    def test_tokenizer_json_runtime_state_cleared(self):
        raw = {
            "truncation": {"max_length": 466},
            "padding": None,
            "model": {"type": "BPE"},
        }
        out, changes = fin.normalise_tokenizer_json(raw)
        assert out == {"truncation": None, "padding": None, "model": {"type": "BPE"}}
        assert changes == ["tokenizer.json: cleared truncation"]


def _model_dir(tmp_path, *, cfg=None, base_cfg=None, weights=True):
    model, base = tmp_path / "model", tmp_path / "base"
    model.mkdir()
    base.mkdir()
    (model / "config.json").write_text(json.dumps(cfg or _SAVED_CONFIG))
    (model / "tokenizer_config.json").write_text(json.dumps(_SAVED_TOKENIZER_CONFIG))
    (model / "tokenizer.json").write_text(
        json.dumps({"truncation": None, "padding": None})
    )
    if base_cfg is not False:
        (base / "config.json").write_text(json.dumps(base_cfg or _BASE_CONFIG))
    if weights:
        (model / "model.safetensors").write_bytes(b"")
    return model, base


class TestFinalize:
    def test_json_files_rewritten(self, tmp_path, monkeypatch):
        model, base = _model_dir(tmp_path)
        cast = []
        monkeypatch.setattr(fin, "drop_tied_lm_head", lambda d, c: ["tied"])
        monkeypatch.setattr(
            fin, "cast_weights", lambda d, t: cast.append((d, t)) or ["cast"]
        )
        changes = fin.finalize(model, base)
        assert cast == [(model, "bfloat16")]
        cfg = json.loads((model / "config.json").read_text())
        assert cfg["rope_theta"] == 10000000 and cfg["torch_dtype"] == "bfloat16"
        tok = json.loads((model / "tokenizer_config.json").read_text())
        assert tok["padding_side"] == "right"
        assert changes[:2] == ["tied", "cast"]

    def test_base_without_dtype_keeps_weights(self, tmp_path, monkeypatch):
        model, base = _model_dir(tmp_path, base_cfg={"rope_theta": 1})
        monkeypatch.setattr(fin, "drop_tied_lm_head", lambda d, c: [])
        monkeypatch.setattr(fin, "cast_weights", lambda d, t: pytest.fail("cast"))
        changes = fin.finalize(model, base)
        assert changes[0].startswith("weights: kept as saved")
        assert json.loads((model / "config.json").read_text())["dtype"] == "float32"

    def test_no_weights_refused(self, tmp_path):
        model, base = _model_dir(tmp_path, weights=False)
        with pytest.raises(fin.FinalizeError, match="no \\*.safetensors"):
            fin.finalize(model, base)

    def test_unknown_base_dtype_refused(self, tmp_path):
        model, base = _model_dir(tmp_path, base_cfg={"torch_dtype": "int8"})
        with pytest.raises(fin.FinalizeError, match="int8"):
            fin.finalize(model, base)

    def test_main_reports_error(self, tmp_path, capsys):
        model, base = _model_dir(
            tmp_path, cfg={"rope_theta": 1, "rope_parameters": {"rope_theta": 5}}
        )
        (base / "config.json").write_text("{}")
        assert fin.main(["--model-dir", str(model), "--base-model", str(base)]) == 1
        assert "openinstruct-sft: ERROR finalize:" in capsys.readouterr().err


@pytest.fixture(scope="module")
def hf():
    """hf-export's module; it imports its resume gate from its own src/."""
    sys.path.insert(0, str(_HF_EXPORT_SRC))
    try:
        return _load("_hf_export_for_parity", _HF_EXPORT_SRC / "export_hf_model.py")
    finally:
        sys.path.remove(str(_HF_EXPORT_SRC))


@pytest.mark.skipif(not _HF_EXPORT_SRC.is_dir(), reason="hf-export source not present")
class TestParityWithHfExport:
    """The restated rules must give hf-export's results."""

    @pytest.mark.parametrize(
        "cfg",
        [
            _SAVED_CONFIG,
            {"rope_theta": 5, "rope_parameters": {"rope_theta": 5, "factor": 2.0}},
            {"use_cache": True, "a_parameters": {"x": 1, "flag": False}},
        ],
    )
    def test_model_config(self, hf, cfg):
        assert fin.normalise_model_config(cfg)[0] == hf.normalise_model_config(cfg)[0]

    def test_disagreement_refused_by_both(self, hf):
        cfg = {"rope_theta": 1, "rope_parameters": {"rope_theta": 5}}
        with pytest.raises(hf.ExportError):
            hf.normalise_model_config(cfg)
        with pytest.raises(fin.FinalizeError):
            fin.normalise_model_config(cfg)

    @pytest.mark.parametrize(
        "tok",
        [
            _SAVED_TOKENIZER_CONFIG,
            {"tokenizer_class": "TokenizersBackend", "local_files_only": True},
            {"padding_side": "right"},
        ],
    )
    def test_tokenizer_config(self, hf, tok):
        assert (
            fin.normalise_tokenizer_config(tok)[0]
            == hf.normalise_tokenizer_config(tok)[0]
        )

    def test_tokenizer_json(self, hf):
        raw = {"truncation": {"max_length": 466}, "padding": {"x": 1}, "model": {}}
        assert (
            fin.normalise_tokenizer_json(raw)[0] == hf.normalise_tokenizer_json(raw)[0]
        )

    def test_constants(self, hf):
        assert fin.STRIP_TOKENIZER_KEYS == hf.STRIP_TOKENIZER_KEYS
        assert fin.TOKENIZER_CLASS_REWRITES == hf.TOKENIZER_CLASS_REWRITES
        assert (
            fin.STRIP_TOKENIZER_JSON_RUNTIME_KEYS
            == hf.STRIP_TOKENIZER_JSON_RUNTIME_KEYS
        )
        assert fin.NESTED_PARAM_SUFFIX == hf.NESTED_PARAM_SUFFIX


class TestCastWeights:
    """Needs torch and safetensors: runs in the image."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        pytest.importorskip("torch")
        pytest.importorskip("safetensors")

    def test_float_tensors_cast_others_kept(self, tmp_path):
        import torch
        from safetensors.torch import load_file, save_file

        save_file(
            {"w": torch.ones(4, 4), "ids": torch.arange(3)},
            str(tmp_path / "model.safetensors"),
            metadata={"format": "pt"},
        )
        changes = fin.cast_weights(tmp_path, "bfloat16")
        got = load_file(str(tmp_path / "model.safetensors"))
        assert got["w"].dtype == torch.bfloat16 and got["ids"].dtype == torch.int64
        assert torch.equal(got["w"].float(), torch.ones(4, 4))
        assert changes == ["model.safetensors: float32/int64 -> bfloat16"]
        assert not list(tmp_path.glob("*.tmp"))

    def test_already_in_dtype_is_untouched(self, tmp_path):
        import torch
        from safetensors.torch import save_file

        path = tmp_path / "model.safetensors"
        save_file({"w": torch.ones(2, dtype=torch.bfloat16)}, str(path))
        before = path.stat().st_mtime_ns
        assert fin.cast_weights(tmp_path, "bfloat16") == []
        assert path.stat().st_mtime_ns == before

    def test_sharded_index_total_size(self, tmp_path):
        import torch
        from safetensors.torch import save_file

        save_file(
            {"a": torch.ones(8)}, str(tmp_path / "model-00001-of-00002.safetensors")
        )
        save_file(
            {"b": torch.ones(8)}, str(tmp_path / "model-00002-of-00002.safetensors")
        )
        index = tmp_path / "model.safetensors.index.json"
        index.write_text(json.dumps({"metadata": {"total_size": 64}, "weight_map": {}}))
        fin.cast_weights(tmp_path, "bfloat16")
        assert json.loads(index.read_text())["metadata"]["total_size"] == 32


class TestTiedLmHead:
    """Needs torch and safetensors: runs in the image."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        pytest.importorskip("torch")
        pytest.importorskip("safetensors")

    @staticmethod
    def _save(path, tensors):
        from safetensors.torch import save_file

        save_file(tensors, str(path), metadata={"format": "pt"})

    def test_identical_head_dropped(self, tmp_path):
        import torch
        from safetensors.torch import load_file

        e = torch.randn(10, 4)
        self._save(
            tmp_path / "model.safetensors",
            {
                "model.embed_tokens.weight": e,
                "lm_head.weight": e.clone(),
                "x": torch.ones(2),
            },
        )
        changes = fin.drop_tied_lm_head(tmp_path, {"tie_word_embeddings": True})
        assert sorted(load_file(str(tmp_path / "model.safetensors"))) == [
            "model.embed_tokens.weight",
            "x",
        ]
        assert changes == [
            "weights: dropped lm_head.weight (bit-identical to model.embed_tokens.weight; tie_word_embeddings is true)"
        ]
        assert not list(tmp_path.glob("*.tmp"))

    def test_differing_head_refused(self, tmp_path):
        import torch

        e = torch.randn(10, 4)
        path = tmp_path / "model.safetensors"
        self._save(path, {"model.embed_tokens.weight": e, "lm_head.weight": e + 1})
        before = path.read_bytes()
        with pytest.raises(
            fin.FinalizeError, match="differs from model.embed_tokens.weight"
        ):
            fin.drop_tied_lm_head(tmp_path, {"tie_word_embeddings": True})
        assert path.read_bytes() == before

    @pytest.mark.parametrize("cfg", [{"tie_word_embeddings": False}, {}])
    def test_untied_or_unstated_left_alone(self, tmp_path, cfg):
        import torch

        e = torch.randn(10, 4)
        path = tmp_path / "model.safetensors"
        self._save(path, {"model.embed_tokens.weight": e, "lm_head.weight": e + 1})
        before = path.read_bytes()
        assert fin.drop_tied_lm_head(tmp_path, cfg) == []
        assert path.read_bytes() == before

    def test_no_matching_embedding_reported(self, tmp_path):
        import torch

        self._save(
            tmp_path / "model.safetensors",
            {
                "model.embed_tokens.weight": torch.ones(3, 4),
                "lm_head.weight": torch.ones(10, 4),
            },
        )
        (changes,) = fin.drop_tied_lm_head(tmp_path, {"tie_word_embeddings": True})
        assert (
            changes.startswith("weights: kept lm_head.weight")
            and "0 input embeddings" in changes
        )

    def test_sharded_head_in_its_own_shard(self, tmp_path):
        import torch

        e = torch.randn(10, 4)
        self._save(
            tmp_path / "model-00001-of-00002.safetensors",
            {"model.embed_tokens.weight": e, "a": torch.ones(8)},
        )
        self._save(
            tmp_path / "model-00002-of-00002.safetensors", {"lm_head.weight": e.clone()}
        )
        index = tmp_path / "model.safetensors.index.json"
        index.write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 0},
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                        "a": "model-00001-of-00002.safetensors",
                        "lm_head.weight": "model-00002-of-00002.safetensors",
                    },
                }
            )
        )
        fin.drop_tied_lm_head(tmp_path, {"tie_word_embeddings": True})
        assert not (tmp_path / "model-00002-of-00002.safetensors").exists()
        data = json.loads(index.read_text())
        assert data["weight_map"] == {
            "a": "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        }
        assert data["metadata"]["total_size"] == (40 + 8) * 4

    def test_finalize_drops_then_casts(self, tmp_path):
        import torch
        from safetensors.torch import load_file

        model, base = _model_dir(tmp_path, weights=False)
        e = torch.randn(10, 4)
        self._save(
            model / "model.safetensors",
            {"model.embed_tokens.weight": e, "lm_head.weight": e.clone()},
        )
        changes = fin.finalize(model, base)
        got = load_file(str(model / "model.safetensors"))
        assert list(got) == ["model.embed_tokens.weight"]
        assert got["model.embed_tokens.weight"].dtype == torch.bfloat16
        assert changes[0].startswith("weights: dropped lm_head.weight")

# SPDX-License-Identifier: Apache-2.0

"""The build-time patches that give upstream finetune.py what the IBM fork offered.

``patches/finetune_tokenized_data.py`` (--tokenized_data),
``patches/finetune_reduce_loss.py`` (--reduce_loss mean|sum) and
``patches/chat_template_file.py`` (--chat_template_name naming a file). Each
stand-in below keeps the pinned upstream lines a patch targets (open-instruct
26de9960) inside just enough code to run them; torch and datasets are faked, so
these pin the patched control flow. test_finetune_flags_in_image.py checks the
fields in the image's real finetune.py.
"""

import dataclasses
import importlib.util
import pathlib
import types

import pytest

_PATCHES = pathlib.Path(__file__).resolve().parents[1] / "patches"


def _load(name):
    """Import patches/<name>.py by path (it is not a package module)."""
    spec = importlib.util.spec_from_file_location(name, _PATCHES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _exec(path: pathlib.Path, **namespace) -> dict:
    """Run a patched stand-in and return its globals."""
    ns = dict(namespace)
    exec(compile(path.read_text(), str(path), "exec"), ns)  # noqa: S102 - test stand-in
    return ns


# --- --tokenized_data ------------------------------------------------------------

_TOK = _load("finetune_tokenized_data")

_TOK_UPSTREAM = (
    """from dataclasses import dataclass, field


@dataclass
class FlatArguments:
    dataset_target_columns: list = field(default_factory=lambda: ["input_ids", "attention_mask", "labels"])
    packing: bool = field(
        default=False,
    )


def load(args, datasets, get_cached_dataset_tulu, tc=None, transform_fn_args=None):
    if True:
"""
    + _TOK.LOAD_OLD
    + """    return train_dataset
"""
)


class _FakeDataset:
    def __init__(self, columns):
        self.column_names = list(columns)

    def select_columns(self, columns):
        return _FakeDataset(columns)


class _FakeDatasetDict(dict):
    pass


def _fake_datasets(loaded):
    calls = []

    def load_from_disk(path, keep_in_memory=False):
        calls.append((path, keep_in_memory))
        return loaded

    return (
        types.SimpleNamespace(
            load_from_disk=load_from_disk, DatasetDict=_FakeDatasetDict
        ),
        calls,
    )


def _tok_module(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(_TOK_UPSTREAM)
    _TOK.patch(f)
    return _exec(f)


def _args(ns, **over):
    args = ns["FlatArguments"]()
    for k, v in over.items():
        setattr(args, k, v)
    return args


def _mixer_unused(**_kw):
    raise AssertionError("the dataset mixer must not run with --tokenized_data")


def test_tokenized_data_field_defaults_to_none(tmp_path):
    ns = _tok_module(tmp_path)
    fields = {f.name: f for f in dataclasses.fields(ns["FlatArguments"])}
    assert fields["tokenized_data"].default is None


def test_tokenized_data_loads_from_disk_and_keeps_target_columns(tmp_path):
    ns = _tok_module(tmp_path)
    fake, calls = _fake_datasets(
        _FakeDataset(["input_ids", "attention_mask", "labels", "dataset_source"])
    )
    out = ns["load"](_args(ns, tokenized_data="/tok"), fake, _mixer_unused)
    # Memory-mapped: no keep_in_memory, so the ranks share the page cache.
    assert calls == [("/tok", False)]
    assert out.column_names == ["input_ids", "attention_mask", "labels"]


def test_tokenized_dataset_dict_uses_its_train_split(tmp_path):
    ns = _tok_module(tmp_path)
    fake, _ = _fake_datasets(
        _FakeDatasetDict(train=_FakeDataset(["input_ids", "attention_mask", "labels"]))
    )
    out = ns["load"](_args(ns, tokenized_data="/tok"), fake, _mixer_unused)
    assert out.column_names == ["input_ids", "attention_mask", "labels"]


def test_tokenized_dataset_dict_without_train_refused(tmp_path):
    ns = _tok_module(tmp_path)
    fake, _ = _fake_datasets(_FakeDatasetDict(test=_FakeDataset([])))
    with pytest.raises(ValueError, match="without a 'train' split"):
        ns["load"](_args(ns, tokenized_data="/tok"), fake, _mixer_unused)


def test_tokenized_data_missing_column_refused(tmp_path):
    ns = _tok_module(tmp_path)
    fake, _ = _fake_datasets(_FakeDataset(["input_ids", "attention_mask"]))
    with pytest.raises(ValueError, match=r"lacks column\(s\) \['labels'\]"):
        ns["load"](_args(ns, tokenized_data="/tok"), fake, _mixer_unused)


def test_without_tokenized_data_the_mixer_runs(tmp_path):
    ns = _tok_module(tmp_path)
    fake, calls = _fake_datasets(None)
    seen = {}

    def mixer(**kw):
        seen.update(kw)
        return "mixed"

    args = _args(
        ns,
        dataset_mixer_list=["ds", "1.0"],
        dataset_mixer_list_splits=["train"],
        dataset_transform_fn=[],
        dataset_cache_mode="local",
        dataset_config_hash=None,
        hf_entity=None,
        dataset_local_cache_dir="/c",
        dataset_skip_cache=False,
    )
    assert ns["load"](args, fake, mixer) == "mixed"
    assert calls == []
    assert seen["dataset_mixer_list"] == ["ds", "1.0"]


# --- --reduce_loss ---------------------------------------------------------------

_RL = _load("finetune_reduce_loss")

_RL_UPSTREAM = (
    """from dataclasses import dataclass, field


@dataclass
class FlatArguments:
    dataset_name: str = None
    dataset_mixer: dict = None
    dataset_mixer_list: list = field(default_factory=lambda: ["a", "1.0"])
    sequence_parallel_size: int = 1
    use_liger_kernel: bool = False
    packing: bool = field(
        default=False,
    )

"""
    + _RL.CHECK_OLD
    + """            raise ValueError("Need either a dataset name, dataset mixer, or dataset mixer list.")


def step(args, model, batch, torch):
    if True:
        if True:
            if True:
                outputs = model(**batch, use_cache=False)

"""
    + _RL.LOSS_OLD
    + """                return loss
"""
)


def _rl_module(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(_RL_UPSTREAM)
    _RL.patch(f)
    return _exec(f)


def test_reduce_loss_defaults_to_mean(tmp_path):
    ns = _rl_module(tmp_path)
    assert ns["FlatArguments"]().reduce_loss == "mean"


def test_bad_reduce_loss_refused(tmp_path):
    ns = _rl_module(tmp_path)
    with pytest.raises(ValueError, match="must be 'mean' or 'sum'"):
        ns["FlatArguments"](reduce_loss="max")


def test_sum_with_sequence_parallel_refused(tmp_path):
    ns = _rl_module(tmp_path)
    with pytest.raises(ValueError, match="sequence_parallel_size"):
        ns["FlatArguments"](reduce_loss="sum", sequence_parallel_size=2)


def test_sum_with_liger_kernel_refused(tmp_path):
    ns = _rl_module(tmp_path)
    with pytest.raises(ValueError, match="use_liger_kernel"):
        ns["FlatArguments"](reduce_loss="sum", use_liger_kernel=True)


def test_mean_with_liger_kernel_passes(tmp_path):
    ns = _rl_module(tmp_path)
    assert ns["FlatArguments"](use_liger_kernel=True).use_liger_kernel


def test_upstream_checks_still_run(tmp_path):
    ns = _rl_module(tmp_path)
    with pytest.raises(ValueError, match="Need either a dataset name"):
        ns["FlatArguments"](dataset_mixer_list=None)


def test_mean_keeps_the_model_loss(tmp_path):
    ns = _rl_module(tmp_path)
    model = lambda **_kw: types.SimpleNamespace(loss="model-loss")  # noqa: E731
    args = ns["FlatArguments"]()
    assert ns["step"](args, model, {"input_ids": 1}, torch=None) == "model-loss"


def test_sum_is_the_token_sum_of_the_cross_entropy(tmp_path):
    torch = pytest.importorskip("torch")
    ns = _rl_module(tmp_path)
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.tensor([[-100, 1, 2, 3, -100], [-100, -100, 4, 5, 6]])
    model = lambda **_kw: types.SimpleNamespace(loss=None, logits=logits)  # noqa: E731
    args = ns["FlatArguments"](reduce_loss="sum")
    got = ns["step"](args, model, {"labels": labels}, torch=torch)
    want = sum(
        torch.nn.functional.cross_entropy(
            logits[b, t - 1], labels[b, t], reduction="sum"
        )
        for b in range(2)
        for t in range(1, 5)
        if labels[b, t] != -100
    )
    assert torch.allclose(got, want)


# --- --chat_template_name <file> -------------------------------------------------

_CT = _load("chat_template_file")

_CT_UPSTREAM = """import os
from functools import cached_property

CHAT_TEMPLATES = {"tulu": "TULU"}
GET_TOKENIZER_FN = {"v2_2": lambda tc: CHAT_TEMPLATES.get(tc.chat_template_name, "OWN")}


class TokenizerConfig:
    def __init__(self, chat_template_name=None):
        self.chat_template_name = chat_template_name
        self.get_tokenizer_fn = "v2_2"

    @cached_property
    def tokenizer(self):
""" + _CT.OLD


def _ct_module(tmp_path):
    f = tmp_path / "dataset_transformation.py"
    f.write_text(_CT_UPSTREAM)
    _CT.patch(f)
    return _exec(f)


def test_a_template_file_is_used(tmp_path):
    ns = _ct_module(tmp_path)
    tmpl = tmp_path / "granite.jinja"
    tmpl.write_text("{% for m in messages %}{{ m }}{% endfor %}")
    tc = ns["TokenizerConfig"](str(tmpl))
    assert tc.tokenizer == "{% for m in messages %}{{ m }}{% endfor %}"
    assert ns["CHAT_TEMPLATES"][str(tmpl)] == tmpl.read_text()


def test_a_builtin_name_still_wins(tmp_path):
    ns = _ct_module(tmp_path)
    (tmp_path / "tulu").write_text("FILE")
    assert ns["TokenizerConfig"]("tulu").tokenizer == "TULU"


@pytest.mark.parametrize("name", [None, "/no/such/file.jinja"])
def test_otherwise_upstream_behaviour(tmp_path, name):
    ns = _ct_module(tmp_path)
    assert ns["TokenizerConfig"](name).tokenizer == "OWN"


# --- all three: fail loudly, never twice -----------------------------------------

_ALL = [
    (_TOK, _TOK_UPSTREAM, "finetune.py"),
    (_RL, _RL_UPSTREAM, "finetune.py"),
    (_CT, _CT_UPSTREAM, "dataset_transformation.py"),
]


@pytest.mark.parametrize("mod,upstream,name", _ALL)
def test_patch_fails_loudly_when_upstream_changes(tmp_path, mod, upstream, name):
    f = tmp_path / name
    f.write_text(upstream.replace("    ", "  "))
    with pytest.raises(SystemExit):
        mod.patch(f)
    assert f.read_text() == upstream.replace("    ", "  ")


@pytest.mark.parametrize("mod,upstream,name", _ALL)
def test_patch_is_not_applied_twice(tmp_path, mod, upstream, name):
    f = tmp_path / name
    f.write_text(upstream)
    mod.patch(f)
    once = f.read_text()
    with pytest.raises(SystemExit):
        mod.patch(f)
    assert f.read_text() == once

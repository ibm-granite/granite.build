# SPDX-License-Identifier: Apache-2.0

"""Fix 1 + Fix 2 tests for the thinking probe (PR #995 review blockers).

Fix 1: thinking=off can fail open when the combined off-side kwargs still
open a thought (each switch quiet alone, together loud; or enable_thinking=False
still opens). The probe now renders once with the combined off kwargs.

Fix 2: any probe error now stops a chat run at startup. A tokenizer load
failure (from_pretrained), an hf_offline cache miss, or a --chat-template
passed to vLLM must not stop the run but warn and fall back to
enable_thinking. A template that loads but has no usable chat template still
refuses.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
from granite_evals.benchmarks import generic
from granite_evals.registry import RunConfig


def _task(output_type="generate_until", name="gsm8k"):
    return SimpleNamespace(
        task_name=name,
        OUTPUT_TYPE=output_type,
        config=SimpleNamespace(
            metric_list=[{"metric": "exact_match", "aggregation": "mean"}],
            filter_list=[{"name": "strict-match"}],
            generation_kwargs={},
        ),
        set_config=lambda key, value, update=False: None,
    )


def _config(tmp_path, **options):
    return RunConfig(model="m", output_dir=tmp_path, options={"tasks": "gsm8k", **options})


REAL_PROBE = generic.chat_template_thinking


@pytest.fixture(autouse=True)
def _fake_harness(monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _task()}, {}))


# --- Fix 1: combined off-side render ---------------------------------------


class _OffStillThinksTokenizer:
    """Default quiet, enable_thinking=False still opens <think>."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        base = "<|user|>q<|assistant|>"
        # default (no kw) quiet
        if "enable_thinking" in kw:
            if kw["enable_thinking"] is False:
                base += generic.THINK_START
            # True -> quiet (no think)
        else:
            # default quiet
            pass
        return base

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2}


class _TwoSwitchesReopenTokenizer:
    """Default quiet, each switch off quiet alone, both off together reopen."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        base = "<|user|>q<|assistant|>"
        has_e = "enable_thinking" in kw
        has_t = "thinking" in kw
        if has_e and has_t:
            if kw["enable_thinking"] is False and kw["thinking"] is False:
                base += generic.THINK_START
            elif kw["enable_thinking"] is True or kw["thinking"] is True:
                base += generic.THINK_START
            # both off -> quiet otherwise? we want both False -> loud, so above
            # both True -> loud too? Actually on should be loud, off quiet alone.
            # For this fake, on=True should be loud, off=False quiet alone.
            # So in two-kw case, both False is the combined off loud case.
            # both True also loud (on side)
            # one True one False? That won't be used in probe (probe sets only one kw at a time), but combined off is both False.
            pass
        else:
            if kw.get("enable_thinking") is True:
                base += generic.THINK_START
            if kw.get("thinking") is True:
                base += generic.THINK_START
            # off False -> quiet (no think), default quiet
        return base

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2}


class _Granite4Tokenizer:
    """Normal Granite 4.x template: default thinks, enable_thinking=False quiet."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        base = "<|user|>q<|assistant|>"
        if kw.get("enable_thinking", True):
            base += generic.THINK_START
        return base

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2}


def _with_fake_tokenizer(monkeypatch, tok):
    fake = ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code=True):
            return tok

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)


def test_off_still_opens_think_is_refused(tmp_path, monkeypatch):
    _with_fake_tokenizer(monkeypatch, _OffStillThinksTokenizer())
    probe = REAL_PROBE("m")
    # default quiet, off loud -> combined off loud -> always_thinks True
    assert probe["always_thinks"] is True
    assert "enable_thinking" in probe["switches"]
    # off value is False, but combined render still thinks -> thinking=off refused
    with pytest.raises(SystemExit, match="always thinks"):
        generic.LMEval(_config(tmp_path))
    # helper is used: thinking_kwargs for off would be {"enable_thinking": False}
    # but probe's combined off still thinks, so refused before that matters
    # verify helper directly
    assert generic._off_kwargs(probe["switches"]) == {"enable_thinking": False}


def test_two_switches_each_quiet_alone_together_reopen(tmp_path, monkeypatch):
    _with_fake_tokenizer(monkeypatch, _TwoSwitchesReopenTokenizer())
    probe = REAL_PROBE("m")
    assert set(probe["switches"]) == {"enable_thinking", "thinking"}
    # each switch off quiet alone, but combined off (both False) loud
    assert probe["always_thinks"] is True
    with pytest.raises(SystemExit, match="always thinks"):
        generic.LMEval(_config(tmp_path))
    # off kwargs are both False, and combined render is what check_thinking uses
    assert generic._off_kwargs(probe["switches"]) == {"enable_thinking": False, "thinking": False}


def test_normal_qwen3_granite_style_runs_with_off(tmp_path, monkeypatch, capsys):
    _with_fake_tokenizer(monkeypatch, _Granite4Tokenizer())
    probe = REAL_PROBE("m")
    assert probe["always_thinks"] is False
    bench = generic.LMEval(_config(tmp_path))
    assert bench.thinking_kwargs() == {"enable_thinking": False}
    assert "pass thinking=on to use it" in capsys.readouterr().out
    # thinking=on should set True, not be refused (no text stops)
    bench_on = generic.LMEval(_config(tmp_path, thinking="on"))
    assert bench_on.thinking_kwargs() == {"enable_thinking": True}


# --- Fix 2: load failure vs template error, vLLM --chat-template ------------


def test_from_pretrained_raising_falls_back(tmp_path, monkeypatch, capsys):
    fake = ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code=True):
            raise OSError("hub 429")

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)

    # thinking=off -> fallback to enable_thinking False, no SystemExit
    bench_off = generic.LMEval(_config(tmp_path))
    out = capsys.readouterr().out
    assert "could not load" in out
    assert bench_off.thinking_kwargs() == {"enable_thinking": False}
    assert bench_off.thinking_switch["load_error"] is not None

    # thinking=on -> fallback to True, still checks text stops
    bench_on = generic.LMEval(_config(tmp_path, thinking="on"))
    assert bench_on.thinking_kwargs() == {"enable_thinking": True}
    assert "enable_thinking=true" in capsys.readouterr().out.lower() or "enable_thinking=True" in capsys.readouterr().out or "enable_thinking" in capsys.readouterr().out


def test_tokenizer_loads_but_has_no_chat_template_refused(tmp_path, monkeypatch):
    class _NoTemplateTokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            raise ValueError("No chat template is set")

        def get_vocab(self):
            return {}

    _with_fake_tokenizer(monkeypatch, _NoTemplateTokenizer())
    with pytest.raises(SystemExit, match="could not be read"):
        generic.LMEval(_config(tmp_path))


def test_vllm_chat_template_skips_probe(tmp_path, monkeypatch, capsys):
    # from_pretrained should not be called when vLLM arg present
    called = []

    fake = ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code=True):
            called.append(model)
            return _Granite4Tokenizer()

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)

    # form 1: --vllm-arg=--chat-template=x.jinja
    monkeypatch.setattr(sys, "argv", ["prog", "--vllm-arg=--chat-template=x.jinja"])
    bench = generic.LMEval(_config(tmp_path))
    assert called == []
    assert bench.thinking_kwargs() == {"enable_thinking": False}
    assert "vLLM's --chat-template" in capsys.readouterr().out

    # form 2: --vllm-arg --chat-template=x.jinja (separate tokens)
    called.clear()
    monkeypatch.setattr(sys, "argv", ["prog", "--vllm-arg", "--chat-template=x.jinja"])
    bench2 = generic.LMEval(_config(tmp_path, thinking="on"))
    assert called == []
    assert bench2.thinking_kwargs() == {"enable_thinking": True}
    assert "vLLM's --chat-template" in capsys.readouterr().out

    # form 3: --vllm-arg=--chat-template (without =file) plus next arg is file path
    called.clear()
    monkeypatch.setattr(sys, "argv", ["prog", "--vllm-arg=--chat-template", "--vllm-arg=x.jinja"])
    bench3 = generic.LMEval(_config(tmp_path))
    assert called == []
    assert bench3.thinking_kwargs() == {"enable_thinking": False}

    # form 4: --vllm-arg --chat-template (separate, no =)
    called.clear()
    monkeypatch.setattr(sys, "argv", ["prog", "--vllm-arg", "--chat-template", "--vllm-arg", "x.jinja"])
    bench4 = generic.LMEval(_config(tmp_path))
    assert called == []
    assert bench4.thinking_kwargs() == {"enable_thinking": False}


def test_off_kwargs_helper_used_by_both():
    switches = {
        "enable_thinking": {"default": "on", "on": True, "off": False},
        "reasoning_effort": {"default": "high", "on": "high", "off": None},
        "thinking": {"default": "off", "on": True, "off": False},
    }
    assert generic._off_kwargs(switches) == {"enable_thinking": False, "thinking": False}
    # reasoning_effort off None is omitted, as is empty case
    assert generic._off_kwargs({}) == {}


def test_thinking_on_text_stop_still_applies_in_fallback(tmp_path, monkeypatch):
    # load failure fallback but with a chat task that stops on text -> still refused
    fake = ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code=True):
            raise OSError("transient 5xx")

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    # make task have a text stop
    gsm8k = _task()
    gsm8k.config.generation_kwargs = {"until": ["Question:", "</s>"]}
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": gsm8k}, {}))
    with pytest.raises(SystemExit, match="stops on"):
        generic.LMEval(_config(tmp_path, thinking="on"))

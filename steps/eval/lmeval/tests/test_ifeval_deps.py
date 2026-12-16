# SPDX-License-Identifier: Apache-2.0
"""lm-eval's ifeval task in the lmeval environment: its instruction checkers import
langdetect and immutabledict (lmeval/ifeval-requirements.txt, installed beside the
lock) and nltk (from the lock), and download NLTK's punkt_tab at import unless nltk
finds it (the image bakes it, lmeval/extras.sh)."""

import importlib
import os
import sys
from pathlib import Path

import pytest

IMAGE_NLTK_DATA = Path("/usr/local/share/nltk_data")  # lmeval/extras.sh
# The family directory: ifeval.in and its compiled file sit one up from the tests
# (in the repo and in make test-src; the image does not carry them).
FAMILY = Path(__file__).resolve().parent.parent


def _pins(path):
    return sorted(line.split()[0] for line in path.read_text().splitlines()
                  if line and not line[0].isspace() and not line.startswith("#"))


def test_ifeval_requirements_are_compiled_from_ifeval_in():
    src, compiled = FAMILY / "ifeval.in", FAMILY / "ifeval-requirements.txt"
    if not (src.exists() and compiled.exists()):
        pytest.skip("ifeval.in is not beside the tests (the image)")
    assert _pins(compiled) == _pins(src) == ["immutabledict==4.3.1", "langdetect==1.0.9"]
    assert compiled.read_text().count("--hash=sha256:") >= 2


def _import_ifeval(monkeypatch):
    """Import ifeval's instruction registry afresh, recording any nltk.download()."""
    nltk = pytest.importorskip("nltk")
    downloads = []
    monkeypatch.setattr(nltk, "download", lambda *a, **k: downloads.append(a) or True)
    for name in [m for m in sys.modules if m.startswith("lm_eval.tasks.ifeval")]:
        monkeypatch.delitem(sys.modules, name)
    registry = importlib.import_module("lm_eval.tasks.ifeval.instructions_registry")
    return registry, downloads


def test_ifeval_dependencies_import(monkeypatch):
    pytest.importorskip("lm_eval")
    for mod in ("langdetect", "immutabledict", "nltk"):
        importlib.import_module(mod)
    registry, _ = _import_ifeval(monkeypatch)
    assert registry.INSTRUCTION_DICT


@pytest.mark.skipif(not os.environ.get("GRANITE_EVALS_VLLM"), reason="only inside an eval image")
def test_image_carries_punkt_tab_so_ifeval_downloads_nothing(monkeypatch):
    pytest.importorskip("lm_eval")
    import nltk

    found = Path(nltk.data.find("tokenizers/punkt_tab"))
    assert IMAGE_NLTK_DATA in found.parents
    _, downloads = _import_ifeval(monkeypatch)
    assert downloads == []
    assert nltk.sent_tokenize("One sentence. Another one.") == ["One sentence.", "Another one."]

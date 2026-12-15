# SPDX-License-Identifier: Apache-2.0
"""lm-eval's ifeval task in the lmeval environment: its instruction checkers import
langdetect, immutabledict and nltk (pinned in the `lmeval` extra), and download NLTK's
punkt_tab at import unless nltk finds it (the image bakes it, lmeval/extras.sh)."""

import importlib
import os
import sys
from pathlib import Path

import pytest

IMAGE_NLTK_DATA = Path("/usr/local/share/nltk_data")  # lmeval/extras.sh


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

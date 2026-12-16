# SPDX-License-Identifier: Apache-2.0

"""recipes/granite4-350m/eval-catalog.yaml names only what the eval steps run.

Each entry is checked against the tree, statically (nothing imported or run):

- its ``step_uri`` is a framework eval step (``steps/eval/<family>/skypilot``);
- its ``benchmark`` is registered where that family's image finds it (an
  ``id = "<benchmark>"`` in the shared core or the family's own sources);
- its ``options`` are ``key=value`` words, none of them a step config key: an
  unknown ``--option`` is not checked by the bridges, so a step key such as
  ``dataset=`` there is silently dropped. Step keys go in the entry's own
  fields (``dataset`` / ``dataset_revision``), which the step must accept;
- a ``verify`` entry says what is unchecked (``todo``), a ``ready`` one has none;
- the sets name catalogued evals; an ``opt_in`` eval is only in ``opt-in-*``
  sets, and ``full-eval`` names every other eval.
"""

import re
from functools import lru_cache
from pathlib import Path

import pytest
import yaml
from libgbtest.site_template import REPO_ROOT

CATALOG = REPO_ROOT / "recipes" / "granite4-350m" / "eval-catalog.yaml"
EVAL_STEPS = REPO_ROOT / "steps" / "eval"
CORE_BENCHMARKS = EVAL_STEPS / "src" / "core" / "granite_evals" / "benchmarks"
CATEGORIES = {"code", "general", "math", "safety", "multilingual", "bfcl"}
# The catalog entry fields that are step config keys, passed as such.
STEP_CONFIG_FIELDS = ("dataset", "dataset_revision")
# A bridge option that shares its name with a step config key: the generic
# nemoskills bridge's benchmark=<ns dataset> (the step's benchmark is the bridge).
SHARED_OPTION_NAMES = {("nemoskills", "benchmark")}
_STEP_URI = re.compile(r"^space://steps/eval/(?P<family>[a-z0-9_-]+)$")


def _catalog() -> dict:
    return yaml.safe_load(CATALOG.read_text())


EVALS = _catalog()["evals"]


@lru_cache(maxsize=None)
def _step_config_keys(family: str) -> frozenset:
    template = EVAL_STEPS / family / "skypilot" / "step-template.yaml"
    return frozenset(yaml.safe_load(template.read_text())["config"])


@lru_cache(maxsize=None)
def _registered(family: str) -> frozenset:
    sources = [
        *CORE_BENCHMARKS.rglob("*.py"),
        *(EVAL_STEPS / family / "src").glob("*.py"),
    ]
    ids = set()
    for path in sources:
        ids.update(re.findall(r'^\s+id = "([^"]+)"', path.read_text(), flags=re.M))
    return frozenset(ids)


def _family(entry: dict) -> str:
    match = _STEP_URI.match(entry["step_uri"])
    assert match, f"{entry['step_uri']} is not a space://steps/eval/<family> step"
    family = match["family"]
    assert (EVAL_STEPS / family / "skypilot" / "step-template.yaml").is_file(), family
    return family


@pytest.mark.parametrize("name", sorted(EVALS))
def test_entry_names_a_step_and_a_benchmark_it_runs(name):
    entry = EVALS[name]
    assert entry["category"] in CATEGORIES
    family = _family(entry)
    if family == "unitxt":
        assert "unitxt_config" in entry and "benchmark" not in entry
        return
    assert entry["benchmark"] in _registered(
        family
    ), f"{name}: benchmark {entry['benchmark']!r} is not registered for the {family} family"


@pytest.mark.parametrize("name", sorted(EVALS))
def test_options_carry_no_step_config_key(name):
    entry = EVALS[name]
    family = _family(entry)
    if family == "unitxt":
        return
    keys = _step_config_keys(family)
    words = str(entry.get("options") or "").split()
    for word in words:
        key, sep, _ = word.partition("=")
        assert sep, f"{name}: option {word!r} is not key=value"
        assert key not in keys or (family, key) in SHARED_OPTION_NAMES, (
            f"{name}: {key}= is a step config key of {family}, not a benchmark option; "
            "give it as the entry's own field"
        )
    for field in STEP_CONFIG_FIELDS:
        if field in entry:
            assert field in keys, f"{name}: the {family} step has no {field} config"


@pytest.mark.parametrize("name", sorted(EVALS))
def test_status_and_todo_agree(name):
    entry = EVALS[name]
    assert entry["status"] in ("ready", "verify")
    if entry["status"] == "verify":
        assert str(entry.get("todo") or "").strip(), f"{name}: verify without a todo"
    else:
        assert "todo" not in entry, f"{name}: ready, but still has a todo"


def test_sets_name_catalogued_evals_and_full_eval_is_all_of_them():
    sets = _catalog()["sets"]
    for set_name, members in sets.items():
        unknown = sorted(set(members) - set(EVALS))
        assert not unknown, f"set {set_name} names unknown evals {unknown}"
        assert len(members) == len(set(members)), f"set {set_name} repeats an eval"
    opt_in = {name for name, entry in EVALS.items() if entry.get("opt_in")}
    for set_name, members in sets.items():
        if not set_name.startswith("opt-in-"):
            assert not opt_in & set(members), f"set {set_name} includes opt_in evals"
    assert opt_in <= {
        m for s, ms in sets.items() if s.startswith("opt-in-") for m in ms
    }
    assert sorted(sets["full-eval"]) == sorted(set(EVALS) - opt_in)


def test_the_checks_catch_a_step_key_inside_options(monkeypatch):
    """The class of error this file exists for: the pin as an --option."""
    bad = dict(EVALS["olmes-bigcodebench"])
    bad["options"] = bad["options"] + " dataset=bigcode/bigcodebench"
    monkeypatch.setitem(EVALS, "olmes-bigcodebench", bad)
    with pytest.raises(AssertionError, match="dataset= is a step config key"):
        test_options_carry_no_step_config_key("olmes-bigcodebench")


def test_the_registry_scan_sees_core_and_family_benchmarks():
    assert {"mmlu-pro", "gpqa"} <= _registered("nemoskills")  # core
    assert "olmes" in _registered("olmes") and "olmes" not in _registered("lmeval")
    assert Path(CATALOG).is_file()

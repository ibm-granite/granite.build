# SPDX-License-Identifier: Apache-2.0

"""The set the eval base images install is every family's set -- on the
platform the images run -- and the GPU base's vLLM env agrees with the stack it
is taken from.

steps/eval/images/base/{gpu,cpu} (image-base-gpu / image-base-cpu in
steps/eval/Makefile) carry what every family image installs anyway, so a
family rebuild stops reinstalling it. Both carry the harness venv with the
src/core dependencies; the GPU base's also carries the core's `torch-stack`
extra, at the vLLM venv's versions. The GPU base also carries vLLM in a
virtualenv of its own (/opt/vllm/.venv, resolved from images/base/vllm's
lock), because vLLM >= 0.32 cannot share an environment with the harnesses
(it requires mcp>=2.2.0 and filelock>=3.20.3; nemo-skills 0.7.0 requires
mcp<2.0 and bfcl-eval pins filelock==3.20.0).

A family image may only ADD to its base (its sync runs with --inexact, never
removing a base package, because replacing or deleting a base file leaves
overlay whiteouts SLURM's image import cannot apply), so it finds the shared
set already installed only if its resolution agrees with the base's on it.
These tests re-derive both sides from the locks (uv export --frozen, offline,
on a temp copy of each lock pair) and compare them as sets of (name, version)
pairs, after evaluating every marker for the platform the images run on:
linux/amd64 (the Makefile builds --platform linux/amd64) under the
python:3.12-slim-bookworm interpreter. uv export resolves each fork for every
platform and Python at once, so a line-by-line comparison would be wrong twice
over: a marker-split package appears at several versions, and a family that
replaces a package on the image's platform can still carry the base's version
on another platform's marker branch.
"""

import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from functools import lru_cache
from pathlib import Path

import pytest
from packaging.markers import Marker, default_environment
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[3]
_EVAL = REPO_ROOT / "steps" / "eval"
_MAKEFILE = _EVAL / "Makefile"
_CORE = _EVAL / "src" / "core"
_VLLM = _EVAL / "images" / "base" / "vllm"
_DISTILL = REPO_ROOT / "steps" / "train" / "distill" / "images" / "gpu"
_GPU_DOCKERFILE = _EVAL / "images" / "base" / "gpu" / "Dockerfile"

pytestmark = pytest.mark.skipif(
    shutil.which("uv") is None,
    reason="uv is not on PATH: this test resolves the eval locks with it "
    "(CI installs a pinned uv for it; locally, https://docs.astral.sh/uv/)",
)


def _make_var(name):
    """A list variable from steps/eval/Makefile (FAMILIES, CPU_FAMILIES)."""
    m = re.search(rf"^{name} := (.*)$", _MAKEFILE.read_text(), re.MULTILINE)
    assert m, f"{name} is not defined in {_MAKEFILE}"
    return m.group(1).split()


GPU_FAMILIES = _make_var("FAMILIES")
CPU_FAMILIES = _make_var("CPU_FAMILIES")


@lru_cache(maxsize=None)
def _family_extras():
    """The extras the core's pyproject.toml defines, by name. A family without
    one (bfcl: its harnesses live in hash-locked side venvs, beside the job
    venv) installs only what its base already carries."""
    pyproject = tomllib.loads((_CORE / "pyproject.toml").read_text())
    return set(pyproject["project"]["optional-dependencies"])


# The environment every marker is evaluated for: the platform the images run
# on. default_environment() fills the variables no marker in these locks uses
# (platform_release and friends) from the host; the ones that matter are
# pinned to the image's.
_IMAGE_ENV = {
    **default_environment(),
    "implementation_name": "cpython",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "platform_system": "Linux",
    "python_full_version": "3.12.16",  # the images' Python (their Dockerfiles)
    "python_version": "3.12",
    "sys_platform": "linux",
    "extra": "",
}

# A requirements-txt line as uv export writes it: name==version, then an
# optional " ; <marker>".
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^;]+?)\s*(?:;\s*(.*))?$")


def _norm(name):
    """A package name as a set key: export lines and uv.lock TOML entries
    (``huggingface-hub``) and anything else compare equal."""
    return name.lower().replace("_", "-")


def _pins(text):
    """The (name, version) pairs of a uv export, for the image's platform
    only: lines whose marker is false there are dropped, so a marker-split
    package contributes the one pin the image would install. A name that
    survives at two versions after that would mean the evaluation is wrong
    (markers partition, they do not overlap), so it is refused instead of
    silently compared."""
    seen = {}
    for line in text.splitlines():
        m = _PIN.match(line)
        if not m:
            continue
        name, version, marker = _norm(m.group(1)), m.group(2).strip(), m.group(3)
        if marker and not Marker(marker).evaluate(_IMAGE_ENV):
            continue
        if seen.get(name, version) != version:
            raise AssertionError(
                f"{name} resolves at both {seen[name]} and {version} on the "
                "image's platform: the marker evaluation above is wrong"
            )
        seen[name] = version
    return frozenset(seen.items())


@lru_cache(maxsize=None)
def _export(pair, extras=()):
    """uv export --frozen of one lock pair (pyproject.toml + uv.lock, copied
    to a temp dir so nothing in the tree is touched), offline: --frozen reads
    the lock as-is, without resolving or fetching."""
    with tempfile.TemporaryDirectory(prefix="eval-base-set.") as d:
        for f in ("pyproject.toml", "uv.lock"):
            shutil.copy(pair / f, d)
        cmd = [
            "uv",
            "export",
            "--frozen",
            "--no-dev",
            "--no-hashes",
            "--no-annotate",
            "--no-header",
            "--no-emit-project",
            "--format",
            "requirements-txt",
        ]
        cmd += [a for e in extras for a in ("--extra", e)]
        r = subprocess.run(
            cmd,
            cwd=d,
            capture_output=True,
            text=True,
            env={**os.environ, "UV_OFFLINE": "1"},
        )
        assert r.returncode == 0, f"uv export {pair.name} {extras} failed:\n{r.stderr}"
        return frozenset(_pins(r.stdout))


def _resolve(*extras):
    """The pins src/core's lock resolves for these extras, on the image's
    platform: what a harness venv synced with `uv sync --no-dev --extra ...`
    installs. No extras is the CPU base's own set; `torch-stack` alone is the
    GPU base's (the harness venv never contains vLLM: it lives in its own
    env, /opt/vllm/.venv)."""
    return _export(_CORE, tuple(extras))


def _family_extra(family):
    """The extra a family image syncs into the harness venv, or None when it
    has none (bfcl, olmes: only what the base carries)."""
    return family if family in _family_extras() else None


def _family_pins(kind, family):
    """The pins a family image's harness venv resolves: the base's extras plus
    the family's own (a GPU family adds its extra to torch-stack, a CPU family
    to the bare core set)."""
    extras = [] if kind == "cpu" else ["torch-stack"]
    if (extra := _family_extra(family)) is not None:
        extras.append(extra)
    return _resolve(*extras)


def _base_pins(kind):
    """The pins a base image's harness venv resolves: the core set (CPU) or
    the core set plus the torch stack (GPU)."""
    return _resolve(*([] if kind == "cpu" else ["torch-stack"]))


@lru_cache(maxsize=None)
def _vllm_lock_pins():
    """The pins of the vLLM env's own lock (images/base/vllm). Parsed, not
    exported: that lock is single-environment (requires-python ==3.12.*,
    environments = linux/x86_64 only), so nothing in it is fork- or
    marker-split and every entry is what /opt/vllm/.venv installs."""
    lock = tomllib.loads((_VLLM / "uv.lock").read_text())
    return {_norm(p["name"]): p["version"] for p in lock["package"]}


# Every family whose resolution replaces a base package, computed from the
# locks (uv export, base vs base+family, markers evaluated for the image's
# platform), never guessed. No family is expected to replace one: the bfcl
# fork that pinned filelock lower left the shared lock with its extra (its
# harnesses run from side venvs now), so a measured entry here is news.
_REPLACES_BASE: dict[tuple[str, str], frozenset] = {}


def _replaced_base_pins(kind, family_pins):
    """The base pins a family's resolution would move: what the family's
    --inexact sync would replace in the base's layer."""
    return set(_base_pins(kind) - family_pins)


def test_the_base_sets_are_parsed():
    # A parse that matched nothing would make every comparison below pass
    # vacuously, so pin what the sets must always carry.
    core = _resolve()
    core_names = {n for n, _ in core}
    assert {"datasets", "httpx", "huggingface-hub", "pyyaml"} <= core_names
    assert 30 < len(core)
    # The torch stack joins the GPU base's harness venv, at the vLLM venv's
    # versions; the harness venv never contains vLLM itself.
    gpu_names = {n for n, _ in _resolve("torch-stack")}
    assert {"torch", "transformers", "tokenizers"} <= gpu_names
    assert "vllm" not in gpu_names
    vllm = _vllm_lock_pins()
    assert {"vllm", "torch", "transformers", "tokenizers", "triton"} <= set(vllm)
    assert 150 < len(vllm)


def test_every_family_has_an_extra_or_is_known_side_venv():
    # A family whose name stops matching an extra by typo would silently
    # compare the base's own set, so the two known shapes are pinned: bfcl
    # and olmes have no extra (their harnesses live in side venvs), every
    # other family has exactly the extra named after it.
    side_venv = ("bfcl", "olmes")
    for family in side_venv:
        assert _family_extra(family) is None, family
    for family in [*GPU_FAMILIES, *CPU_FAMILIES]:
        if family in side_venv:
            continue
        assert _family_extra(family) == family, family


@pytest.mark.parametrize("family", GPU_FAMILIES)
def test_gpu_base_set_resolves_in_every_family(family):
    # The GPU base's harness venv carries the core set plus the torch stack;
    # a family image adds its own extra on top of it, and may only add.
    allowed = _REPLACES_BASE.get(("gpu", family), frozenset())
    replaced = _replaced_base_pins("gpu", _family_pins("gpu", family))
    assert replaced <= allowed, (
        f"{family}'s resolution replaces the GPU base's {sorted(replaced - allowed)}: "
        "the base image and the family image would disagree on them"
    )


@pytest.mark.parametrize("family", CPU_FAMILIES)
def test_cpu_base_set_resolves_in_every_family(family):
    # The CPU base's harness venv carries the core set alone; a family image
    # adds its own extra on top of it, and may only add.
    allowed = _REPLACES_BASE.get(("cpu", family), frozenset())
    replaced = _replaced_base_pins("cpu", _family_pins("cpu", family))
    assert replaced <= allowed, (
        f"{family}'s resolution replaces the CPU base's {sorted(replaced - allowed)}: "
        "the base image and the family image would disagree on them"
    )


def test_the_allowance_table_lists_exactly_the_diff():
    # The table above must name what actually differs, no more: a re-lock that
    # introduces (or removes) a replacement fails here, so the allowance is
    # re-measured instead of silently rotting.
    for kind, families in (("cpu", CPU_FAMILIES), ("gpu", GPU_FAMILIES)):
        for family in families:
            allowed = _REPLACES_BASE.get((kind, family), frozenset())
            replaced = _replaced_base_pins(kind, _family_pins(kind, family))
            assert replaced == allowed, (
                f"the {kind} allowance for {family} is stale: the lock now "
                f"replaces {sorted(replaced)}, the table says {sorted(allowed)}"
            )


def test_the_core_lock_pins_the_torch_stack_at_the_vllm_envs_versions():
    """The core's torch-stack extra (what the GPU base syncs into the harness
    venv) resolves torch, transformers and tokenizers at exactly the versions
    the vLLM env's lock pins: the base hardlinks the stack between the two
    venvs, so a drift would store it twice and leave the venvs disagreeing."""
    vllm = _vllm_lock_pins()
    harness = dict(_resolve("torch-stack"))
    for name in ("torch", "transformers", "tokenizers"):
        assert harness.get(name) == vllm[name], (
            f"src/core's lock resolves {name}=={harness.get(name)}, the vLLM "
            f"env's lock {vllm[name]}: the two stacks have drifted"
        )


def test_the_vllm_env_lock_keeps_dnspython_at_or_above_the_advisory_floor():
    """The vLLM env's lock resolves dnspython at or above 2.9.2, the lowest
    release fixing the advisory #771 floored (`dnspython>=2.9.2`, then in
    every GPU image). The floor itself cannot be added to
    images/base/vllm/pyproject.toml yet -- that file's sha256 is baked into
    the published bases as the lock-hash label -- so until it moves there at
    the next base rebuild, this test is what a later `uv lock --upgrade` of
    the env answers to: a resolution below the fix (or one that drops
    dnspython entirely, which would mean the advisory's package left with
    it) fails here instead of silently shipping."""
    pins = _vllm_lock_pins()
    assert "dnspython" in pins, (
        "the vLLM env's lock resolves no dnspython: the package the #771 "
        "advisory floor was for is gone from the env it must guard"
    )
    assert Version(pins["dnspython"]) >= Version("2.9.2"), (
        f"the vLLM env's lock resolves dnspython {pins['dnspython']}, below "
        "the 2.9.2 advisory floor (#771): re-lock the env at or above it"
    )


def test_the_vllm_env_lock_agrees_with_its_label_and_the_distill_stack():
    """The vLLM env's lock agrees with its own pyproject, with the vLLM version
    the GPU image labels itself with, and with the distill GPU image's lock,
    which its torch stack is deliberately taken from (triton included: torch's
    kernel dependency, pinned nowhere else)."""
    pins = _vllm_lock_pins()
    dockerfile = _GPU_DOCKERFILE.read_text()

    # vllm is the version the image labels itself with.
    m = re.search(r"org\.granitebuild\.vllm-version=([0-9.]+)", dockerfile)
    assert m, f"{_GPU_DOCKERFILE} has no org.granitebuild.vllm-version label"
    assert pins["vllm"] == m.group(1)

    # The pyproject pins exactly vllm / torch / transformers / tokenizers, at
    # the lock's versions.
    pyproject = tomllib.loads((_VLLM / "pyproject.toml").read_text())
    pinned = {}
    for dep in pyproject["project"]["dependencies"]:
        m = re.match(r"^([A-Za-z0-9._-]+)==([^ ;]+)$", dep)
        assert m, f"{_VLLM / 'pyproject.toml'} pins {dep!r} without =="
        pinned[_norm(m.group(1))] = m.group(2)
    assert pinned == {
        n: pins[n] for n in ("vllm", "torch", "transformers", "tokenizers")
    }

    # And it is the distill GPU image's stack, on purpose.
    distill = dict(_export(_DISTILL))
    for name in ("vllm", "torch", "transformers", "tokenizers", "triton"):
        assert pins[name] == distill.get(name), (
            f"the vLLM env lock resolves {name}=={pins[name]}, the distill GPU "
            f"image's lock {distill.get(name)}: the two stacks have drifted"
        )

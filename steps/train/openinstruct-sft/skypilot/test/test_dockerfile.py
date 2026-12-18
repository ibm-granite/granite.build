# SPDX-License-Identifier: Apache-2.0

"""Static checks on the step's Dockerfile: the supply-chain and runtime rules.

The image is too large to build in a unit test, so this pins what review would
otherwise have to catch: every base is digest-pinned, Open-Instruct is pinned to
a full commit, the image sets no non-root USER (SkyPilot needs root), and the
paths step.yaml calls exist.
"""

import pathlib
import re

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_DOCKERFILE = (_STEP_DIR / "Dockerfile").read_text()
_TEMPLATE = (_STEP_DIR / "step-template.yaml").read_text()


# The install RUN: `uv sync --frozen`, after the build-time uv mount and its PATH export
# (the image carries no uv).
_UV_SYNC = re.compile(
    r"(--mount=type=bind,from=uv,\S+ \\\n\s+export PATH=/tmp/gb-uv:\$PATH && )?"
    r"uv sync --frozen"
)


def _instructions(name: str) -> list[str]:
    return re.findall(rf"^{name}\s+(.+)$", _DOCKERFILE, re.M)


def test_every_base_is_digest_pinned():
    froms = _instructions("FROM")
    assert froms
    for line in froms:
        assert re.search(r"@sha256:[0-9a-f]{64}", line), line


def test_open_instruct_pinned_to_a_full_commit():
    assert re.search(r"^ARG OPEN_INSTRUCT_COMMIT=[0-9a-f]{40}$", _DOCKERFILE, re.M)
    assert 'test "$(git rev-parse HEAD)" = "${OPEN_INSTRUCT_COMMIT}"' in _DOCKERFILE


def test_locked_install():
    assert "uv sync --frozen" in _DOCKERFILE


_OVERRIDES_IN = (_STEP_DIR / "requirements-overrides.in").read_text()
_OVERRIDES_TXT = (_STEP_DIR / "requirements-overrides.txt").read_text()


def _pins(text):
    """name==version pins of a requirements file, PEP 503 names."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)", line.split("#", 1)[0].strip())
        if m:
            out[re.sub(r"[-_.]+", "-", m[1]).lower()] = m[2]
    return out


def test_the_overrides_are_installed_hashed_without_a_resolver():
    install = next(r for r in _DOCKERFILE.split("\nRUN ") if _UV_SYNC.match(r))
    assert (
        "uv pip install --python .venv/bin/python --no-deps --require-hashes \\\n"
        "      -r /tmp/requirements-overrides.txt" in install
    )
    assert "COPY requirements-overrides.txt /tmp/requirements-overrides.txt" in (
        _DOCKERFILE
    )
    # Nothing else is installed by name, unhashed.
    assert install.count("uv pip install") == 1
    assert not re.search(r'"[A-Za-z0-9_.-]+==', _DOCKERFILE)


def test_the_compiled_overrides_hold_every_pin_hashed():
    compiled = _pins(_OVERRIDES_TXT)
    for name, version in _pins(_OVERRIDES_IN).items():
        assert compiled.get(name) == version, name
    entries = re.findall(
        r"^\S+==\S+ \\\n((?:    --hash=sha256:[0-9a-f]{64}(?: \\)?\n)+)",
        _OVERRIDES_TXT,
        re.M,
    )
    assert len(entries) == len(compiled)


def test_the_compiled_overrides_are_for_the_pinned_commit():
    pin = re.search(r"^ARG OPEN_INSTRUCT_COMMIT=([0-9a-f]{40})$", _DOCKERFILE, re.M)
    assert f"# open-instruct {pin[1]}," in _OVERRIDES_TXT
    assert "# Without: vllm" in _OVERRIDES_TXT
    assert "clearml" in _pins(_OVERRIDES_IN)


def test_runs_as_root_for_skypilot():
    # SkyPilot's docker runtime saves root's HOME to /etc/profile.d during setup, so a
    # non-root default USER logs in with HOME=/root and provisioning fails.
    assert not _instructions("USER")
    assert not re.search(r"^RUN useradd", _DOCKERFILE, re.M)


def test_records_commit_without_git_commit_env():
    assert "OPEN_INSTRUCT_COMMIT=${OPEN_INSTRUCT_COMMIT}" in _DOCKERFILE
    assert not re.search(r"^\s*GIT_COMMIT=", _DOCKERFILE, re.M)


def test_scripts_land_where_step_yaml_calls_them():
    assert "COPY src/ /opt/openinstruct-sft/" in _DOCKERFILE
    for script in re.findall(r"/opt/openinstruct-sft/(\w+\.sh)", _TEMPLATE):
        assert (_STEP_DIR / "src" / script).is_file(), script


_PATCHED = {
    "pillow": "13.0.0",
    "nltk": "3.10.4",
    "litellm": "1.100.4",
    "pyjwt": "2.15.0",
    "authlib": "1.9.5",
    "fastmcp": "3.2.0",
    "anyio": "4.14.2",
    "gitpython": "3.2.1",
    "certifi": "2026.10.19",
    "cryptography": "50.0.0",
    "wandb": "0.31.2",
    "aiohttp": "3.14.4",
}


def test_security_patches_pinned():
    pins = _pins(_OVERRIDES_IN)
    for pkg, version in _PATCHED.items():
        assert pins.get(pkg) == version, pkg


def test_the_wandb_core_binary_is_deleted_in_the_install_layer():
    # In the same RUN as the install, so no layer of the image holds it (README.md,
    # "Scanning").
    install = next(r for r in _DOCKERFILE.split("\nRUN ") if _UV_SYNC.match(r))
    assert "rm .venv/lib/python3.12/site-packages/wandb/bin/wandb-core" in install


def test_ray_vendored_aiohttp_removed():
    # ray's runtime-env agent vendors an older aiohttp; the venv's patched one replaces it.
    agent = ".venv/lib/python3.12/site-packages/ray/_private/runtime_env/agent/thirdparty_files"
    assert f"rm -rf {agent}/aiohttp \\\n" in _DOCKERFILE
    assert f"{agent}/aiohttp-*.dist-info" in _DOCKERFILE


def test_nsight_profiler_purged():
    assert (
        "apt-get purge -y cuda-nsight-compute-12-8 nsight-compute-2025.1.1"
        in _DOCKERFILE
    )


def test_vllm_removed_not_upgraded():
    assert "uv pip uninstall --python .venv/bin/python vllm" in _DOCKERFILE
    assert not re.search(r'"vllm==', _DOCKERFILE)


def test_patches_run_after_the_frozen_sync():
    sync = _DOCKERFILE.index("uv sync --frozen")
    uninstall = _DOCKERFILE.index("uv pip uninstall --python .venv/bin/python vllm")
    assert sync < uninstall < _DOCKERFILE.index("-r /tmp/requirements-overrides.txt")


# Each patch and the upstream file it edits.
_PATCH_TARGETS = {
    "finetune_local_model.py": "finetune.py",
    "finetune_no_abbrev.py": "finetune.py",
    "finetune_tokenized_data.py": "finetune.py",
    "finetune_reduce_loss.py": "finetune.py",
    "chat_template_file.py": "dataset_transformation.py",
    "finetune_hf_rungs.py": "finetune.py",
}


@pytest.mark.parametrize("patch,target", sorted(_PATCH_TARGETS.items()))
def test_finetune_patch_applied_before_install(patch, target):
    assert f"COPY patches/{patch} /tmp/{patch}" in _DOCKERFILE
    run = f"python /tmp/{patch} open_instruct/{target}"
    assert run in _DOCKERFILE
    assert _DOCKERFILE.index(run) < _DOCKERFILE.index("uv sync --frozen")


def test_every_patch_is_applied_before_install():
    # A patch file left out of the Dockerfile would ship an unpatched trainer.
    patches = sorted(p.name for p in (_STEP_DIR / "patches").glob("*.py"))
    assert patches == sorted(_PATCH_TARGETS)


def test_patches_applied_in_a_fixed_order():
    # Two patches insert a FlatArguments field before `packing`; a fixed order
    # keeps the image's finetune.py the same on every build.
    order = [_DOCKERFILE.index(f"python /tmp/{p} ") for p in _PATCH_TARGETS]
    assert order == sorted(order)

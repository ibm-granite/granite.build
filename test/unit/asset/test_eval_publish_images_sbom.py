# SPDX-License-Identifier: Apache-2.0

"""steps/eval/Makefile: the SBOM step of the eval image publish targets (#948).

publish-image-<family> attaches the image's SBOM right after its push. publish-images
is all or nothing before the first push, so it pushes EVERY image first and attaches
the SBOMs after: one failed SBOM must not stop the remaining pushes (a rerun would
refuse the tags already pushed). Each failed SBOM is reported with its retry target.

Runs the real steps/eval/Makefile, copied into a temp tree, with SKIP_SCAN=true, a fake
`podman` first on PATH and fake registry-tag-status.sh / publish-sbom.sh scripts.
"""

import os
import pathlib
import re
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVAL_MAKEFILE = REPO_ROOT / "steps" / "eval" / "Makefile"
_MAKE_VARS = ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES")
_ENV_VARS = ("SKIP_SBOM", "SYFT_IMAGE", "ORAS_IMAGE", "SBOM_DIR", "DOCKER")
REG = "quay.io/org"

# `push <ref>` fails for the ref named by $FAKE_PUSH_FAIL.
_FAKE_PODMAN = """#!/bin/sh
echo "$*" >> "$FAKE_LOG/podman.calls"
[ "$1" = push ] && [ "$2" = "${FAKE_PUSH_FAIL:-}" ] && exit 1
exit 0
"""

_FAKE_STATUS = """#!/bin/sh
echo absent
exit 1
"""

# Fails for the refs listed in $FAKE_SBOM_FAIL (space separated). For $FAKE_SBOM_INT it
# interrupts the recipe shell that runs it (as a Ctrl-C would) and then fails.
_FAKE_SBOM = """#!/bin/sh
echo "$1" >> "$FAKE_LOG/sbom.calls"
[ "$1" = "${FAKE_SBOM_INT:-}" ] && { kill -INT "$PPID"; exit 1; }
for bad in ${FAKE_SBOM_FAIL:-}; do [ "$1" = "$bad" ] && exit 1; done
exit 0
"""


def _families() -> tuple[list[str], list[str]]:
    """The GPU and CPU family lists the eval Makefile defines."""
    text = EVAL_MAKEFILE.read_text()
    gpu = re.search(r"^FAMILIES := (.+)$", text, re.M)
    cpu = re.search(r"^CPU_FAMILIES := (.+)$", text, re.M)
    assert gpu and cpu, "steps/eval/Makefile no longer defines FAMILIES / CPU_FAMILIES"
    return gpu.group(1).split(), cpu.group(1).split()


def _gpu(f: str) -> str:
    """The GPU image ref of family <f>."""
    return f"{REG}/steps/eval/{f}/images/gpu:v1"


def _cpu(f: str) -> str:
    """The CPU image ref of family <f>."""
    return f"{REG}/steps/eval/{f}/images/cpu:v1"


def _base_gpu() -> str:
    return f"{REG}/steps/eval/images/base/gpu:v1"


def _base_cpu() -> str:
    return f"{REG}/steps/eval/images/base/cpu:v1"


@pytest.fixture
def evaldir(tmp_path: pathlib.Path) -> pathlib.Path:
    if shutil.which("make") is None:
        pytest.skip("make not installed")
    d = tmp_path / "steps" / "eval"
    d.mkdir(parents=True)
    shutil.copy(EVAL_MAKEFILE, d / "Makefile")
    # The Makefile includes images/base/digests.mk and hashes the lock files;
    # copy them so the temp tree can be parsed (do not weaken the Makefile).
    for rel in (
        "images/base/digests.mk",
        "src/core/pyproject.toml",
        "src/core/uv.lock",
        "images/base/vllm/pyproject.toml",
        "images/base/vllm/uv.lock",
    ):
        src = REPO_ROOT / "steps" / "eval" / rel
        dst = d / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    scripts = tmp_path / "steps" / "scripts"
    scripts.mkdir()
    for name, body in (
        ("registry-tag-status.sh", _FAKE_STATUS),
        ("publish-sbom.sh", _FAKE_SBOM),
    ):
        (scripts / name).write_text(body)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "podman").write_text(_FAKE_PODMAN)
    (bin_dir / "podman").chmod(0o755)
    return d


def _make(d: pathlib.Path, target: str, *args: str, **env: str):
    """Run `make <target> <args>` in <d> with the fakes first on PATH and <env> added."""
    log = d.parents[1] / "bin"
    base = {k: v for k, v in os.environ.items() if k not in _MAKE_VARS + _ENV_VARS}
    base.update(PATH=f"{log}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(log))
    base.update(env)
    return subprocess.run(
        [
            "make",
            target,
            f"REGISTRY={REG}",
            "IMAGE_VERSION=v1",
            "SKIP_SCAN=true",
            *args,
        ],
        cwd=d,
        env=base,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _log(d: pathlib.Path, name: str) -> list[str]:
    """The lines the fake <name> (podman or sbom) logged, one per call."""
    f = d.parents[1] / "bin" / f"{name}.calls"
    return f.read_text().splitlines() if f.exists() else []


def _pushes(d: pathlib.Path) -> list[str]:
    """The refs the fake podman was asked to push, in order."""
    return [c.split(" ", 1)[1] for c in _log(d, "podman") if c.startswith("push ")]


def test_publish_image_attaches_the_sbom_after_its_push(evaldir):
    proc = _make(evaldir, "publish-image-bfcl")
    assert proc.returncode == 0, proc.stderr
    assert _pushes(evaldir) == [_gpu("bfcl")]
    assert _log(evaldir, "sbom") == [_gpu("bfcl")]


def test_a_failed_sbom_names_its_retry_target(evaldir):
    proc = _make(evaldir, "publish-image-cpu-tau", FAKE_SBOM_FAIL=_cpu("tau"))
    assert proc.returncode != 0
    assert _pushes(evaldir) == [_cpu("tau")]
    assert "make sbom-image-cpu-tau" in proc.stderr


def test_publish_images_pushes_every_image_before_any_sbom(evaldir):
    gpu, cpu = _families()
    refs = [_gpu(f) for f in gpu] + [_cpu(f) for f in cpu]
    proc = _make(evaldir, "publish-images")
    assert proc.returncode == 0, proc.stderr
    assert _pushes(evaldir) == refs
    assert _log(evaldir, "sbom") == refs
    calls = _log(evaldir, "podman")
    assert calls[-1] == f"push {refs[-1]}"  # the SBOM step runs no podman of its own


def test_one_failed_sbom_does_not_stop_the_fleet(evaldir):
    gpu, cpu = _families()
    refs = [_gpu(f) for f in gpu] + [_cpu(f) for f in cpu]
    bad = f"{_gpu(gpu[0])} {_cpu(cpu[-1])}"
    proc = _make(evaldir, "publish-images", FAKE_SBOM_FAIL=bad)
    assert proc.returncode != 0
    assert _pushes(evaldir) == refs
    assert _log(evaldir, "sbom") == refs
    err = proc.stderr
    assert f"sbom-image-{gpu[0]}" in err and f"sbom-image-cpu-{cpu[-1]}" in err
    assert f"sbom-image-{gpu[1]}" not in err


def test_publish_images_cpu_defers_too(evaldir):
    _, cpu = _families()
    proc = _make(evaldir, "publish-images-cpu", FAKE_SBOM_FAIL=_cpu(cpu[0]))
    assert proc.returncode != 0
    assert _pushes(evaldir) == [_cpu(f) for f in cpu]
    assert _log(evaldir, "sbom") == [_cpu(f) for f in cpu]


def test_skip_sbom_skips_every_one(evaldir):
    proc = _make(evaldir, "publish-images", "SKIP_SBOM=true")
    assert proc.returncode == 0, proc.stderr
    assert _log(evaldir, "sbom") == []
    assert "WITHOUT SBOMs" in proc.stdout


def test_sbom_image_retries_one(evaldir):
    proc = _make(evaldir, "sbom-image-cpu-bfcl")
    assert proc.returncode == 0, proc.stderr
    assert _pushes(evaldir) == []
    assert _log(evaldir, "sbom") == [_cpu("bfcl")]


def test_a_failed_push_still_attaches_the_sboms_of_the_images_pushed(evaldir):
    # Make stops at the failed push; the images pushed before it are published, and a
    # rerun of publish-images refuses their tags, so they must get their SBOMs now.
    gpu, _ = _families()
    pushed, failing = [_gpu(f) for f in gpu[:3]], _gpu(gpu[3])
    proc = _make(evaldir, "publish-images", FAKE_PUSH_FAIL=failing)
    assert proc.returncode != 0
    assert _pushes(evaldir) == pushed + [failing]
    assert _log(evaldir, "sbom") == pushed
    assert "a push failed" in proc.stderr
    assert "publish-image-<family>" in proc.stderr


def test_a_failed_push_and_a_failed_sbom_are_both_reported(evaldir):
    gpu, _ = _families()
    proc = _make(
        evaldir,
        "publish-images",
        FAKE_PUSH_FAIL=_gpu(gpu[2]),
        FAKE_SBOM_FAIL=_gpu(gpu[0]),
    )
    assert proc.returncode != 0
    assert _log(evaldir, "sbom") == [_gpu(gpu[0]), _gpu(gpu[1])]
    assert f"sbom-image-{gpu[0]}" in proc.stderr
    assert "a push failed" in proc.stderr
    # ... and the push failure does not claim every earlier image has its SBOM.
    assert "with their SBOMs, except the ones listed above" in proc.stderr
    assert "published with their SBOMs;" not in proc.stderr


def test_a_failed_push_alone_says_the_earlier_images_have_their_sboms(evaldir):
    gpu, _ = _families()
    proc = _make(evaldir, "publish-images", FAKE_PUSH_FAIL=_gpu(gpu[2]))
    assert "published with their SBOMs;" in proc.stderr


def test_an_interrupt_lists_only_the_images_still_without_an_sbom(evaldir):
    # Ctrl-C during the third SBOM: the first two have theirs (PR #949 review).
    gpu, cpu = _families()
    refs = [_gpu(f) for f in gpu] + [_cpu(f) for f in cpu]
    proc = _make(evaldir, "publish-images", FAKE_SBOM_INT=refs[2])
    assert proc.returncode != 0
    assert "interrupted" in proc.stderr
    listed = [line for line in proc.stderr.splitlines() if line in refs]
    assert listed == refs[2:]


def test_publish_images_leaves_no_temp_list(evaldir, tmp_path):
    env_tmp = tmp_path / "tmp"
    env_tmp.mkdir()
    proc = _make(evaldir, "publish-images", TMPDIR=str(env_tmp))
    assert proc.returncode == 0, proc.stderr
    assert not list(env_tmp.iterdir())


def test_publish_image_base_gpu_attaches_the_sbom_after_its_push(evaldir):
    proc = _make(evaldir, "publish-image-base-gpu")
    assert proc.returncode == 0, proc.stderr
    assert _pushes(evaldir) == [_base_gpu()]
    assert _log(evaldir, "sbom") == [_base_gpu()]


def test_publish_image_base_gpu_a_failed_sbom_names_its_retry_target(evaldir):
    proc = _make(evaldir, "publish-image-base-gpu", FAKE_SBOM_FAIL=_base_gpu())
    assert proc.returncode != 0
    assert _pushes(evaldir) == [_base_gpu()]
    assert "make sbom-image-base-gpu" in proc.stderr


def test_publish_images_base_pushes_both_before_any_sbom(evaldir):
    refs = [_base_gpu(), _base_cpu()]
    proc = _make(evaldir, "publish-images-base")
    assert proc.returncode == 0, proc.stderr
    assert _pushes(evaldir) == refs
    assert _log(evaldir, "sbom") == refs


def test_publish_images_base_a_failed_push_still_attaches_first_sbom(evaldir):
    proc = _make(evaldir, "publish-images-base", FAKE_PUSH_FAIL=_base_cpu())
    assert proc.returncode != 0
    assert _pushes(evaldir) == [_base_gpu(), _base_cpu()]
    assert _log(evaldir, "sbom") == [_base_gpu()]
    assert "a push failed" in proc.stderr


def test_make_parses_without_digests_mk_and_the_locks(evaldir):
    # A tree without images/base/digests.mk (before the bases are published) or
    # the lock files must still run every make target that parses the Makefile:
    # `help` exits 0 with no `cat:` errors or "No such file" on stderr. Building
    # there still refuses (require-eval-base, require-lock-sha), so a -include
    # and the silenced `cat` weaken nothing.
    for rel in (
        "images/base/digests.mk",
        "src/core/pyproject.toml",
        "src/core/uv.lock",
        "images/base/vllm/pyproject.toml",
        "images/base/vllm/uv.lock",
    ):
        (evaldir / rel).unlink()
    proc = _make(evaldir, "help")
    assert proc.returncode == 0, proc.stderr
    assert "cat:" not in proc.stderr
    assert "No such file" not in proc.stderr


def test_push_image_base_cpu_refuses_without_scan(evaldir):
    # Run without SKIP_SCAN=true or PUSH_AFTER_SCAN=1: the push target must refuse.
    log = evaldir.parents[1] / "bin"
    base_env = {k: v for k, v in os.environ.items() if k not in _MAKE_VARS + _ENV_VARS}
    base_env.update(PATH=f"{log}{os.pathsep}{os.environ['PATH']}", FAKE_LOG=str(log))
    proc = subprocess.run(
        ["make", "push-image-base-cpu", f"REGISTRY={REG}", "IMAGE_VERSION=v1"],
        cwd=evaldir,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode != 0
    assert "publish-image-base-cpu" in proc.stderr
    assert _pushes(evaldir) == []
    assert _log(evaldir, "sbom") == []

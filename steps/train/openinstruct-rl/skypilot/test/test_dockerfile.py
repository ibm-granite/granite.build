# SPDX-License-Identifier: Apache-2.0

"""Static checks on the step's Dockerfile: the supply-chain and runtime rules.

The image is too large to build in a unit test, so this pins what review would
otherwise have to catch: every base is digest-pinned, Open-Instruct is pinned to
the openinstruct-sft image's commit, vLLM is kept (and only accepted in
scan-ignore, scoped and dated), the image sets no non-root USER (SkyPilot needs
root), every patch is applied, and the paths step.yaml calls exist.
"""

import datetime
import pathlib
import re

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_SFT_DIR = _STEP_DIR.parents[1] / "openinstruct-sft" / "skypilot"
_DOCKERFILE = (_STEP_DIR / "Dockerfile").read_text()
_SFT_DOCKERFILE = (_SFT_DIR / "Dockerfile").read_text()
_TEMPLATE = (_STEP_DIR / "step-template.yaml").read_text()


def _instructions(text: str, name: str) -> list[str]:
    return re.findall(rf"^{name}\s+(.+)$", text, re.M)


def test_every_base_is_digest_pinned():
    froms = _instructions(_DOCKERFILE, "FROM")
    assert froms
    for line in froms:
        assert re.search(r"@sha256:[0-9a-f]{64}", line), line


def test_same_bases_and_pin_as_the_sft_image():
    assert _instructions(_DOCKERFILE, "FROM") == _instructions(_SFT_DOCKERFILE, "FROM")
    pin = re.compile(r"^ARG OPEN_INSTRUCT_COMMIT=([0-9a-f]{40})$", re.M)
    assert pin.search(_DOCKERFILE).group(1) == pin.search(_SFT_DOCKERFILE).group(1)
    assert 'test "$(git rev-parse HEAD)" = "${OPEN_INSTRUCT_COMMIT}"' in _DOCKERFILE


def test_locked_install_keeps_vllm():
    assert "uv sync --frozen" in _DOCKERFILE
    assert "uninstall" not in _DOCKERFILE


def test_security_pins_are_the_sft_images():
    def pins(text):
        return set(re.findall(r'"([A-Za-z0-9_.-]+==[^"]+)"', text)) - {
            "clearml==2.1.12"
        }

    # Where this image is ahead of the SFT image's published pins, on purpose (see
    # the Dockerfile): the SFT image takes them in its next tag.
    ahead = {"GitPython==3.1.59": "GitPython==3.2.1"}
    sft = pins(_SFT_DOCKERFILE)
    assert set(ahead) <= sft, "the SFT image moved; drop the entry from `ahead`"
    assert pins(_DOCKERFILE) == (sft - set(ahead)) | set(ahead.values())


def test_the_wandb_core_binary_is_deleted_in_the_install_layer():
    # In the same RUN as the install, so no layer of the image holds it.
    install = next(
        r for r in _DOCKERFILE.split("\nRUN ") if r.startswith("uv sync --frozen")
    )
    assert "rm .venv/lib/python3.12/site-packages/wandb/bin/wandb-core" in install


def test_every_patch_is_applied():
    for p in sorted((_STEP_DIR / "patches").glob("*.py")):
        assert f"COPY patches/{p.name} /tmp/{p.name}" in _DOCKERFILE, p.name
        assert f"python /tmp/{p.name} open_instruct/" in _DOCKERFILE, p.name


def test_runs_as_root_for_skypilot():
    assert not _instructions(_DOCKERFILE, "USER")


def test_scripts_land_where_step_yaml_calls_them():
    assert "COPY src/ /opt/openinstruct-rl/" in _DOCKERFILE
    for script in re.findall(r"/opt/openinstruct-rl/(\w+\.sh)", _TEMPLATE):
        assert (_STEP_DIR / "src" / script).is_file(), script


def test_scan_ignore_is_scoped_and_dated():
    lines = [
        ln.split()
        for ln in (_STEP_DIR / "scan-ignore").read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    assert {ln[0] for ln in lines} == {
        "GHSA-94f4-hr76-p5j6",
        "CVE-2026-48746",
        "PYSEC-2026-226",
    }
    for ln in lines:
        exp = datetime.date.fromisoformat(ln[1].removeprefix("exp:"))
        assert exp <= datetime.date(2027, 12, 31), ln
        assert ln[2:] == ["pkg:pypi/vllm@0.19.1"], ln

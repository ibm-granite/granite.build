# SPDX-License-Identifier: Apache-2.0

"""steps/scripts/image-support: what every published step image gets at build time.

``make_licenses.py`` turns a Syft inventory into /licenses (LICENSE, NOTICE,
THIRD_PARTY_LICENSES.md, EXTRA_NOTICES.md). ``finalize-image.sh`` runs Syft and the
script inside an image's build. Here they run against a fake root filesystem and a
hand-written inventory in Syft's JSON shape, with a fake ``syft`` that prints the
inventory. The Dockerfile checks keep each image's wiring, its Syft pin and the
absence of a shipped uv consistent.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
LICENSING = REPO_ROOT / "steps" / "scripts" / "image-support"
MAKE_LICENSES = LICENSING / "make_licenses.py"
FINALIZE = LICENSING / "finalize-image.sh"

SITE = "opt/app/.venv/lib/python3.12/site-packages"


def _loc(path: str) -> dict:
    return {"path": path, "accessPath": path}


def _inventory() -> dict:
    """The shapes Syft 1.57 emits for a ``dir:/`` scan: paths without the leading slash."""
    return {
        "artifacts": [
            {
                "name": "libc6",
                "version": "2.39-0ubuntu8",
                "type": "deb",
                "locations": [
                    _loc("var/lib/dpkg/status"),
                    _loc("usr/share/doc/libc6/copyright"),
                ],
                # An unrecognised license text: Syft records its digest, not a name.
                "licenses": [
                    {
                        "value": "sha256:d3c9",
                        "spdxExpression": "",
                        "type": "concluded",
                        "locations": [_loc("usr/share/doc/libc6/copyright")],
                    },
                ],
                "metadata": {"files": [{"path": "/usr/share/doc/libc6/NOTICE"}]},
            },
            {
                "name": "bash",
                "version": "5.2",
                "type": "deb",
                "locations": [
                    _loc("var/lib/dpkg/status"),
                    _loc("usr/share/doc/bash/copyright"),
                ],
                "licenses": [
                    {
                        "value": "GPL-3.0-or-later",
                        "spdxExpression": "GPL-3.0-or-later",
                        "type": "declared",
                        "locations": [_loc("usr/share/doc/bash/copyright")],
                    },
                    {
                        "value": "GPL-3.0-or-later",
                        "spdxExpression": "GPL-3.0-or-later",
                        "type": "declared",
                        "locations": [_loc("usr/share/doc/bash/copyright")],
                    },
                ],
                "metadata": {"files": []},
            },
            {
                "name": "huggingface-hub",
                "version": "2.2.0",
                "type": "python",
                "locations": [_loc(f"{SITE}/huggingface_hub-2.2.0.dist-info/METADATA")],
                "licenses": [
                    {
                        "value": "Apache-2.0",
                        "spdxExpression": "Apache-2.0",
                        "type": "declared",
                        "locations": [
                            _loc(f"{SITE}/huggingface_hub-2.2.0.dist-info/METADATA")
                        ],
                    },
                ],
                "metadata": {
                    "sitePackagesRootPath": SITE,
                    "files": [
                        {"path": "huggingface_hub-2.2.0.dist-info/METADATA"},
                        {"path": "huggingface_hub-2.2.0.dist-info/licenses/LICENSE"},
                        {"path": "huggingface_hub-2.2.0.dist-info/licenses/NOTICE"},
                        # Source files named like a license are not the package's notice.
                        {"path": "huggingface_hub/templates/LICENSE"},
                    ],
                },
            },
            {
                "name": "tokenizers",
                "version": "0.23.3",
                "type": "python",
                "locations": [_loc(f"{SITE}/tokenizers-0.23.3.dist-info/METADATA")],
                "licenses": [],
                "metadata": {
                    "sitePackagesRootPath": SITE,
                    "files": [{"path": "tokenizers-0.23.3.dist-info/METADATA"}],
                },
            },
            # The same crate in two binaries is one row naming both.
            {
                "name": "anyhow",
                "version": "1.0.1",
                "type": "rust-crate",
                "licenses": [],
                "locations": [_loc("usr/local/bin/tool")],
            },
            {
                "name": "anyhow",
                "version": "1.0.1",
                "type": "rust-crate",
                "licenses": [],
                "locations": [_loc("usr/local/bin/tool2")],
            },
            # A package found only under an excluded path (here the output directory).
            {
                "name": "stale",
                "version": "1",
                "type": "python",
                "licenses": [],
                "locations": [_loc("licenses/stale.dist-info/METADATA")],
            },
        ]
    }


def _root(tmp_path: pathlib.Path) -> pathlib.Path:
    """The fake image filesystem, under ``tmp_path/root``. Calling it again is harmless,
    so a test can add files of its own before ``_run`` calls it."""
    root = tmp_path / "root"
    files = {
        "usr/share/doc/libc6/copyright": "libc6 copyright\n",
        "usr/share/doc/libc6/NOTICE": "glibc notice text\n",
        "usr/share/doc/bash/copyright": "bash copyright\n",
        f"{SITE}/huggingface_hub-2.2.0.dist-info/METADATA": "Name: huggingface-hub\n",
        f"{SITE}/huggingface_hub-2.2.0.dist-info/licenses/LICENSE": "Apache text\n",
        f"{SITE}/huggingface_hub-2.2.0.dist-info/licenses/NOTICE": "Hugging Face notice text\n",
        f"{SITE}/huggingface_hub/templates/LICENSE": "template\n",
        f"{SITE}/tokenizers-0.23.3.dist-info/METADATA": "Name: tokenizers\n",
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _row(out: pathlib.Path, name: str) -> str:
    """The THIRD_PARTY_LICENSES.md table row of the package called ``name``."""
    text = (out / "THIRD_PARTY_LICENSES.md").read_text()
    return next(line for line in text.splitlines() if line.startswith(f"| {name} "))


def _run(tmp_path, inventory=None, extra=True):
    root = _root(tmp_path)
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps(_inventory() if inventory is None else inventory))
    out = root / "licenses"
    args = [
        sys.executable,
        "-I",
        str(MAKE_LICENSES),
        str(inv),
        str(out),
        "--image",
        "steps/x/y",
        "--license",
        str(LICENSING / "LICENSE"),
        "--root",
        str(root),
    ]
    if extra:
        for name, text in (
            ("ffmpeg.md", "## FFmpeg\n\nFFmpeg in imageio-ffmpeg.\n\n"),
            ("cuda.md", "## CUDA\n"),
        ):
            (tmp_path / name).write_text(text)
            args += ["--extra-notices", str(tmp_path / name)]
    # The output directory, in image terms, is /licenses: exclude it as the build does.
    args += ["--exclude", "/licenses"]
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    return proc, out


def test_writes_the_four_files(tmp_path):
    proc, out = _run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert sorted(os.listdir(out)) == [
        "EXTRA_NOTICES.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
    ]
    assert (out / "LICENSE").read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()
    extra = (out / "EXTRA_NOTICES.md").read_text()
    assert extra.startswith("# Extra notices: steps/x/y\n")
    assert "in steps/scripts/image-support/notices/ (ffmpeg.md, cuda.md)" in " ".join(
        extra.split()
    )
    assert max(len(line) for line in extra.splitlines()) <= 88
    # The files in order, each once, separated by one blank line.
    assert extra.endswith("\n\n## FFmpeg\n\nFFmpeg in imageio-ffmpeg.\n\n## CUDA\n")
    for name in os.listdir(out):
        assert (out / name).stat().st_mode & 0o777 == 0o644
    # The package found only under the excluded /licenses is not counted.
    assert "2 deb, 2 python, 1 rust-crate" in proc.stdout


def test_third_party_list_points_at_the_texts(tmp_path):
    _, out = _run(tmp_path)
    text = (out / "THIRD_PARTY_LICENSES.md").read_text()
    # Paths gain their leading slash; a dir: scan records them without it.
    assert "| bash | 5.2 | GPL-3.0-or-later | /usr/share/doc/bash/copyright |" in text
    # A digest is not a license name: the row says to read the text instead.
    assert (
        "| libc6 | 2.39-0ubuntu8 | see license text | /usr/share/doc/libc6/copyright |"
        in text
    )
    assert "sha256:" not in text
    row = _row(out, "huggingface-hub")
    assert f"/{SITE}/huggingface_hub-2.2.0.dist-info/licenses/LICENSE" in row
    assert "templates/LICENSE" not in row
    assert (
        "| anyhow | 1.0.1 | not recorded | /usr/local/bin/tool, /usr/local/bin/tool2 |"
        in text
    )
    assert text.count("| anyhow ") == 1
    assert "stale" not in text
    assert "EXTRA_NOTICES.md, next to this file" in text


def test_site_packages_is_taken_from_the_dist_info_when_syft_omits_it(tmp_path):
    inventory = _inventory()
    hub = next(a for a in inventory["artifacts"] if a["name"] == "huggingface-hub")
    del hub["metadata"]["sitePackagesRootPath"]
    _, out = _run(tmp_path, inventory=inventory)
    row = _row(out, "huggingface-hub")
    assert f"/{SITE}/huggingface_hub-2.2.0.dist-info/licenses/LICENSE" in row


def test_an_authors_file_is_not_a_license_text(tmp_path):
    inventory = _inventory()
    tok = next(a for a in inventory["artifacts"] if a["name"] == "tokenizers")
    tok["metadata"]["files"].append({"path": "tokenizers-0.23.3.dist-info/AUTHORS"})
    root = _root(tmp_path)
    (root / SITE / "tokenizers-0.23.3.dist-info" / "AUTHORS").write_text("someone\n")
    _, out = _run(tmp_path, inventory=inventory)
    text = (out / "THIRD_PARTY_LICENSES.md").read_text()
    assert "AUTHORS" not in text
    missing = text[text.index("## Packages without a license text") :]
    assert "| tokenizers " in missing


def test_an_unknown_placeholder_is_not_a_license(tmp_path):
    inventory = _inventory()
    tok = next(a for a in inventory["artifacts"] if a["name"] == "tokenizers")
    tok["licenses"] = [
        {"value": "UNKNOWN", "spdxExpression": "", "type": "declared", "locations": []}
    ]
    _, out = _run(tmp_path, inventory=inventory)
    row = _row(out, "tokenizers")
    assert "UNKNOWN" not in row and "not detected" in row


def _npm(name: str, folder: str) -> dict:
    """An npm package as Syft records it: the license from package.json's field, no file."""
    manifest = f"{folder}/package.json"
    return {
        "name": name,
        "version": "1.0.0",
        "type": "npm",
        "locations": [_loc(manifest)],
        "licenses": [
            {
                "value": "MIT",
                "spdxExpression": "MIT",
                "type": "declared",
                "locations": [_loc(manifest)],
            }
        ],
    }


def test_an_npm_packages_license_file_is_found_next_to_its_package_json(tmp_path):
    inventory = _inventory()
    with_text = "usr/lib/node_modules/npm/node_modules/yallist"
    without = "usr/lib/node_modules/npm/node_modules/bare"
    inventory["artifacts"] += [_npm("yallist", with_text), _npm("bare", without)]
    root = _root(tmp_path)
    for rel, text in (
        (f"{with_text}/package.json", "{}"),
        (f"{with_text}/LICENSE.md", "ISC text\n"),
        (f"{with_text}/NOTICE", "yallist notice\n"),
        (f"{with_text}/index.js", ""),
        (f"{without}/package.json", "{}"),
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    _, out = _run(tmp_path, inventory=inventory)
    text = (out / "THIRD_PARTY_LICENSES.md").read_text()
    assert (
        f"| yallist | 1.0.0 | MIT | /{with_text}/LICENSE.md<br>/{with_text}/NOTICE |"
        in text
    )
    gaps = text.split("## Packages without a license text in this image", 1)[1]
    assert "| npm | bare | 1.0.0 | MIT |" in gaps and "yallist" not in gaps
    assert "yallist notice" in (out / "NOTICE").read_text()


def test_a_notices_file_counts_as_a_notice(tmp_path):
    # PyNvVideoCodec ships its third-party (FFmpeg) notices as licenses/NOTICES.txt.
    inventory = _inventory()
    tok = next(a for a in inventory["artifacts"] if a["name"] == "tokenizers")
    tok["metadata"]["files"].append(
        {"path": "tokenizers-0.23.3.dist-info/licenses/NOTICES.txt"}
    )
    root = _root(tmp_path)
    (root / SITE / "tokenizers-0.23.3.dist-info" / "licenses").mkdir()
    (
        root / SITE / "tokenizers-0.23.3.dist-info" / "licenses" / "NOTICES.txt"
    ).write_text("FFmpeg LGPL\n")
    _, out = _run(tmp_path, inventory=inventory)
    row = _row(out, "tokenizers")
    assert row.endswith("tokenizers-0.23.3.dist-info/licenses/NOTICES.txt |")
    assert "FFmpeg LGPL" in (out / "NOTICE").read_text()


def test_the_gap_list_says_a_declared_license_applies(tmp_path):
    _, out = _run(tmp_path)
    text = " ".join((out / "THIRD_PARTY_LICENSES.md").read_text().split())
    assert "One that shows a declared license is under that license" in text
    assert "EXTRA_NOTICES.md covers the others" in text
    (tmp_path / "bare").mkdir()
    _, out = _run(tmp_path / "bare", extra=False)
    assert (
        "EXTRA_NOTICES.md covers" not in (out / "THIRD_PARTY_LICENSES.md").read_text()
    )


def test_the_notice_header_matches_the_repo_notice(monkeypatch):
    # The image's NOTICE opens like the repository's: same project name and copyright line.
    monkeypatch.setattr(
        sys, "dont_write_bytecode", True
    )  # no __pycache__ in the build context
    spec = importlib.util.spec_from_file_location("make_licenses", MAKE_LICENSES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    repo = (REPO_ROOT / "NOTICE").read_text().splitlines()
    header = mod.PROJECT_HEADER.splitlines()
    assert header[0].split(" (")[0] == repo[0].split(" (")[0]  # Granite.Build
    assert header[1] == repo[1]  # Copyright <years> Granite.Build Authors


def test_packages_without_a_text_are_listed_again(tmp_path):
    _, out = _run(tmp_path)
    text = (out / "THIRD_PARTY_LICENSES.md").read_text()
    gaps = text.split("## Packages without a license text in this image", 1)[1]
    assert "| python | tokenizers | 0.23.3 | not detected |" in gaps
    # Crates have their own section saying the binaries carry no texts.
    assert "anyhow" not in gaps
    assert "bash" not in gaps


def test_notice_collects_the_packages_notice_files(tmp_path):
    _, out = _run(tmp_path)
    notice = (out / "NOTICE").read_text()
    assert notice.startswith(
        "Granite.Build (steps/x/y)\nCopyright 2024-2026 Granite.Build Authors\n"
    )
    assert "Hugging Face notice text" in notice
    assert (
        f"huggingface-hub 2.2.0 (/{SITE}/huggingface_hub-2.2.0.dist-info/licenses/NOTICE)"
        in notice
    )
    assert "glibc notice text" in notice  # a deb's NOTICE under /usr/share/doc
    assert "No package in this image ships a NOTICE file." not in notice
    assert "EXTRA_NOTICES.md adds what a package scan cannot see." in notice


def test_notice_says_so_when_there_is_none(tmp_path):
    inventory = _inventory()
    inventory["artifacts"] = [a for a in inventory["artifacts"] if a["name"] == "bash"]
    proc, out = _run(tmp_path, inventory=inventory, extra=False)
    assert proc.returncode == 0, proc.stderr
    assert (
        "No package in this image ships a NOTICE file." in (out / "NOTICE").read_text()
    )
    assert not (out / "EXTRA_NOTICES.md").exists()
    # Without extra notices, neither file points at an EXTRA_NOTICES.md.
    assert "EXTRA_NOTICES.md" not in (out / "NOTICE").read_text()
    assert "EXTRA_NOTICES.md" not in (out / "THIRD_PARTY_LICENSES.md").read_text()


def test_a_base_images_extra_notices_are_overwritten_not_removed(tmp_path):
    # An image built FROM one with extra notices, and none of its own: the base's
    # EXTRA_NOTICES.md is rewritten in place (removing it would leave an overlay
    # whiteout, which Pyxis cannot apply), and no longer describes the base.
    proc, out = _run(tmp_path, extra=True)
    assert proc.returncode == 0, proc.stderr
    extra = out / "EXTRA_NOTICES.md"
    inode = extra.stat().st_ino
    assert "## FFmpeg" in extra.read_text()
    proc, out = _run(tmp_path, extra=False)
    assert proc.returncode == 0, proc.stderr
    assert extra.stat().st_ino == inode
    text = extra.read_text()
    assert text.startswith("# Extra notices: steps/x/y\n")
    assert "None for this image" in text
    assert "FFmpeg" not in text and "CUDA" not in text
    assert "EXTRA_NOTICES.md" not in (out / "NOTICE").read_text()


@pytest.mark.parametrize("inventory", [{"artifacts": []}, {"packages": []}])
def test_refuses_an_empty_or_foreign_inventory(tmp_path, inventory):
    proc, out = _run(tmp_path, inventory=inventory)
    assert proc.returncode == 2
    assert not out.exists()


def test_pipes_in_a_license_name_do_not_break_the_table(tmp_path):
    inventory = _inventory()
    bash = next(a for a in inventory["artifacts"] if a["name"] == "bash")
    bash["licenses"][0]["spdxExpression"] = "MIT | weird"
    _, out = _run(tmp_path, inventory=inventory)
    row = _row(out, "bash")
    assert row.count(" | ") == 3  # five unescaped pipes: four columns
    assert "MIT \\| weird" in row


# ---- finalize-image.sh ------------------------------------------------------------

_FAKE_SYFT = """#!/bin/sh
echo "$*" > "$FAKE_LOG/syft.args"
env > "$FAKE_LOG/syft.env"
out=""
for a in "$@"; do case "$a" in syft-json=*) out=${a#syft-json=} ;; esac; done
cp "$FAKE_INVENTORY" "$out"
"""


def _build_env(tmp_path, root, inv):
    syft = tmp_path / "syft"
    syft.write_text(_FAKE_SYFT)
    syft.chmod(0o755)
    log = tmp_path / "log"
    log.mkdir()
    env = dict(os.environ)
    env.update(
        GB_IMAGE_SUPPORT=str(LICENSING),
        GB_SYFT=str(syft),
        GB_LICENSES_OUT=str(root / "licenses"),
        GB_SCAN_ROOT=str(root),
        PYTHON=sys.executable,
        FAKE_LOG=str(log),
        FAKE_INVENTORY=str(inv),
    )
    return env, log


def _finalize(tmp_path, *args, inventory=True):
    """Run finalize-image.sh with ``args`` on the fake root, with the fake Syft
    printing the test inventory (or failing, when there is no inventory)."""
    root = _root(tmp_path)
    inv = tmp_path / "inv.json"
    if inventory:
        inv.write_text(json.dumps(_inventory()))
    env, log = _build_env(tmp_path, root, inv)
    proc = subprocess.run(
        ["sh", str(FINALIZE), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, root, log


def test_finalize_writes_licenses(tmp_path):
    proc, root, log = _finalize(tmp_path, "steps/aux/hf-export", "tokenizers", "cuda")
    assert proc.returncode == 0, proc.stderr
    args = (log / "syft.args").read_text()
    tokens = args.split()
    assert tokens[:2] == ["scan", f"dir:{root}"]
    assert "-q" in tokens and any(t.startswith("syft-json=") for t in tokens)
    assert (
        "--override-default-catalogers image" in args
    )  # installed packages, not lockfiles
    for path in ("proc", "sys", "dev", "run", "tmp", "licenses"):
        assert f"--exclude ./{path}/**" in args
    syft_env = (log / "syft.env").read_text()
    assert "SYFT_CHECK_FOR_APP_UPDATE=false" in syft_env
    cache = re.search(r"^SYFT_CACHE_DIR=(.*)$", syft_env, re.M).group(1)
    assert not os.path.exists(cache), "the inventory and Syft's cache are removed"
    out = root / "licenses"
    assert sorted(os.listdir(out)) == [
        "EXTRA_NOTICES.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_LICENSES.md",
    ]
    extra = (out / "EXTRA_NOTICES.md").read_text()
    assert extra.startswith("# Extra notices: steps/aux/hf-export\n")
    bodies = [
        (LICENSING / "notices" / f"{n}.md").read_text().strip()
        for n in ("tokenizers", "cuda")
    ]
    assert extra.index(bodies[0]) < extra.index(bodies[1])
    assert (
        "# Third-party software in steps/aux/hf-export"
        in (out / "THIRD_PARTY_LICENSES.md").read_text()
    )


def test_finalize_overwrites_a_base_images_licenses_in_place(tmp_path):
    # An eval family image builds FROM a base that has /licenses. Removing the
    # directory would leave an overlay whiteout in the family's layer, which Pyxis
    # cannot apply: the step overwrites the base's files instead.
    root = _root(tmp_path)
    base = root / "licenses"
    base.mkdir()
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", "EXTRA_NOTICES.md"):
        (base / name).write_text("the base's\n")
    inode = base.stat().st_ino
    proc, _, _ = _finalize(tmp_path, "steps/eval/x/images/gpu", "tokenizers")
    assert proc.returncode == 0, proc.stderr
    assert base.stat().st_ino == inode, "the directory is kept, not recreated"
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md", "EXTRA_NOTICES.md"):
        assert (base / name).read_text() != "the base's\n", name
    assert "steps/eval/x/images/gpu" in (base / "THIRD_PARTY_LICENSES.md").read_text()


def test_finalize_needs_the_images_notices(tmp_path):
    proc, _, log = _finalize(tmp_path, "steps/x", "tokenizers", "no-such-image")
    assert proc.returncode == 1
    assert "add steps/scripts/image-support/notices/no-such-image.md" in proc.stderr
    assert not (log / "syft.args").exists()


def test_finalize_fails_when_syft_fails(tmp_path):
    # No inventory for the fake Syft to copy: it exits 1.
    proc, root, _ = _finalize(tmp_path, "steps/x", "tokenizers", inventory=False)
    assert proc.returncode != 0
    assert not (root / "licenses").exists()


# ---- the images ------------------------------------------------------------------

# The Syft the SBOM step scans published images with (steps/scripts/publish-sbom.sh,
# #949). The /licenses scan uses the same pin, so a package's license in /licenses and
# in the image's attached SBOM come from the same Syft.
_SYFT_PIN_MATCH = re.search(
    r"^SYFT_PIN=(ghcr\.io/anchore/syft:v[0-9.]+@sha256:[0-9a-f]{64})$",
    (REPO_ROOT / "steps" / "scripts" / "publish-sbom.sh").read_text(),
    re.M,
)
assert _SYFT_PIN_MATCH, "no SYFT_PIN in steps/scripts/publish-sbom.sh"
_SYFT_PIN = _SYFT_PIN_MATCH.group(1)
_CALL = re.compile(
    r"sh /tmp/gb-image-support/finalize-image\.sh (\S+)((?: [\w.-]+)+)$", re.M
)

# Every image published to quay.io/granitebuild (#948): each must write /licenses.
_EVAL_CPU = (
    "bfcl",
    "bird",
    "ifbench",
    "judged",
    "nemoskills",
    "officeqa",
    "swebench",
    "tau",
)
_EVAL_GPU = _EVAL_CPU + ("lmeval", "mcpmark", "olmes", "tbench")
PUBLISHED = sorted(
    [f"steps/eval/{f}/Dockerfile.cpu" for f in _EVAL_CPU]
    + [f"steps/eval/{f}/Dockerfile.gpu" for f in _EVAL_GPU]
    + [
        "steps/eval/images/base/cpu/Dockerfile",
        "steps/eval/images/base/gpu/Dockerfile",
        "steps/train/distill/images/cpu/Dockerfile",
        "steps/train/distill/images/gpu/Dockerfile",
        "steps/train/lm-engine/Dockerfile.gpu",
        "steps/train/fms-hf-tuning/skypilot/Dockerfile",
        "steps/train/hf-peft-sft/skypilot/Dockerfile",
        "steps/train/openinstruct-sft/skypilot/Dockerfile",
        "steps/train/openinstruct-rl/skypilot/Dockerfile",
        "steps/aux/hf-export/skypilot/Dockerfile",
        "autotunex/docker/cuda-base/Dockerfile",
    ]
)


def _notices(call: tuple[str, str]) -> list[str]:
    return call[1].split()


def _instructions(text: str) -> list[str]:
    """The Dockerfile's instructions, continuation lines joined, comments dropped."""
    out, cur = [], ""
    for line in text.splitlines():
        if not cur and (not line.strip() or line.lstrip().startswith("#")):
            continue
        cur += line.rstrip("\\") + "\n"
        if not line.endswith("\\"):
            out.append(cur)
            cur = ""
    return out


def _dockerfiles() -> list[pathlib.Path]:
    found = []
    for base in ("steps", "autotunex"):
        for path in sorted((REPO_ROOT / base).rglob("Dockerfile*")):
            if path.is_file() and "finalize-image.sh" in path.read_text():
                found.append(path)
    return found


def test_syft_pin_is_the_sbom_pin():
    # Bump Syft in publish-sbom.sh and every image's `FROM ... AS syft` together.
    assert _SYFT_PIN.startswith("ghcr.io/anchore/syft:v")
    for dockerfile in _dockerfiles():
        pins = re.findall(
            r"^FROM (ghcr\.io/anchore/syft:\S+) AS syft$", dockerfile.read_text(), re.M
        )
        assert pins == [
            _SYFT_PIN
        ], f"{dockerfile.relative_to(REPO_ROOT)}: {pins} != publish-sbom.sh's {_SYFT_PIN}"


def test_image_support_license_is_the_repo_license():
    # A copy, not a symlink: docker does not follow a symlink out of a build context.
    assert not (LICENSING / "LICENSE").is_symlink()
    assert (LICENSING / "LICENSE").read_bytes() == (REPO_ROOT / "LICENSE").read_bytes()


def test_every_published_image_writes_licenses():
    assert len(PUBLISHED) == 31
    assert sorted(str(p.relative_to(REPO_ROOT)) for p in _dockerfiles()) == PUBLISHED


# The repo's other Dockerfiles, none published to quay.io/granitebuild. A new
# Dockerfile goes in PUBLISHED (and writes /licenses) or here, with the reason.
UNPUBLISHED = {
    "Dockerfile": "gbserver, pushed to an internal registry only",
    "Dockerfile.monitoring": "the gbserver sidecar, likewise",
    "autotunex/Dockerfile": "autotunex app, built locally (:local)",
    "autotunex/Dockerfile.aio": "autotunex all-in-one, built locally",
    "autotunex/src/api-bridge/Dockerfile": "autotunex component, built locally",
    "autotunex/src/ux/Dockerfile": "autotunex component, built locally",
    "steps/eval/eval-example/skypilot/Dockerfile": "a template, kept unpublished",
}


def _all_dockerfiles() -> list[str]:
    found = []
    for path in REPO_ROOT.rglob("Dockerfile*"):
        rel = path.relative_to(REPO_ROOT)
        if (
            not path.is_file()
            or path.name.endswith(".dockerignore")
            or rel.parts[0] == "test-data"  # test fixtures, never published
            or any(p.startswith(".") or p == "node_modules" for p in rel.parts)
        ):
            continue
        found.append(str(rel))
    return sorted(found)


def test_every_dockerfile_is_published_or_listed_as_not():
    assert sorted(set(PUBLISHED) | set(UNPUBLISHED)) == _all_dockerfiles()
    assert not set(PUBLISHED) & set(UNPUBLISHED)


def test_no_published_image_keeps_a_uv_cache():
    # uv writes ~/.cache/uv unless told not to. An eval family image inherits the
    # eval bases' UV_NO_CACHE=1; autotunex's base passes --no-cache to each uv command.
    def no_cache_env(path):
        return re.search(r"^\s*(ENV\s+)?UV_NO_CACHE=1\b", path.read_text(), re.M)

    for rel in PUBLISHED:
        path = REPO_ROOT / rel
        text = path.read_text()
        if re.search(r"^FROM \$\{EVAL_BASE\}", text, re.M):
            for k in ("cpu", "gpu"):
                base = REPO_ROOT / f"steps/eval/images/base/{k}/Dockerfile"
                assert no_cache_env(base), f"{base.relative_to(REPO_ROOT)}"
        elif rel.startswith("autotunex/"):
            for cmd in re.findall(r"\buv (?:export|pip install|sync)\b[^\n]*", text):
                assert "--no-cache" in cmd, f"{rel}: {cmd}"
        else:
            assert no_cache_env(path), f"{rel}: set UV_NO_CACHE=1"


@pytest.mark.parametrize(
    "dockerfile", _dockerfiles(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_dockerfile_wiring(dockerfile):
    text = dockerfile.read_text()
    calls = _CALL.findall(text)
    assert len(calls) == 1, "one /licenses step, in the final stage"
    for name in _notices(calls[0]):
        assert (LICENSING / "notices" / f"{name}.md").is_file(), name
    assert f"FROM {_SYFT_PIN} AS syft" in text
    assert "--mount=type=bind,from=syft,source=/syft,target=/tmp/gb-syft" in text
    assert "--mount=type=bind,from=image-support,target=/tmp/gb-image-support" in text
    # uv is used at build time only: mounted, never copied into the image.
    assert not re.search(
        r"^COPY\b.*/uvx?(\s|$)", text, re.M
    ), "the image must not ship uv; mount it"
    for ins in _instructions(text):
        runs_uv = re.search(
            r"(^|[\s;&|(])(uv (venv|pip|sync|run|python|export|tool|add|lock|build)|uvx)\b",
            ins,
        )
        runs_uv = runs_uv or "extras.sh" in ins
        if (
            ins.startswith("RUN ")
            and runs_uv
            and "pip install --no-cache-dir uv==" not in ins
        ):
            assert "--mount=type=bind,from=uv,source=/,target=/tmp/gb-uv" in ins, ins
            assert "export PATH=/tmp/gb-uv:$PATH" in ins, ins
    assert 'LABEL org.opencontainers.image.licenses="Apache-2.0"' in text
    # It scans what is installed, so nothing but metadata may follow it in its stage.
    after = text[text.index("finalize-image.sh " + calls[0][0]) :]
    assert not re.search(
        r"^\s*(RUN|COPY|ADD)\b", after, re.M
    ), "a later RUN/COPY/ADD escapes the scan"
    assert after.count("\nFROM ") == 0, "the /licenses step must be in the final stage"


def test_global_args_come_before_the_first_from():
    # `FROM ${X}` reads only an ARG declared before the first FROM; one after it is
    # scoped to that stage, and the FROM expands to nothing.
    for path in PUBLISHED:
        text = (REPO_ROOT / path).read_text()
        first = re.search(r"^FROM ", text, re.M).start()
        globals_ = set(re.findall(r"^ARG (\w+)", text[:first], re.M))
        for var in re.findall(r"^FROM \$\{?(\w+)", text, re.M):
            assert (
                var in globals_
            ), f"{path}: FROM ${{{var}}} needs ARG {var} before the first FROM"


def test_the_notices_do_not_name_uv():
    # uv is not in the images, so their notices say nothing about it (paths such as
    # /opt/uv-python are only paths).
    for path in (LICENSING / "notices").glob("*.md"):
        assert not re.search(
            r"(?<![\w/-])uvx?(?![\w/-])", path.read_text(), re.I
        ), path.name


def test_every_notices_file_is_used():
    used = {
        n
        for p in _dockerfiles()
        for c in _CALL.findall(p.read_text())
        for n in _notices(c)
    }
    present = {p.stem for p in (LICENSING / "notices").glob("*.md")}
    assert present <= used, f"unused notices: {sorted(present - used)}"


# ---- the Makefiles ---------------------------------------------------------------

# Each make target that builds a published image, and the Dockerfiles it builds. `make
# -n` prints the build commands without running them (nothing is built or pushed).
_BUILDS = [
    (
        "steps/aux/hf-export/skypilot",
        ["image"],
        ["steps/aux/hf-export/skypilot/Dockerfile"],
    ),
    *[
        (
            f"steps/train/{s}/skypilot",
            ["image"],
            [f"steps/train/{s}/skypilot/Dockerfile"],
        )
        for s in ("fms-hf-tuning", "hf-peft-sft", "openinstruct-sft", "openinstruct-rl")
    ],
    (
        "steps/eval",
        ["image-base-gpu", "image-base-cpu"]
        + [f"image-{f}" for f in _EVAL_GPU]
        + [f"image-cpu-{f}" for f in _EVAL_CPU],
        [
            "steps/eval/images/base/gpu/Dockerfile",
            "steps/eval/images/base/cpu/Dockerfile",
        ]
        + [f"steps/eval/{f}/Dockerfile.gpu" for f in _EVAL_GPU]
        + [f"steps/eval/{f}/Dockerfile.cpu" for f in _EVAL_CPU],
    ),
    (
        "steps/train/distill",
        ["image-gpu", "image-cpu"],
        [
            "steps/train/distill/images/gpu/Dockerfile",
            "steps/train/distill/images/cpu/Dockerfile",
        ],
    ),
    ("steps/train/lm-engine", ["image"], ["steps/train/lm-engine/Dockerfile.gpu"]),
    ("autotunex", ["publish-base-image"], ["autotunex/docker/cuda-base/Dockerfile"]),
]


def test_the_makefile_builds_cover_every_published_image():
    assert sorted(f for _, _, files in _BUILDS for f in files) == PUBLISHED


@pytest.mark.parametrize(
    "directory, targets, dockerfiles", _BUILDS, ids=[b[0] for b in _BUILDS]
)
def test_every_build_passes_the_image_support_context(directory, targets, dockerfiles):
    cwd = REPO_ROOT / directory
    proc = subprocess.run(
        [
            "make",
            "-n",
            *targets,
            "REGISTRY=registry.example.com/org",
            "IMAGE_VERSION=t",
            "DOCKER=podman",
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    builds = [
        line
        for line in proc.stdout.splitlines()
        if re.match(r"\s*(podman|docker) build ", line)
    ]
    built = []
    for line in builds:
        # The absolute steps/scripts/image-support, whichever directory make runs in.
        assert f"--build-context image-support={LICENSING} " in line, line
        built.append(
            str(
                (cwd / re.search(r" -f (\S+)", line).group(1))
                .resolve()
                .relative_to(REPO_ROOT)
            )
        )
    assert sorted(built) == sorted(dockerfiles)

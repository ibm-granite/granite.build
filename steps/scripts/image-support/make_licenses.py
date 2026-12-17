#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Write an image's /licenses directory from a Syft inventory of that image.

Run inside the image's final build stage, after everything is installed::

    syft scan dir:/ -o syft-json=/tmp/inv.json ...
    python3 -I make_licenses.py /tmp/inv.json /licenses \\
        --image steps/aux/hf-export --license /tmp/gb-image-support/LICENSE \\
        --extra-notices /tmp/gb-image-support/notices/tokenizers.md \\
        --extra-notices /tmp/gb-image-support/notices/python-build-standalone.md

It writes, into OUTDIR:

* ``LICENSE``: the project's Apache-2.0 license (a copy of ``--license``).
* ``NOTICE``: the project header, then the NOTICE file of every package that ships one
  (Apache-2.0 section 4(d) asks for those to be passed on).
* ``THIRD_PARTY_LICENSES.md``: every package Syft found (name, version, ecosystem,
  declared license, and where the license text is in this image), then the packages
  with no license Syft could read, so a reader sees the gaps instead of a silent omission.
* ``EXTRA_NOTICES.md``: the ``--extra-notices`` files, in order, under one heading: the
  hand-kept notes for what a scan cannot see (a binary bundled inside a wheel, a
  vendor's container license). Each file is a few ``##`` sections that several images
  can share.

License texts are not copied: the packages already ship them (``*.dist-info/licenses``,
``/usr/share/doc/<pkg>/copyright``), and THIRD_PARTY_LICENSES.md points at them.

Stdlib only, so it runs with whichever Python 3.9+ the image has. ``--root`` is where
the scanned filesystem is mounted (``/`` in a build; a directory in the tests): the
paths in the inventory are read relative to it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import textwrap
from collections import defaultdict

PROJECT_HEADER = """\
Granite.Build ({image})
Copyright 2024-2026 Granite.Build Authors

This image is distributed under the Apache License, Version 2.0 (see LICENSE).
It contains third-party software under their own licenses: THIRD_PARTY_LICENSES.md
lists each package, its license and where its license text is in this image{extra}

Below are the NOTICE files shipped by those packages, passed on as Apache License
Section 4(d) requires.
"""

# The sentence PROJECT_HEADER ends with when the image has an EXTRA_NOTICES.md.
EXTRA_SENTENCE = ", and\nEXTRA_NOTICES.md adds what a package scan cannot see."
# EXTRA_NOTICES.md for an image without extra notices whose base had some.
NO_EXTRA_NOTICES = """# Extra notices: {image}

None for this image: NOTICE and THIRD_PARTY_LICENSES.md cover it.
"""

EXTRA_HEADER = (
    "Kept by hand in the granite.build repository, in {notices_dir}/ ({sources}), for "
    "what the package scan behind THIRD_PARTY_LICENSES.md cannot see or name."
)
NOTICES_DIR = "steps/scripts/image-support/notices"

# Ecosystems, in the order THIRD_PARTY_LICENSES.md lists them, with a heading each.
# Anything else Syft reports is listed under its own type name after these.
ECOSYSTEMS = {
    "deb": "Debian / Ubuntu packages",
    "rpm": "RPM packages",
    "apk": "Alpine packages",
    "python": "Python packages",
    "rust-crate": "Rust crates compiled into binaries",
    "go-module": "Go modules compiled into binaries",
    "npm": "npm packages",
    "java-archive": "Java archives",
    "binary": "Binaries recognised by signature",
}
# Compiled into binaries, which carry the package list but no license texts: these
# get their own section and are not counted as packages without a license text.
TEXTLESS_TYPES = ("rust-crate", "go-module")

# A file whose basename looks like a license text or a NOTICE (LICENSE, LICENSES.txt,
# COPYING, NOTICE.md, NOTICES.txt, ...).
LICENSE_FILE_RE = re.compile(
    r"^(licen[cs]es?|copying|copyright|notices?)([._-].*)?$", re.IGNORECASE
)
NOTICE_FILE_RE = re.compile(r"^notices?([._-].*)?$", re.IGNORECASE)
# NOTICE files larger than this are referenced, not inlined (a corrupt or generated one
# must not bloat the image's NOTICE).
MAX_NOTICE_BYTES = 256 * 1024


def _license_names(artifact: dict) -> list[str]:
    """The declared licenses, as SPDX expressions where Syft resolved them.

    Syft records an unrecognised license text as ``sha256:<digest>`` (type
    "concluded"); that says nothing to a reader, so it is dropped here and the package
    counts as having no readable license unless something else names one.
    """
    names: list[str] = []
    for lic in artifact.get("licenses") or []:
        name = (lic.get("spdxExpression") or lic.get("value") or "").strip()
        # sha256: an unrecognised text; UNKNOWN: old packaging tools' placeholder for
        # "no license given". Neither names a license.
        if not name or name.startswith("sha256:") or name.upper() == "UNKNOWN":
            continue
        if name not in names:
            names.append(name)
    return names


def _abs(path: str) -> str:
    """An absolute path in the image. A ``dir:/`` scan records paths without the
    leading slash (``usr/share/doc/...``); an image scan records them with it."""
    return "/" + path.lstrip("/") if path else ""


def _join(root: str, path: str) -> str:
    return os.path.join(root, path.lstrip("/"))


def _site_from_locations(artifact: dict) -> str:
    """The site-packages directory a Python package's own ``*.dist-info`` is in, from
    where Syft found it, for when its metadata does not name it."""
    for loc in artifact.get("locations") or []:
        parts = _abs(loc.get("path") or "").split("/")
        for i, part in enumerate(parts):
            if part.endswith(".dist-info"):
                return "/".join(parts[:i])
    return ""


def _license_files(artifact: dict) -> list[str]:
    """Paths, inside the image, of the package's own license texts."""
    paths: list[str] = []

    def add(path: str) -> None:
        path = _abs(path)
        if path and path not in paths:
            paths.append(path)

    for lic in artifact.get("licenses") or []:
        for loc in lic.get("locations") or []:
            path = loc.get("path") or ""
            # A wheel's METADATA carries the License field, not the text; prefer the files.
            if LICENSE_FILE_RE.match(os.path.basename(path)):
                add(path)
    meta = artifact.get("metadata") or {}
    if artifact.get("type") == "python":
        site = _abs(meta.get("sitePackagesRootPath") or "") or _site_from_locations(
            artifact
        )
        for entry in meta.get("files") or []:
            rel = entry.get("path") or ""
            parts = rel.split("/")
            # Only the dist-info directory: a package's own LICENSE under it, or the
            # PEP 639 licenses/ subdirectory. Files elsewhere are source, not notices.
            if not parts[0].endswith(".dist-info") or len(parts) < 2:
                continue
            if parts[1] == "licenses" or LICENSE_FILE_RE.match(parts[-1]):
                if site:
                    add(os.path.normpath(os.path.join(site, rel)))
    for loc in artifact.get("locations") or []:
        path = loc.get("path") or ""
        if LICENSE_FILE_RE.match(os.path.basename(path)):
            add(path)
    return paths


def _beside_manifest(artifact: dict, root: str) -> list[str]:
    """An npm package's license files, next to its package.json. Syft takes the license
    from package.json's ``license`` field and records no license file for it."""
    if artifact.get("type") != "npm":
        return []
    paths: list[str] = []
    for loc in artifact.get("locations") or []:
        path = _abs(loc.get("path") or "")
        if os.path.basename(path) != "package.json":
            continue
        folder = os.path.dirname(path)
        try:
            names = sorted(os.listdir(_join(root, folder)))
        except OSError:
            continue
        for name in names:
            if LICENSE_FILE_RE.match(name) and os.path.join(folder, name) not in paths:
                paths.append(os.path.join(folder, name))
    return paths


def _notice_files(artifact: dict, license_files: list[str]) -> list[str]:
    paths = [p for p in license_files if NOTICE_FILE_RE.match(os.path.basename(p))]
    if artifact.get("type") == "deb":
        for entry in (artifact.get("metadata") or {}).get("files") or []:
            path = _abs(entry.get("path") or "")
            if path.startswith("/usr/share/doc/") and NOTICE_FILE_RE.match(
                os.path.basename(path)
            ):
                if path not in paths:
                    paths.append(path)
    return paths


def _where(artifact: dict) -> list[str]:
    """Where the package was found, for packages with no license text of their own."""
    return sorted(
        {_abs(loc.get("path") or "") for loc in artifact.get("locations") or []} - {""}
    )


def _md(text: str) -> str:
    """One table cell: no pipes or newlines."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def load_packages(inventory: dict, root: str, exclude: tuple[str, ...]) -> list[dict]:
    """The inventory's packages, one row per (type, name, version)."""
    rows: dict[tuple[str, str, str], dict] = {}
    for art in inventory.get("artifacts") or []:
        where = _where(art)
        if where and all(
            any(p == e or p.startswith(e.rstrip("/") + "/") for e in exclude)
            for p in where
        ):
            continue
        key = (
            art.get("type") or "unknown",
            art.get("name") or "",
            art.get("version") or "",
        )
        row = rows.setdefault(
            key,
            {
                "type": key[0],
                "name": key[1],
                "version": key[2],
                "licenses": [],
                "files": [],
                "notices": [],
                "where": [],
            },
        )
        candidates = _license_files(art)
        candidates += [p for p in _beside_manifest(art, root) if p not in candidates]
        lic_files = [p for p in candidates if os.path.isfile(_join(root, p))]
        for field, values in (
            ("licenses", _license_names(art)),
            ("files", lic_files),
            (
                "notices",
                [
                    p
                    for p in _notice_files(art, lic_files)
                    if os.path.isfile(_join(root, p))
                ],
            ),
            ("where", where),
        ):
            for value in values:
                if value not in row[field]:
                    row[field].append(value)
    for row in rows.values():
        row["where"].sort()  # merged from several artifacts; sorted, so builds agree
    order = {t: i for i, t in enumerate(ECOSYSTEMS)}
    return sorted(
        rows.values(),
        key=lambda r: (
            order.get(r["type"], len(order)),
            r["type"],
            r["name"].lower(),
            r["name"],
            r["version"],
        ),
    )


def _without_text(packages: list[dict]) -> list[dict]:
    """Packages with no license text of their own, besides compiled-in crates and modules."""
    return [r for r in packages if not r["files"] and r["type"] not in TEXTLESS_TYPES]


def render_third_party(packages: list[dict], image: str, has_extra: bool) -> str:
    """THIRD_PARTY_LICENSES.md: every package, its license and its license text."""
    out = [
        f"# Third-party software in {image}",
        "",
        "Generated at image build time from a Syft scan of the image's filesystem",
        "(steps/scripts/image-support/make_licenses.py in the granite.build repository).",
        "The license is the one the package declares: an SPDX identifier where Syft could",
        "map it, otherwise the package's own wording (e.g. `Apache 2.0`). A Debian or",
        "Ubuntu package lists every license its copyright file names, separated by `;`,",
        "usually because different files are under different licenses; the copyright file",
        "says which. The license text is the file in this image that carries it. Packages",
        "with no license text of their own are listed again at the end.",
    ]
    if has_extra:
        out += [
            "",
            "EXTRA_NOTICES.md, next to this file, covers what the scan cannot see.",
        ]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for pkg in packages:
        by_type[pkg["type"]].append(pkg)
    out += ["", "| Ecosystem | Packages |", "|---|---|"]
    out += [f"| {ECOSYSTEMS.get(t, t)} | {len(rows)} |" for t, rows in by_type.items()]
    for etype, rows in by_type.items():
        out += ["", f"## {ECOSYSTEMS.get(etype, etype)}", ""]
        if etype in TEXTLESS_TYPES:
            out += [
                "Compiled into the binaries named in the last column. The binaries carry the",
                "crate or module list but not the license texts.",
                "",
                "| Package | Version | License | Compiled into |",
                "|---|---|---|---|",
            ]
            for r in rows:
                lic = "; ".join(r["licenses"]) or "not recorded"
                out.append(
                    f"| {_md(r['name'])} | {_md(r['version'])} | {_md(lic)} | {_md(', '.join(r['where']))} |"
                )
            continue
        out += [
            "| Package | Version | License | License text in this image |",
            "|---|---|---|---|",
        ]
        for r in rows:
            lic = "; ".join(r["licenses"]) or (
                "see license text" if r["files"] else "not detected"
            )
            text = "<br>".join(_md(f) for f in r["files"]) or "none"
            out.append(
                f"| {_md(r['name'])} | {_md(r['version'])} | {_md(lic)} | {text} |"
            )
    # Crates and modules have their own section, which already says they carry no text.
    missing = _without_text(packages)
    if missing:
        out += [
            "",
            "## Packages without a license text in this image",
            "",
            "Syft found these but no license file of their own. One that shows a declared",
            "license is under that license, as its upstream project publishes it.",
        ]
        if has_extra:
            out += [
                "EXTRA_NOTICES.md covers the others, and some of these in more detail."
            ]
        out += [
            "",
            "| Ecosystem | Package | Version | License | Found at |",
            "|---|---|---|---|---|",
        ]
        for r in missing:
            lic = "; ".join(r["licenses"]) or "not detected"
            out.append(
                f"| {_md(r['type'])} | {_md(r['name'])} | {_md(r['version'])} | {_md(lic)} | {_md(', '.join(r['where']))} |"
            )
    return "\n".join(out) + "\n"


def render_notice(packages: list[dict], image: str, root: str, has_extra: bool) -> str:
    """NOTICE: the project's notice, then every NOTICE file the packages ship."""
    out = [
        PROJECT_HEADER.format(image=image, extra=EXTRA_SENTENCE if has_extra else ".")
    ]
    seen: set[str] = set()
    for pkg in packages:
        for path in pkg["notices"]:
            if path in seen:
                continue
            seen.add(path)
            full = _join(root, path)
            title = f"{pkg['name']} {pkg['version']} ({path})"
            out += ["=" * 72, title, "=" * 72]
            if os.path.getsize(full) > MAX_NOTICE_BYTES:
                out += [f"(over {MAX_NOTICE_BYTES // 1024} KiB; read it at {path})", ""]
                continue
            with open(full, encoding="utf-8", errors="replace") as f:
                out += [f.read().rstrip("\n"), ""]
    if not seen:
        out += ["No package in this image ships a NOTICE file.", ""]
    return "\n".join(out)


def render_extra_notices(paths: list[str], image: str) -> str:
    """EXTRA_NOTICES.md: a short introduction, then each hand-kept notices file."""
    sources = ", ".join(os.path.basename(p) for p in paths)
    intro = textwrap.fill(
        EXTRA_HEADER.format(notices_dir=NOTICES_DIR, sources=sources), 88
    )
    parts = [f"# Extra notices: {image}\n\n{intro}\n"]
    for path in paths:
        with open(path, encoding="utf-8") as f:
            parts.append(f.read().strip() + "\n")
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n", maxsplit=1)[0]
    )
    ap.add_argument("inventory", help="Syft JSON (syft scan ... -o syft-json)")
    ap.add_argument("outdir", help="directory to write (created; e.g. /licenses)")
    ap.add_argument(
        "--image",
        required=True,
        help="image name for the headers, e.g. steps/aux/hf-export",
    )
    ap.add_argument(
        "--license", required=True, help="the project's LICENSE file to copy"
    )
    ap.add_argument(
        "--extra-notices",
        action="append",
        default=[],
        help="a hand-kept notices file (## sections) for EXTRA_NOTICES.md (repeatable)",
    )
    ap.add_argument(
        "--root", default="/", help="where the scanned filesystem is (default /)"
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="skip packages found only under this path (repeatable)",
    )
    args = ap.parse_args(argv)

    with open(args.inventory, encoding="utf-8") as f:
        inventory = json.load(f)
    if "artifacts" not in inventory:
        print(
            f"make_licenses: {args.inventory} is not a syft-json inventory (no 'artifacts')",
            file=sys.stderr,
        )
        return 2
    exclude = tuple(_abs(p) for p in [args.outdir] + args.exclude)
    packages = load_packages(inventory, args.root, exclude)
    if not packages:
        print(
            "make_licenses: the inventory lists no packages; refusing to write an empty list",
            file=sys.stderr,
        )
        return 2

    os.makedirs(args.outdir, exist_ok=True)
    shutil.copyfile(args.license, os.path.join(args.outdir, "LICENSE"))
    has_extra = bool(args.extra_notices)
    extra_path = os.path.join(args.outdir, "EXTRA_NOTICES.md")
    if has_extra:
        with open(extra_path, "w", encoding="utf-8") as f:
            f.write(render_extra_notices(args.extra_notices, args.image))
    elif os.path.exists(extra_path):
        # One left from a base image would describe the base. Overwritten, not removed:
        # removing a file a lower layer ships writes an overlay whiteout, which Pyxis
        # cannot apply (see finalize-image.sh).
        with open(extra_path, "w", encoding="utf-8") as f:
            f.write(NO_EXTRA_NOTICES.format(image=args.image))
    for name, text in (
        (
            "THIRD_PARTY_LICENSES.md",
            render_third_party(packages, args.image, has_extra),
        ),
        ("NOTICE", render_notice(packages, args.image, args.root, has_extra)),
    ):
        with open(os.path.join(args.outdir, name), "w", encoding="utf-8") as f:
            f.write(text)
    for name in os.listdir(args.outdir):
        os.chmod(os.path.join(args.outdir, name), 0o644)
    os.chmod(args.outdir, 0o755)
    counts: dict[str, int] = defaultdict(int)
    for pkg in packages:
        counts[pkg["type"]] += 1
    summary = ", ".join(f"{n} {t}" for t, n in counts.items())
    no_text = len(_without_text(packages))
    print(
        f"make_licenses: {args.outdir}: {len(packages)} packages ({summary}); "
        f"{no_text} without a license text, besides compiled-in crates and modules"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

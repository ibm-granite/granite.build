# SPDX-License-Identifier: Apache-2.0

"""Compile a trainer image's post-lock packages into a hashed requirements file.

The openinstruct-sft and openinstruct-rl images install upstream Open-Instruct's
frozen lock (``uv sync --frozen``), then a few packages on top of it: security
fixes and, for SFT, clearml. This script turns a step's
``requirements-overrides.in`` (those direct pins, one ``name==version`` a line)
into ``requirements-overrides.txt``: every package whose version then differs
from the lock, or that the lock lacks, pinned and hashed. The Dockerfile installs
that file with ``uv pip install --no-deps --require-hashes``, so nothing outside
the lock is installed unhashed, and no resolver runs at image build time.

How the delta is found: the lock is exported for the image's platform (linux
x86_64, Python 3.12), every locked package is required at its locked version
except those the ``.in`` file pins, and the whole set is resolved together with
the ``.in`` pins and upstream's ``override-dependencies``. A resolution failure
means a pin needs a newer version of a locked package: add that package to the
``.in`` file at the lowest version that resolves, and run the script again. The
packages the resolution picks at a version other than the lock's (or that the
lock lacks) are the delta. Packages published only as sdists cannot be read
without building them, so they are left out of the check and named on stderr
(their requirements are the lock's, unchanged).

Needs ``uv``, ``packaging`` (to evaluate the lock's markers) and network access to
GitHub (the lock) and PyPI.

CONTRACT
  compile_overrides.py --commit <open-instruct sha> --in <file.in> --out <file.txt>
      [--without <locked package> ...]
  --without: a locked package the Dockerfile uninstalls (SFT: vllm), left out of
  the environment.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.request

try:
    from packaging.markers import Marker
except ImportError:  # pragma: no cover - the message is the point
    sys.exit("compile_overrides: needs the 'packaging' module (pip install packaging)")

_RAW = "https://raw.githubusercontent.com/allenai/open-instruct/{commit}/{name}"
_PLATFORM = "x86_64-manylinux_2_31"
_PYTHON = "3.12"
_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)\s*(?:;\s*(.*?))?\s*\\?$")


def canonical(name: str) -> str:
    """The PEP 503 name: lower case, runs of ``-_.`` as one ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


# The image's interpreter, as PEP 508 marker variables.
_ENV = {
    "implementation_name": "cpython",
    "implementation_version": f"{_PYTHON}.0",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "platform_release": "",
    "platform_system": "Linux",
    "platform_version": "",
    "python_full_version": f"{_PYTHON}.0",
    "python_version": _PYTHON,
    "sys_platform": "linux",
    "extra": "",
}


def x86_linux(marker: str) -> bool:
    """Whether an exported line's marker holds on linux x86_64 and ``_PYTHON``."""
    return not marker or Marker(marker).evaluate(_ENV)


def read_pins(path: pathlib.Path) -> dict[str, str]:
    """``name==version`` lines of a requirements file (comments allowed)."""
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = _PIN.match(line)
        if not m:
            sys.exit(f"compile_overrides: {path}: not a name==version pin: {line!r}")
        pins[canonical(m[1])] = m[2]
    return pins


def locked(export: str) -> dict[str, str]:
    """The exported lock's version of each package on linux x86_64."""
    out: dict[str, str] = {}
    for line in export.splitlines():
        m = _PIN.match(line.strip())
        if m and x86_linux(m[3] or ""):
            out.setdefault(canonical(m[1]), m[2])
    return out


def uv(*args: str, cwd: pathlib.Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["uv", *args], cwd=cwd, capture_output=True, text=True, check=False
    )


def compile_env(tmp: pathlib.Path, reqs: list[str], overrides: list[str]) -> str:
    """Resolve ``reqs``; return uv's error text, or "" on success."""
    (tmp / "env.in").write_text("".join(f"{r}\n" for r in reqs))
    (tmp / "overrides.txt").write_text("".join(f"{o}\n" for o in overrides))
    p = uv(
        "pip", "compile", "env.in", "--override", "overrides.txt",
        "--python-version", _PYTHON, "--python-platform", _PLATFORM,
        "--no-build", "--no-header", "--no-annotate", "-q", "-o", "env.txt",
        "--extra-index-url", _TORCH_INDEX, "--index-strategy", "unsafe-best-match",
        cwd=tmp,
    )  # fmt: skip
    return "" if p.returncode == 0 else (p.stderr or p.stdout)


def hash_delta(tmp: pathlib.Path, delta: dict[str, str]) -> str:
    """Hash ``delta``'s pins from PyPI; return the requirements text.

    PyPI only, the index the Dockerfile installs from: hashes taken from the
    PyTorch index could name files the image build never downloads.
    """
    (tmp / "delta.in").write_text("".join(f"{n}=={v}\n" for n, v in delta.items()))
    p = uv(
        "pip", "compile", "delta.in", "--no-deps", "--generate-hashes",
        "--python-version", _PYTHON, "--python-platform", _PLATFORM,
        "--no-header", "--no-annotate", "-q", "-o", "delta.txt",
        cwd=tmp,
    )  # fmt: skip
    if p.returncode != 0:
        local = [f"{n}=={v}" for n, v in delta.items() if "+" in v]
        why = (
            f" {', '.join(local)} carries a local version, from the PyTorch index;"
            " the overrides are hashed from PyPI, which the Dockerfile installs from."
            if local
            else ""
        )
        sys.exit(f"compile_overrides: hashing failed.{why}\n{p.stderr}")
    return (tmp / "delta.txt").read_text()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", required=True)
    ap.add_argument("--in", dest="src", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--without", action="append", default=[])
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        ap.error("--commit must be a full 40-character sha")
    direct = read_pins(a.src)
    without = {canonical(w) for w in a.without}

    with tempfile.TemporaryDirectory() as d:
        # The resolutions run outside the project directory: its pyproject.toml
        # (python-preference = only-managed) would steer uv's interpreter search.
        tmp = pathlib.Path(d)
        oi = tmp / "open-instruct"
        oi.mkdir()
        for name in ("pyproject.toml", "uv.lock"):
            url = _RAW.format(commit=a.commit, name=name)
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310
                (oi / name).write_bytes(r.read())
        p = uv("export", "--frozen", "--no-hashes", "--no-emit-project", "-q", cwd=oi)
        if p.returncode != 0:
            sys.exit(f"compile_overrides: uv export failed:\n{p.stderr}")
        lock = locked(p.stdout)
        project = tomllib.loads((oi / "pyproject.toml").read_text())
        # Upstream's override-dependencies let the lock's versions past its
        # packages' own requirements (transformers>=5.4.0 past vLLM's <5). An
        # override replaces every requirement on that package, the lock's pin too,
        # so each is applied at the version the lock holds (which satisfies it).
        overrides = []
        for spec in (
            project.get("tool", {}).get("uv", {}).get("override-dependencies", [])
        ):
            name = canonical(re.split(r"[<>=!~;\s\[]", spec, maxsplit=1)[0])
            version = direct.get(name) or lock.get(name)
            overrides.append(f"{name}=={version}" if version else spec)
        for name in without:
            if name not in lock:
                sys.exit(f"compile_overrides: --without {name}: not in the lock")
        env = {n: v for n, v in lock.items() if n not in direct and n not in without}
        skipped = []
        while True:
            reqs = [f"{n}=={v}" for n, v in sorted(env.items())]
            reqs += [f"{n}=={v}" for n, v in sorted(direct.items())]
            err = compile_env(tmp, reqs, overrides)
            if not err:
                break
            flat = " ".join(err.split())
            m = re.search(
                r"Because ([a-z0-9_.-]+)(?:\{[^}]*\})?==\S+ has no usable wheels", flat
            )
            if m and canonical(m[1]) in env:
                skipped.append(canonical(m[1]))
                del env[canonical(m[1])]
                continue
            sys.exit(
                "compile_overrides: the lock and the pins do not resolve together. Pin "
                f"the locked package named below in {a.src} (its lowest version that "
                f"resolves), and run again.\n{err}"
            )
        resolved = locked((tmp / "env.txt").read_text())
        delta = {}
        for name, version in sorted(resolved.items()):
            old = lock.get(name)
            if old == version or (old and old.split("+")[0] == version.split("+")[0]):
                continue  # unchanged (a local +cuXXX tag is the lock's index)
            delta[name] = version
        missing = set(direct) - set(delta)
        if missing:
            sys.exit(f"compile_overrides: pins equal to the lock: {sorted(missing)}")
        body = hash_delta(tmp, delta)

    head = [
        f"# Generated by steps/train/shared/compile_overrides.py from {a.src.name};",
        "# do not edit. Regenerate with `make overrides`.",
        f"# open-instruct {a.commit}, linux x86_64, Python {_PYTHON}.",
        "# Every package whose version differs from that commit's uv.lock, or that",
        "# the lock lacks, once the pins are applied:",
    ]
    for name, version in delta.items():
        how = "pinned" if name in direct else ("new" if name not in lock else "needed")
        head.append(f"#   {name} {lock.get(name, '-')} -> {version} ({how})")
    if without:
        head.append(
            f"# Without: {', '.join(sorted(without))} (uninstalled by the Dockerfile)."
        )
    if skipped:
        head.append(
            f"# Sdist-only, not resolved (locked deps): {', '.join(sorted(skipped))}."
        )
    a.out.write_text("\n".join(head) + "\n" + body)
    print(f"compile_overrides: {len(delta)} packages into {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

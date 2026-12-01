# SPDX-License-Identifier: Apache-2.0

"""The step build tests on a site-file environment name no site.

A fixture whose targets use ``environment_uri: file:site-env`` gets its environment
from ``make test-env`` (steps/common.mk): the shared SLURM template rendered with a
private site file. The fixture, its test and their published copies must then hold
for any SLURM cluster. This scans them with the recipe site tests' guard
(libgbtest.site_template.LEAK). The rendered site-env/ is skipped: it is git-ignored
and holds the site's values.
"""

import pathlib
import re
import subprocess

import pytest
import yaml
from libgbtest.site_env import SITE_ENV_DIR, SITE_ENV_URI
from libgbtest.site_template import REPO_ROOT, leak_hits

STEPS = REPO_ROOT / "steps"
PUBLISHED_TESTDATA = REPO_ROOT / "test-data" / "steps"
# A target's environment_uri line, value optionally quoted.
_ENV_URI = re.compile(r"""^\s*environment_uri:\s*["']?([^\s"'#]+)""", re.MULTILINE)
_SKIP_PARTS = {SITE_ENV_DIR, "__pycache__"}


def _env_uris(build_yaml: pathlib.Path):
    return _ENV_URI.findall(build_yaml.read_text(encoding="utf-8"))


def _site_env_fixtures(root: pathlib.Path):
    """Fixture dirs under root whose build.yaml uses file:site-env."""
    return sorted(
        p.parent
        for p in root.glob("**/build.yaml")
        if not _SKIP_PARTS.intersection(p.parts) and SITE_ENV_URI in _env_uris(p)
    )


def _test_dir_for(fixture_dir: pathlib.Path) -> pathlib.Path:
    """The test dir a fixture dir mirrors (inverse of get_test_data_dir_for)."""
    return pathlib.Path(str(fixture_dir).replace("/test-data/", "/test/", 1))


def _files(d: pathlib.Path):
    if not d.is_dir():
        return []
    return sorted(
        p
        for p in d.rglob("*")
        if p.is_file()
        and not _SKIP_PARTS.intersection(p.relative_to(d).parts)
        and p.suffix != ".pyc"
    )


FIXTURES = _site_env_fixtures(STEPS) + _site_env_fixtures(PUBLISHED_TESTDATA)


def _id(p):
    return str(p.relative_to(REPO_ROOT))


def test_there_are_site_env_build_tests():
    """A glob that silently matches nothing is a test suite that silently passes."""
    assert _site_env_fixtures(
        STEPS
    ), "no step fixture uses environment_uri: file:site-env"


@pytest.mark.parametrize("fixture_dir", FIXTURES, ids=_id)
def test_the_build_test_names_no_site(fixture_dir):
    test_dir = _test_dir_for(fixture_dir)
    assert test_dir.is_dir(), f"no test dir {test_dir} for fixture {fixture_dir}"
    hits = leak_hits(_files(fixture_dir) + _files(test_dir))
    assert not hits, (
        "site-specific values in a build test on the site environment: describe "
        "them in general terms, or move them to the site file:\n" + "\n".join(hits)
    )


@pytest.mark.parametrize("fixture_dir", FIXTURES, ids=_id)
def test_every_target_uses_the_site_env(fixture_dir):
    uris = _env_uris(fixture_dir / "build.yaml")
    assert uris and set(uris) == {SITE_ENV_URI}, uris


def _step_configs(build_yaml: pathlib.Path):
    """(target, step index, config) for every step of every target."""
    doc = yaml.safe_load(build_yaml.read_text(encoding="utf-8")) or {}
    targets = (doc.get("granite.build") or {}).get("targets") or {}
    for target, spec in targets.items():
        for i, step in enumerate((spec or {}).get("steps") or []):
            yield target, i, (step or {}).get("config") or {}


@pytest.mark.parametrize("fixture_dir", FIXTURES, ids=_id)
def test_no_step_pins_a_cluster_or_a_gpu_zone(fixture_dir):
    """The rendered environment supplies cluster and GPU zone; a step may only pick
    the CPU partition (zone: cpu) for a CPU-only job."""
    bad = []
    for target, i, config in _step_configs(fixture_dir / "build.yaml"):
        resources = (config.get("launcher_config") or {}).get("resources") or {}
        where = f"{target} step {i}"
        if "cluster" in resources:
            bad.append(f"{where}: launcher_config.resources.cluster")
        for key, zone in (
            ("zone", config.get("zone")),
            ("launcher_config.resources.zone", resources.get("zone")),
        ):
            if zone is not None and zone != "cpu":
                bad.append(f"{where}: {key}: {zone}")
    assert not bad, (
        "a site-env build test takes its cluster and GPU zone from the environment "
        "(only zone: cpu is allowed):\n" + "\n".join(bad)
    )


def test_git_tracks_no_site_env_path():
    """Backstop for .gitignore: a rendered site-env/ is never committed, at any depth."""
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.split("\0")
    bad = [p for p in tracked if p and SITE_ENV_DIR in pathlib.PurePosixPath(p).parts]
    assert not bad, "tracked files under a site-env/ dir:\n" + "\n".join(bad)


# The SLURM environments a step build test may name: the local Docker cluster's.
# A real cluster comes from a site file (file:site-env), never from a shipped
# environment.
_SHIPPED_SLURM = "space://environments/skypilot/slurm/"
_ALLOWED_SHIPPED_SLURM = {"space://environments/skypilot/slurm/local"}


def test_no_step_build_test_names_a_shipped_slurm_cluster_environment():
    bad = [
        f"{p.relative_to(REPO_ROOT)}: {uri}"
        for root in (STEPS, PUBLISHED_TESTDATA)
        for p in sorted(root.glob("**/build.yaml"))
        if not _SKIP_PARTS.intersection(p.parts)
        for uri in _env_uris(p)
        if uri.startswith(_SHIPPED_SLURM) and uri not in _ALLOWED_SHIPPED_SLURM
    ]
    assert not bad, (
        "step build tests on a real SLURM cluster use environment_uri: "
        f"{SITE_ENV_URI} (make test-env):\n" + "\n".join(bad)
    )

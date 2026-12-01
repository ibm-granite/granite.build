# SPDX-License-Identifier: Apache-2.0

"""Build tests on an environment rendered from a site file.

A SLURM step build test names no cluster. Its fixture's targets set
``environment_uri: file:site-env``, and ``make test-env SITE=<site file>``
(steps/common.mk) renders ``<fixture>/site-env/environment.yaml`` from the shared
SLURM template and a private site file, for the step's copy and its published
copy. ``site-env/`` is git-ignored, and ``publish-step``, ``check-published`` and
the drift unit test skip it.

``site_env_skip`` is the skip those tests share. It skips until the environment is
rendered and the local space holds every SSH key secret the environment names.
With ``GBTEST_SITE_FILE=<site file>`` set, it re-renders the fixture's environment
from that site file every time pytest collects the test, so a changed or switched
site file always takes effect and a repo-level pytest run needs no
``make test-env`` first.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

import pytest
import yaml
from libgbtest.buildrunner.buildtest import get_test_data_dir_for
from libgbtest.site_template import render

SITE_ENV_DIR = "site-env"
SITE_ENV_URI = f"file:{SITE_ENV_DIR}"
# The local space the build tests run in: the space.yaml `name` that `make space`
# writes (common.mk SPACE_NAME) and that configurations/spaces/local has. It picks
# the local secrets dir, ~/.granite.build/space_secrets/<name>/.
SPACE_NAME = "public"
_RENDER_HINT = "make test-env SITE=<site file>"
# Name of the environment variable that points at a site file. When it is set, the
# shared skip re-renders the fixture's site environment from the site file every time
# pytest collects the test (see _render_if_needed), so a changed or switched site
# file always takes effect, and a repo-level pytest run needs no `make test-env`
# first.
SITE_FILE_ENV = "GBTEST_SITE_FILE"


def site_env_file(fixture_dir) -> Path:
    """The environment ``make test-env`` renders for a fixture dir."""
    return Path(fixture_dir) / SITE_ENV_DIR / "environment.yaml"


def ssh_key_secrets(env: dict) -> List[str]:
    """The secrets an environment's ``cluster_ssh_configs`` name as IdentityKey."""
    configs = ((env or {}).get("config") or {}).get("cluster_ssh_configs") or {}
    return [
        host["IdentityKey"]
        for hosts in configs.values()
        for host in hosts or []
        if isinstance(host, dict) and host.get("IdentityKey")
    ]


def local_secret_present(name: str) -> bool:
    """Whether the local build-test space holds secret ``name``."""
    from gbserver.spacesecretmanager.localspacesecretmanager import (
        LocalSpaceSecretManager,
    )

    try:
        manager = LocalSpaceSecretManager(uri="local", space_name=SPACE_NAME)
        return bool(manager.get_secrets().get(name))
    except Exception:  # pylint: disable=broad-except  # an unreadable store == absent
        return False


def _render_if_needed(fixture_dir) -> Optional[str]:
    """Re-render ``fixture_dir``'s site environment from $GBTEST_SITE_FILE.

    When the variable is set, this re-renders the fixture's site environment from the
    site file every time pytest collects the test, so a changed or switched site file
    always takes effect. No freshness check: an mtime can't tell which site file a
    render came from. The renderer writes atomically, so a failed render leaves any
    earlier file whole; a ``site-env/`` dir this call created is removed again.

    Returns a skip reason when the variable names a file that can't be used or the
    render fails, else None (unset, or rendered). The reason never quotes the
    renderer's output, which may echo site values.
    """
    site = os.environ.get(SITE_FILE_ENV, "").strip()
    if not site:
        return None
    site_path = Path(site).expanduser()
    if not site_path.is_file():
        return f"{SITE_FILE_ENV}={site}: no such file"
    env_file = site_env_file(fixture_dir)
    created = not env_file.parent.exists()
    env_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # mkdir's mode is masked by umask and skips an existing dir: tighten it either way.
    os.chmod(env_file.parent, 0o700)
    result = render(site_path, env_file)
    if result.returncode != 0:
        if created:
            shutil.rmtree(env_file.parent, ignore_errors=True)
        return (
            f"rendering {env_file} from {SITE_FILE_ENV} failed (exit "
            f"{result.returncode}): run `{_RENDER_HINT}` in the step's directory "
            "to see why"
        )
    return None


def site_env_skip_reason(fixture_dir) -> Optional[str]:
    """Why a build test on ``fixture_dir``'s site environment can't run, or None."""
    env_file = site_env_file(fixture_dir)
    reason = _render_if_needed(fixture_dir)
    if reason:
        return reason
    if not env_file.is_file():
        return (
            f"{env_file} is not rendered: run `{_RENDER_HINT}` in the step's "
            "directory under steps/ (it renders the published copy too), or set "
            f"{SITE_FILE_ENV}=<site file>"
        )
    try:
        env = yaml.safe_load(env_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        # Not str(e): a YAML error quotes the offending line, which may hold site
        # values, and the reason lands in the test report.
        where = ""
        mark = getattr(e, "problem_mark", None)
        if mark is not None:
            where = f" at line {mark.line + 1}, column {mark.column + 1}"
        return (
            f"{env_file} is unreadable ({type(e).__name__}{where}): "
            f"re-run `{_RENDER_HINT}`"
        )
    missing = [s for s in ssh_key_secrets(env) if not local_secret_present(s)]
    if missing:
        return (
            f"no {', '.join(missing)} secret in the local '{SPACE_NAME}' space "
            "(gb secret create <name> --from-file <private key>)"
        )
    return None


def site_env_skip(test_module_file: str) -> pytest.MarkDecorator:
    """The skip for a build test whose fixture uses ``environment_uri: file:site-env``.

    Pass ``__file__``. The fixture dir is the test-data/ mirror of the test's dir.
    """
    reason = site_env_skip_reason(get_test_data_dir_for(test_module_file))
    return pytest.mark.skipif(reason is not None, reason=reason or "")

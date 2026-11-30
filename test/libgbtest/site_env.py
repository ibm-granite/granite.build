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
"""

from pathlib import Path
from typing import List, Optional

import pytest
import yaml
from libgbtest.buildrunner.buildtest import get_test_data_dir_for

SITE_ENV_DIR = "site-env"
SITE_ENV_URI = f"file:{SITE_ENV_DIR}"
# The local space the build tests run in: the space.yaml `name` that `make space`
# writes (common.mk SPACE_NAME) and that configurations/spaces/local has. It picks
# the local secrets dir, ~/.granite.build/space_secrets/<name>/.
SPACE_NAME = "public"
_RENDER_HINT = "make test-env SITE=<site file>"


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


def site_env_skip_reason(fixture_dir) -> Optional[str]:
    """Why a build test on ``fixture_dir``'s site environment can't run, or None."""
    env_file = site_env_file(fixture_dir)
    if not env_file.is_file():
        return (
            f"{env_file} is not rendered: run `{_RENDER_HINT}` in the step's "
            "directory under steps/ (it renders the published copy too)"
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

# SPDX-License-Identifier: Apache-2.0

"""The native-LSF environment template, configurations/templates/environments/lsf/.

It is rendered with its example parameters, as ``make templated-envs`` renders it
from a developer's own, and the result must load as an ``Lsf`` environment. The
template and its example parameters must hold no site values, and the example must
give every key the template reads.
"""

import asyncio
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    TEMPLATE_FILE,
    TEMPLATES_DIR,
    leak_hits,
    render,
    render_templated_env,
    undeclared_keys,
)

from gbserver.environment.lsf import Lsf
from gbserver.resilience.strategies.lsf_transient_error import (
    LsfTransientErrorRetryStrategy,
)
from gbserver.types.environmentconfig import EnvironmentConfig

_NAME = "lsf"
_TEMPLATE = TEMPLATES_DIR / _NAME / TEMPLATE_FILE
_EXAMPLE = TEMPLATES_DIR / _NAME / EXAMPLE_PARAMETERS_FILE

# Keys whose empty value leaves their setting out of the rendered environment.
_OPTIONAL_EMPTY = {
    "JOBS_GROUP": "",
    "BSUB_ADDITIONAL_ARGS": "",
    "USE_FUNCTIONAL_ID": False,
    "USER_MAPPING_FILE": "",
    "PYTHON_ENV_DIRS": [],
}


def _example() -> Dict[str, Any]:
    """The template's example parameters.

    Returns:
        The parsed example-parameters.yaml.
    """
    return yaml.safe_load(_EXAMPLE.read_text(encoding="utf-8"))


def _render_with(params: Dict[str, Any], tmp_path: Path) -> Dict[str, Any]:
    """Render the template from the given parameters.

    Args:
        params: The parameter values.
        tmp_path: A scratch directory.

    Returns:
        The rendered environment.yaml, parsed.

    Raises:
        AssertionError: The template did not render.
    """
    site = tmp_path / "lsf.yaml"
    site.write_text(yaml.safe_dump(params), encoding="utf-8")
    out = tmp_path / "environment.yaml"
    proc = render(site, out, template=_TEMPLATE)
    assert proc.returncode == 0, proc.stderr
    return yaml.safe_load(out.read_text(encoding="utf-8"))


def _make_lsf(env: Dict[str, Any]):
    """Construct an ``Lsf`` environment from a rendered environment.yaml.

    The base ``Environment.__init__`` (asset-store loading, which needs a space) is
    patched out; ``Lsf.__init__``'s own parsing and validation of ``config`` runs.

    Args:
        env: The rendered environment.yaml, parsed.

    Returns:
        The ``Lsf`` instance.
    """
    cfg = EnvironmentConfig(**env)
    with patch(
        "gbserver.environment.environment.Environment.__init__", return_value=None
    ):
        return Lsf(event_q=asyncio.Queue(), environment_config=cfg)


@pytest.fixture(name="rendered")
def fixture_rendered(tmp_path: Path) -> Dict[str, Any]:
    """The template rendered with its example parameters, as make templated-envs does.

    Args:
        tmp_path: A scratch directory.

    Returns:
        The rendered environment.yaml, parsed.
    """
    out_dir = render_templated_env(_NAME, tmp_path / _NAME)
    return yaml.safe_load((out_dir / TEMPLATE_FILE).read_text(encoding="utf-8"))


def test_renders_to_lsf_environment_config(rendered: Dict[str, Any]) -> None:
    """The rendered file is a valid ``Lsf`` EnvironmentConfig."""
    cfg = EnvironmentConfig(**rendered)
    assert cfg.type == "Lsf"
    assert cfg.name == _example()["ENV_NAME"]
    assert cfg.variables == {
        "QUEUE": _example()["QUEUE"],
        "GPU_MODEL": _example()["GPU_MODEL"],
    }
    stores = {s.store_uri: s for s in cfg.assetstores}
    assert set(stores) == {"space://assetstores/hf", "space://assetstores/s3/"}
    for store in stores.values():
        assert store.pull[0].config["cache_path"]


def test_lsf_environment_accepts_rendered_config(rendered: Dict[str, Any]) -> None:
    """``Lsf`` parses the rendered config: SSH, login nodes and workspace."""
    params = _example()
    lsf = _make_lsf(rendered)
    assert lsf.use_ssh is True
    assert lsf.login_nodes == params["LOGIN_HOSTS"]
    assert lsf.username == params["SSH_USER"]
    assert lsf.ssh_key_secret_name == params["SSH_KEY_SECRET"]
    assert lsf.ssh_port == params["SSH_PORT"]
    assert lsf.ssh_max_sessions == params["SSH_MAX_SESSIONS"]
    assert lsf.copy_method == params["COPY_METHOD"]
    assert lsf.ssh_host_key_verification is params["SSH_HOST_KEY_VERIFICATION"]
    assert lsf.lsf_workspace_remote_dir == params["REMOTE_DIR"]


def test_bsub_and_workload_defaults(rendered: Dict[str, Any]) -> None:
    """The env-wide bsub defaults and PYTHONPATH dirs the job-submit script reads."""
    params = _example()
    config = rendered["config"]
    assert config["lsf"]["bsub"] == {
        "queue": params["QUEUE"],
        "jobs_group": params["JOBS_GROUP"],
        "use_functional_id": True,
    }
    assert config["workload"]["python_env"]["env_dirs"] == params["PYTHON_ENV_DIRS"]
    assert config["retry"] == {"enabled": True, "max_retries": 3}


def test_retry_keeps_lsf_default_strategies(rendered: Dict[str, Any]) -> None:
    """No `strategies:` key, so Lsf's default list applies, as `_get_default_retry_strategies`
    returns it."""
    lsf = _make_lsf(rendered)
    lsf.config = EnvironmentConfig(**rendered)  # set by the patched-out base __init__
    types = [type(s) for s in lsf._get_retry_strategies()]
    assert types == [type(s) for s in lsf._get_default_retry_strategies()]
    assert types == [LsfTransientErrorRetryStrategy]


def test_empty_optional_keys_leave_settings_out(tmp_path: Path) -> None:
    """Empty optional parameters drop their settings, so no site default is implied."""
    env = _render_with({**_example(), **_OPTIONAL_EMPTY}, tmp_path)
    assert env["config"]["lsf"]["bsub"] == {"queue": _example()["QUEUE"]}
    assert "workload" not in env["config"]
    _make_lsf(env)


def test_set_optional_keys_are_rendered(tmp_path: Path) -> None:
    """The user mapping file and extra bsub flags appear when given."""
    params = {
        **_example(),
        "USE_FUNCTIONAL_ID": False,
        "USER_MAPPING_FILE": "/shared/gb/user_mapping.json",
        "BSUB_ADDITIONAL_ARGS": "-W 60",
    }
    bsub = _render_with(params, tmp_path)["config"]["lsf"]["bsub"]
    assert bsub["user_mapping_file"] == "/shared/gb/user_mapping.json"
    assert bsub["additional_args"] == "-W 60"
    assert "use_functional_id" not in bsub


def test_free_text_values_stay_strings(tmp_path: Path) -> None:
    """Quotes in a bsub flag, or a value YAML would retype, render as the same string."""
    params = {
        **_example(),
        "BSUB_ADDITIONAL_ARGS": "-R \"span[hosts=1]\" -R 'select[mem>1&&x<2]'",
        "JOBS_GROUP": "0123",
        "QUEUE": "on",
        # `: ` and ` #` would end or comment out an unquoted YAML scalar.
        "LOGIN_HOSTS": ["login1.example.org", "a: b #c"],
        "PYTHON_ENV_DIRS": ["/shared/envs: x", "/shared/py #2"],
        "HF_CACHE_PATH": "/shared/hf: cache #1",
        "S3_CACHE_PATH": "/shared/s3 #cache",
    }
    env = _render_with(params, tmp_path)
    bsub = env["config"]["lsf"]["bsub"]
    assert bsub["additional_args"] == params["BSUB_ADDITIONAL_ARGS"]
    assert bsub["jobs_group"] == "0123"
    assert bsub["queue"] == "on"
    assert env["variables"]["QUEUE"] == "on"
    config = env["config"]
    assert config["authentication"]["login_nodes"] == params["LOGIN_HOSTS"]
    assert config["workload"]["python_env"]["env_dirs"] == params["PYTHON_ENV_DIRS"]
    caches = [store["pull"][0]["config"]["cache_path"] for store in env["assetstores"]]
    assert caches == [params["HF_CACHE_PATH"], params["S3_CACHE_PATH"]]
    EnvironmentConfig(**env)


def test_example_gives_every_key() -> None:
    """The example parameters name exactly the keys the template reads."""
    assert set(_example()) == undeclared_keys(_TEMPLATE)


def test_no_site_values() -> None:
    """Neither the template nor its example parameters name a real site."""
    assert not leak_hits([_TEMPLATE, _EXAMPLE])

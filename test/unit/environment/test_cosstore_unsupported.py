# SPDX-License-Identifier: Apache-2.0

"""K8s and LSF environments do not support ``cos://`` / ``s3://`` assetstores.

Their COS handlers injected the builtin ``cosrclone`` step, which was removed
(ibm-granite/granite.build#1017). These tests pin that neither class has a
``pullasset_cosstore`` / ``pushasset_cosstore`` handler, and that a COS store
on either fails at dispatch with a clear "does not support" error naming the
environment, rather than a stack trace from a missing step or a bare KeyError.

The environments are made with ``__new__`` (no ``__init__``), which would pull
in storage, plugin discovery and SSH/cluster setup. Dispatch runs the real
:meth:`Environment.pullasset` / :meth:`Environment.pushasset`.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from libgbtest.constants import requires_k8s

from gbcommon.uri.uri import URI
from gbserver.asset.cosstore import Cosstore
from gbserver.environment.environment import Environment
from gbserver.types.assetstoreconfig import AssetStoreConfig
from gbserver.types.buildevent import EntityRunMetadata

COS_URI = "cos://bucket/some/key"


def _k8s_class() -> type:
    """Import K8s lazily: it needs kubernetes_asyncio (optional extra)."""
    from gbserver.environment.k8s import K8s

    return K8s


def _lsf_class() -> type:
    """Import Lsf lazily, matching the K8s case."""
    from gbserver.environment.lsf import Lsf

    return Lsf


ENV_CLASSES = [
    pytest.param(_k8s_class, id="K8s", marks=requires_k8s),
    pytest.param(_lsf_class, id="Lsf"),
]


def _bare_env(env_class: type) -> Any:
    """Make an ``env_class`` instance wired just enough to dispatch an asset.

    :param env_class: the Environment subclass.
    :returns: an instance whose handler maps are the class's real ones and whose
        store lookup always resolves to a COS store.
    """
    env = env_class.__new__(env_class)
    env.pullasset_types = env._get_fns_with_prefix(prefix="pullasset_")
    env.pushasset_types = env._get_fns_with_prefix(prefix="pushasset_")
    store = Cosstore(AssetStoreConfig(base_uri="cos://bucket/", config={}), secrets={})
    env._get_storeconfig = lambda uri, **kwargs: (
        store,
        SimpleNamespace(pull=None, push=None),
    )
    env.event_q = asyncio.Queue()
    env.asset_bindings = {}
    return env


@pytest.mark.parametrize("env_class_fn", ENV_CLASSES)
def test_no_cosstore_handlers(env_class_fn):
    """Neither direction has a COS handler on the class."""
    env = _bare_env(env_class_fn())
    assert "cosstore" not in env.pullasset_types
    assert "cosstore" not in env.pushasset_types
    # The other stores are still discovered, so the check above is meaningful.
    assert "hfstore" in env.pullasset_types


@pytest.mark.asyncio
@pytest.mark.parametrize("env_class_fn", ENV_CLASSES)
async def test_cos_pull_fails_clearly(env_class_fn):
    """Pulling a cos:// input raises the unsupported-store error unwrapped."""
    env_class = env_class_fn()
    env = _bare_env(env_class)
    uri = URI.get_uri(COS_URI)
    event = asyncio.Event()
    event.set()
    Environment._thread_local.asset_events = {URI.get_uristr(uri): event}
    with pytest.raises(ValueError) as excinfo:
        await Environment.pullasset(env, task_group=None, uri=uri)  # type: ignore[arg-type]
    message = str(excinfo.value)
    assert f"the {env_class.__name__} environment does not support pull" in message
    assert "'cosstore'" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("env_class_fn", ENV_CLASSES)
async def test_cos_push_fails_clearly(env_class_fn):
    """Pushing a cos:// output raises the unsupported-store error, not KeyError."""
    env_class = env_class_fn()
    env = _bare_env(env_class)
    Environment._thread_local.asset_events = {}
    with pytest.raises(ValueError) as excinfo:
        await Environment.pushasset(
            env,
            task_group=None,  # type: ignore[arg-type]
            binding={"path": "/data/out"},
            uristr=COS_URI,
            binding_id="out",
            run_metadata=EntityRunMetadata(targetsteprun_id="tsr1"),
        )
    message = str(excinfo.value)
    assert f"the {env_class.__name__} environment does not support push" in message
    assert "'cosstore'" in message

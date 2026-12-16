# SPDX-License-Identifier: Apache-2.0

"""One xdist group for every test that runs real SkyPilot builds.

The conftest hook adds it to every ``skypilot_integration`` test; tests
without that marker (the ``templated_cluster`` templated SkyPilot-Slurm tests) carry
``SKYPILOT_XDIST_GROUP`` themselves.

They share one SkyPilot API server and ``~/.sky/config.yaml``, which gbserver
rewrites per launch with that env's ``cloud_config``. Run concurrently, a kube
launch drops the slurm env's ``workdir`` and the slurm log download finds nothing.
"""

import pytest

SKYPILOT_XDIST_GROUP_NAME = "skypilot"
SKYPILOT_XDIST_GROUP = pytest.mark.xdist_group(name=SKYPILOT_XDIST_GROUP_NAME)


def is_loadgroup(config: pytest.Config) -> bool:
    """Whether this run uses ``--dist=loadgroup``.

    xdist workers, where collection runs, reset ``dist`` to ``"no"`` and set
    ``loadgroup`` instead.

    :param config: the pytest config.
    :returns: True under ``--dist=loadgroup``.
    """
    if getattr(config.option, "loadgroup", False):
        return True
    return getattr(config.option, "dist", "no") == "loadgroup"


def group_skypilot_integration_tests(
    items: list[pytest.Item], strict: bool = False
) -> None:
    """Put every ``skypilot_integration`` item in :data:`SKYPILOT_XDIST_GROUP`.

    :param items: the collected items (modified in place).
    :param strict: raise on an item already in another group, which xdist would
        merge into a separate, still-concurrent group.
    :raises pytest.UsageError: ``strict`` and an item is in another group.
    """
    for item in items:
        if item.get_closest_marker("skypilot_integration") is None:
            continue
        for mark in item.iter_markers("xdist_group"):
            name = mark.args[0] if mark.args else mark.kwargs.get("name", "default")
            if strict and name != SKYPILOT_XDIST_GROUP_NAME:
                raise pytest.UsageError(
                    f"{item.nodeid}: skypilot_integration tests must use xdist "
                    f"group '{SKYPILOT_XDIST_GROUP_NAME}', not '{name}'"
                )
        item.add_marker(SKYPILOT_XDIST_GROUP)

# SPDX-License-Identifier: Apache-2.0

"""The optional-dependency flags match what is installed.

Each flag in gbserver.utils.optional_imports guards the code that needs one
optional package. These tests check every flag against the package's
importability, so they hold in any venv flavor (the standalone one, which lacks
the ``ibm`` extra's ``ibm_cloud_sdk_core``, as well as the full one), and need no
IBM account and no message broker.
"""

import importlib.util

import pytest


@pytest.mark.parametrize(
    ("flag", "package"),
    [
        ("HAS_IBM_SDK", "ibm_cloud_sdk_core"),
        ("HAS_RABBITMQ", "aio_pika"),
        ("HAS_NATS", "nats"),
    ],
)
def test_flag_matches_installed_package(flag: str, package: str):
    from gbserver.utils import optional_imports

    installed = importlib.util.find_spec(package) is not None
    assert getattr(optional_imports, flag) is installed, (
        f"{flag} is {getattr(optional_imports, flag)}, but {package} is "
        f"{'' if installed else 'not '}installed"
    )

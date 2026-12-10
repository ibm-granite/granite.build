# SPDX-License-Identifier: Apache-2.0

"""The SkyPilot plugins config for scripts that call the ``sky`` CLI (#937).

gbserver's SkyPilot fixes load as an API server plugin (``sky_patches``), and a
server loads plugins only at startup, from the file named by
``SKYPILOT_SERVER_PLUGINS_CONFIG``. gbserver sets that before it starts a server,
but a ``sky`` CLI call made with no server running starts one too, without the
plugin, and gbserver then refuses that server. A script exports the path this
prints before its first ``sky`` call, so any server it starts loads the plugin:

    export SKYPILOT_SERVER_PLUGINS_CONFIG="$(python -m gbserver.utils.sky_plugin_env)"

``scripts/sky-plugins.sh`` wraps that. The config is the one gbserver itself
uses (``$GB_HOME/sky_plugins.yaml``, via ``sky_patches.ensure_plugin_config``),
so the path lives in one place.

Exit status: 0 with the path on stdout; ``EXIT_SERVER_WITHOUT_PLUGIN`` with the
fix on stderr when a healthy server is already running without the plugin (``sky``
would reuse it, so the variable can't help).
"""

import os
import sys

import sky

from gbcommon.types.constants import get_gb_home_dir
from gbserver.utils import sky_patches

#: Exit status when a running API server lacks the plugin.
EXIT_SERVER_WITHOUT_PLUGIN = 3

_REFUSAL = (
    "A SkyPilot API server is already running without gbserver's sky_patches "
    "plugin, and `sky` would reuse it; gbserver refuses such a server. If no build "
    "is using it, stop it with `sky api stop` and re-run: the next server starts "
    "with the plugin."
)


def plugins_config_path() -> str:
    """Register gbserver's plugin in the GB home's plugins config and return its path.

    Returns:
        The absolute path of ``$GB_HOME/sky_plugins.yaml``, which lists
        ``SkyPatchesPlugin`` and keeps any other plugins already in it.

    Raises:
        OSError: If the GB home or the config can't be written.
    """
    sky_patches.ensure_plugin_config(get_gb_home_dir())
    return os.path.abspath(os.environ[sky_patches.PLUGINS_CONFIG_ENV])


def running_server_lacks_plugin() -> bool:
    """Whether a healthy SkyPilot API server is running without the plugin.

    Only probes: ``sky.api_info`` never starts a server. No server, or an unhealthy
    one (which ``sky`` replaces with a fresh server), is not a problem.

    Returns:
        True only for a healthy server that doesn't report ``sky_patches``.
    """
    try:
        info = sky.api_info()
    except (ConnectionError, OSError, RuntimeError):
        return False
    if info.status.value != "healthy":
        return False
    return not sky_patches.server_has_patches()


def main() -> int:
    """Print the plugins config path, or refuse when a server already lacks the plugin.

    Returns:
        0 after printing the path; ``EXIT_SERVER_WITHOUT_PLUGIN`` after printing
        the fix to stderr.
    """
    path = plugins_config_path()
    if running_server_lacks_plugin():
        print(_REFUSAL, file=sys.stderr)
        return EXIT_SERVER_WITHOUT_PLUGIN
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

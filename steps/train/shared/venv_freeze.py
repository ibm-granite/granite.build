# SPDX-License-Identifier: Apache-2.0

"""Print the Python packages of the environment it runs in, as `name==version` lines.

`make scan-image` runs it inside a trainer image, with the venv's own interpreter, to
hand osv-scanner the venv's packages. The images carry no uv and no pip, so `uv pip
freeze` is not there. Standard library only. Names are normalized (PEP 503), sorted
and unique; a distribution without a name or version is skipped, and so is one
installed from a local directory (the editable project itself: `uv pip freeze` lists
it as `-e file://...`, which osv-scanner cannot look up either).
"""

import importlib.metadata
import json
import re


def _from_a_local_directory(dist: importlib.metadata.Distribution) -> bool:
    """True for an install from a directory (PEP 610 `dir_info`), editable or not."""
    try:
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    except ValueError:
        return False
    return "dir_info" in direct_url


def main() -> None:
    """Print one sorted `name==version` line per installed distribution."""
    pins = set()
    for dist in importlib.metadata.distributions():
        name, version = dist.metadata["Name"], dist.version
        if name and version and not _from_a_local_directory(dist):
            pins.add(f"{re.sub(r'[-_.]+', '-', name).lower()}=={version}")
    print("\n".join(sorted(pins)))


if __name__ == "__main__":
    main()

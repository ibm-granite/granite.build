# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct ground_truth_utils.py (pinned commit).

The code-server step (steps/serve/code-server) runs model-written programs, so it
refuses every request but /health without ``Authorization: Bearer <token>``; the
token sits in a 0600 file on shared storage whose path that step publishes, and the
openinstruct-rl run script exports it as ``CODE_API_TOKEN_FILE``. Upstream's
CodeVerifier sends no such header. This patch:

* adds ``_code_api_auth_headers()``, which reads the token file named by
  ``CODE_API_TOKEN_FILE`` (no header when the variable is unset), and raises when the
  file is unreadable or empty;
* calls it in ``CodeVerifier.__init__``, so a bad token file fails the trainer at
  start-up (build_all_verifiers builds every verifier) rather than scoring every
  code row 0 with a warning, which is what upstream does with a refused request;
* adds the header to the request ``CodeVerifier`` makes (``code_stdio`` is a second
  CodeVerifier instance, so it is covered too).

Exits non-zero if an anchor is not found exactly once, if the patch is already
applied, or if ``os`` is no longer imported, so an upstream change fails the image
build instead of silently shipping an unpatched verifier.
"""

import pathlib
import sys

CLASS_ANCHOR = "\nclass CodeVerifier(VerifierFunction):\n"
HELPER = '''
def _code_api_auth_headers() -> dict[str, str]:
    """openinstruct-rl patch (code_auth.py): the code server's bearer-token header.

    Reads the token file named by CODE_API_TOKEN_FILE; returns no header when the
    variable is unset or empty.

    :raises RuntimeError: If the file cannot be read or holds no token.
    """
    path = os.environ.get("CODE_API_TOKEN_FILE", "")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError as e:
        raise RuntimeError(f"openinstruct-rl: cannot read the code server's token file {path}: {e}") from e
    if not token:
        raise RuntimeError(f"openinstruct-rl: the code server's token file {path} is empty")
    return {"Authorization": f"Bearer {token}"}

'''
INIT_OLD = "        self.apply_perf_penalty = verifier_config.code_apply_perf_penalty\n"
INIT_NEW = (
    INIT_OLD
    + "        # openinstruct-rl patch (code_auth.py): read the token now, so a bad\n"
    + "        # token file fails the run at start-up.\n"
    + "        self._auth_headers = _code_api_auth_headers()\n"
)
HEADERS_OLD = '                    headers={"Content-Type": "application/json"},\n'
HEADERS_NEW = '                    headers={"Content-Type": "application/json", **self._auth_headers},\n'


def patch(path: pathlib.Path) -> None:
    """Apply the code-server token patch to ``path`` in place.

    :param path: open_instruct/ground_truth_utils.py.
    :raises SystemExit: If an anchor is not found exactly once, the patch is already
        applied, or ``os`` is not imported.
    """
    text = path.read_text()
    if "_code_api_auth_headers" in text:
        sys.exit(f"openinstruct-rl: code_auth patch already applied to {path}")
    if "\nimport os\n" not in text:
        sys.exit(f"openinstruct-rl: code_auth patch needs `import os` in {path}")
    for name, anchor in (
        ("CodeVerifier class", CLASS_ANCHOR),
        ("CodeVerifier.__init__", INIT_OLD),
        ("CodeVerifier request headers", HEADERS_OLD),
    ):
        if text.count(anchor) != 1:
            sys.exit(
                f"openinstruct-rl: code_auth patch target ({name}) not found exactly once in {path}"
            )
    text = text.replace(CLASS_ANCHOR, "\n" + HELPER + CLASS_ANCHOR.lstrip("\n"))
    text = text.replace(INIT_OLD, INIT_NEW)
    text = text.replace(HEADERS_OLD, HEADERS_NEW)
    path.write_text(text)


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))

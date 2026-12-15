# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct grpo_fast.py (pinned commit).

grpo_fast.py parses its flags with ArgumentParserPlus (an HfArgumentParser), which
leaves argparse's ``allow_abbrev`` on: a unique prefix such as ``--learning_rat``
silently sets ``learning_rate``, and a prefix can change meaning when a later pin
adds a flag. Construct the parser with ``allow_abbrev=False`` (HfArgumentParser
forwards keyword arguments to argparse), so only full flag names are accepted.
Exits non-zero if the target is not found exactly once, so an upstream change
fails the image build instead of silently shipping an unpatched parser.
"""

import pathlib
import sys

OLD = (
    '            EnvsConfig,\n        )\n    )\n    parser.set_defaults(exp_name="grpo"'
)
NEW = (
    "            EnvsConfig,\n        ),\n        allow_abbrev=False,\n    )\n"
    '    parser.set_defaults(exp_name="grpo"'
)


def patch(path: pathlib.Path) -> None:
    """Apply the no-abbreviation patch to ``path`` in place.

    :param path: open_instruct/grpo_fast.py.
    :raises SystemExit: If the target is not found exactly once.
    """
    text = path.read_text()
    if text.count(OLD) != 1:
        sys.exit(
            f"openinstruct-rl: allow_abbrev patch target not found exactly once in {path}"
        )
    path.write_text(text.replace(OLD, NEW))


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))

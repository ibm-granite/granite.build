# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct dataset_transformation.py (pinned commit).

Lets ``--chat_template_name`` name a Jinja template FILE as well as one of
upstream's built-in templates. Upstream only looks the name up in its
``CHAT_TEMPLATES`` table and otherwise falls back to the tokenizer's own template,
so a model's own training template kept as a file had no way in. When the name is
not a built-in and is an existing file, the file's text is registered in
``CHAT_TEMPLATES`` under that name the first time the tokenizer is built, so every
get_tokenizer_* function and the dataset-cache hash (which hashes the tokenizer's
resulting template) see it. The template is saved with the tokenizer, into the
trained model's directory.

Exits non-zero if the target is not found exactly once, so an upstream change
fails the image build instead of silently shipping an unpatched tokenizer.
"""

import pathlib
import sys

OLD = "        return GET_TOKENIZER_FN[self.get_tokenizer_fn](self)\n"
NEW = """        # granite.build patch: a chat_template_name that is a file holds the template.
        name = self.chat_template_name
        if name is not None and name not in CHAT_TEMPLATES and os.path.isfile(name):
            with open(name, encoding="utf-8") as f:
                CHAT_TEMPLATES[name] = f.read()
        return GET_TOKENIZER_FN[self.get_tokenizer_fn](self)
"""


def patch(path: pathlib.Path) -> None:
    """Apply the chat-template-file patch to ``path`` in place.

    :param path: open_instruct/dataset_transformation.py.
    :raises SystemExit: If the target is not found exactly once.
    """
    text = path.read_text()
    # The target line is kept at the end of NEW, so a patched file would still
    # match it once: refuse a second application explicitly.
    if NEW in text:
        sys.exit(
            f"openinstruct-sft: chat_template_file patch already applied to {path}"
        )
    if text.count(OLD) != 1:
        sys.exit(
            "openinstruct-sft: chat_template_file patch target not found exactly once in "
            f"{path}"
        )
    path.write_text(text.replace(OLD, NEW))


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))

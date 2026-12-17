# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the ``generate`` commands (``gb environment generate``).

Rendering a yaml template from layered parameters and writing the result are
the same for every generated file kind; only the implicit base-parameters file
name and the post-render validation differ, and those stay with the caller.
"""

import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from jinja2.exceptions import UndefinedError

from gbcli.utils.buildutil import (
    parse_params,
    render_parameters,
    undefined_parameters,
)

# Generated files can carry account and file-system identifiers: owner-only.
GENERATED_FILE_MODE = 0o600


class GenerateError(Exception):
    """A template could not be rendered or its output not written.

    The message is safe to show to the user.
    """


def render_template_file(
    template_path: str,
    base_params_filename: str,
    param_files: Optional[Sequence[str]] = None,
    params: Optional[Sequence[str]] = None,
) -> str:
    """Render a ``$${NAME}`` yaml template from layered parameters.

    Layers, later winning: ``base_params_filename`` next to the template (when
    present), each of ``param_files`` in order, then each ``key=value`` of
    ``params`` (dot notation nests). A layer replaces a top-level key whole
    (lists and maps are not merged). Keys the template does not use are
    ignored, so one parameters file can also feed ``gb build start``. List and
    map values, ``<% for %>`` / ``<% if %>`` blocks and ``| default(...)``
    work as in a build.yaml.

    Args:
        template_path: The template file.
        base_params_filename: Implicit base parameters file name next to it.
        param_files: Explicit parameters files.
        params: ``key=value`` overrides.

    Returns:
        The rendered text.

    Raises:
        GenerateError: The template or a parameters file is missing or
            malformed, or the template uses parameters that have no value
            (all of them are named).
    """
    # Imported here: service_build is heavy and only this function needs it.
    from gbcli.services.service_build import load_layered_params

    try:
        contents = Path(template_path).read_text(encoding="utf-8")
        layered = load_layered_params(template_path, param_files, base_params_filename)
        params_dict = parse_params(list(params or []), layered)
        try:
            text = render_parameters(contents, params_dict)
        except UndefinedError as e:
            # Only what the render actually needs is missing: a parameter used
            # under `| default(...)` or a false `<% if %>` is optional.
            missing = undefined_parameters(contents, params_dict) or [str(e)]
            raise GenerateError(
                f"{template_path}: no value for parameter(s): {', '.join(missing)}"
            ) from e
        # Jinja drops the template's final newline; a generated file keeps it.
        if contents.endswith("\n") and not text.endswith("\n"):
            text += "\n"
        return text
    except GenerateError:
        raise
    except Exception as e:
        raise GenerateError(f"{template_path}: {e}") from e


def write_generated(
    text: str, output: str, inputs: Sequence[str], overwrite: bool = False
) -> None:
    """Write generated text to ``output`` atomically, owner-only (0600).

    Args:
        text: The content.
        output: Destination path.
        inputs: Paths the content was generated from; never overwritten.
        overwrite: Replace an existing ``output``.

    Raises:
        GenerateError: ``output`` is one of ``inputs``, exists without
            ``overwrite``, or is a directory, or the write failed.
    """
    target = os.path.realpath(output)
    if any(os.path.realpath(path) == target for path in inputs):
        raise GenerateError(f"{output}: refusing to overwrite an input file")
    if os.path.isdir(target):
        raise GenerateError(f"{output}: is a directory")
    if os.path.exists(target) and not overwrite:
        raise GenerateError(f"{output}: already exists (use --overwrite to replace)")
    _atomic_write(target, text)


def _atomic_write(path: str, text: str) -> None:
    """Write ``text`` to ``path`` via a 0600 temp file in the same directory.

    Args:
        path: Destination path.
        text: The content.

    Missing parent directories are created (mode 700).

    Raises:
        GenerateError: The directory can't be created or written, or the write
            failed (e.g. disk full); no temp file is left behind.
    """
    directory = os.path.dirname(path) or "."
    try:
        # Missing parent dirs are made owner-only, like the file.
        os.makedirs(directory, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".gb-generate-")
    except OSError as e:
        raise GenerateError(f"{path}: cannot write: {e.strerror}") from e
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.chmod(tmp, GENERATED_FILE_MODE)
        os.replace(tmp, path)
    except OSError as e:
        _remove_quietly(tmp)
        raise GenerateError(f"{path}: cannot write: {e.strerror or e}") from e
    except BaseException:
        _remove_quietly(tmp)
        raise


def _remove_quietly(path: str) -> None:
    """Remove a file, ignoring a missing one.

    Args:
        path: The file.
    """
    try:
        os.remove(path)
    except FileNotFoundError:
        pass

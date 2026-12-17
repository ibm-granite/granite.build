#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Helper methods to fill Jinja2 templates"""

import dataclasses
import json
import os
from base64 import b64encode
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Union

import yaml
from jinja2 import BaseLoader, StrictUndefined, Undefined
from jinja2.ext import debug
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel

from gbcommon.utils.utils import data_keys, template_label
from gbserver.utils.logger import get_logger
from gbserver.utils.redaction import redact_sensitive
from gbserver.utils.utils import short_alphanumeric_lower_hash

logger = get_logger(__name__)


class PreserveUndefined(Undefined):
    """Preserves unfillable parts of the template as is for later filling."""

    def __str__(self):
        return f"{{{{ {self._undefined_name} }}}}"

    def __getattr__(self, name):
        return PreserveUndefined(name=self._undefined_name + "." + name)

    def __getitem__(self, key):
        return PreserveUndefined(name=f"{self._undefined_name}[{repr(key)}]")


def json_to_yaml(value: Union[dict, str]):
    """Convert an object to yaml (for use in templates)"""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return f"Error: Invalid JSON input: {value}"
    try:
        return yaml.dump(value, default_flow_style=False)
    except yaml.YAMLError as e:
        return f"Error: YAML conversion failed: {e}"


def indent(s, width=4, indent_first_line=False):
    """Indent the string with the given amount of spaces (for use in templates)"""
    indentation = " " * width
    lines = s.splitlines()
    if not indent_first_line:
        return "\n".join([lines[0]] + [indentation + line for line in lines[1:]])
    return "\n".join([indentation + line for line in lines])


def get_file_extension(path: str) -> str:
    """
    Takes a path and returns the filename extension if any.
    Example: 'aa/bb/cc.dd.jsonl' -> '.jsonl'
    """
    return Path(path).suffix


def my_b64encode(xs: Union[str, bytes]) -> str:
    """Encode a str or bytes as base64"""
    if isinstance(xs, str):
        xs = xs.encode(encoding="utf-8")
    xs_b64 = b64encode(xs)
    xs_b64_str = xs_b64.decode(encoding="utf-8")
    return xs_b64_str


def raise_error(error: str):
    """Raise a ValueError with the given message (for use in Jinja2 templates)

    fill_template logs the message and passes it on in the raised exception.
    Templates must name config paths in it, never config values, which can be
    credentials.
    """
    raise ValueError(error)


env = SandboxedEnvironment(
    loader=BaseLoader(), undefined=PreserveUndefined, extensions=[debug]
)
strict_env = SandboxedEnvironment(
    loader=BaseLoader(), undefined=StrictUndefined, extensions=[debug]
)
strict_env.filters["to_yaml"] = json_to_yaml
strict_env.filters["short_hash"] = short_alphanumeric_lower_hash
strict_env.filters["json_dumps"] = json.dumps
strict_env.filters["path_basename"] = lambda x: os.path.basename(os.path.normpath(x))
strict_env.filters["indent"] = indent
strict_env.filters["get_file_extension"] = get_file_extension
strict_env.filters["b64encode"] = my_b64encode

strict_env.globals["raise_error"] = raise_error

env.filters["to_yaml"] = json_to_yaml
env.filters["short_hash"] = short_alphanumeric_lower_hash
env.filters["json_dumps"] = json.dumps
env.filters["path_basename"] = lambda x: os.path.basename(os.path.normpath(x))
env.filters["indent"] = indent
env.filters["get_file_extension"] = get_file_extension
# Shared with strict_env so templates (e.g. the skypilot s3pull/s3push step
# scripts, which base64-encode values for safe shell quoting) render under
# either env.
env.filters["b64encode"] = my_b64encode


def fill_template(
    templ: str, data: dict, strict: bool = False, source: Optional[str] = None
) -> str:
    """Render a Jinja template string with the given data.

    Logs and errors leave out the values in ``data`` and the text of a
    multi-line template, which can hold literal credentials. A single-line
    template is shown with secret-looking parts masked.

    Args:
        templ: The template text.
        data: The values the template reads.
        strict: If True, an undefined variable raises an error. If False, it is
            left in the output as is, for a later render.
        source: Where the template was read from, such as a file path. When
            given, logs and errors name it and leave out the template text.

    Returns:
        The rendered text.

    Raises:
        ValueError: If the template is not valid Jinja.
        RuntimeError: If rendering fails.
    """
    template = None
    curr_env = strict_env if strict else env
    # A single-line label is the template text itself, such as a config field
    # holding a URL with credentials, so mask secret-looking parts of it.
    label = redact_sensitive(template_label(templ, source))
    try:
        template = curr_env.from_string(templ)
    except Exception as e:
        logger.error("curr_env.from_string error: %s", e)
        raise ValueError(f"the template is invalid:\n{label}") from e
    try:
        return template.render(data)
    except Exception as e:
        logger.warning(
            "=== Please try adding .gbignore "
            "in the folder path "
            "which needs to be ignored "
            "by gb for filling and "
            "try again ==="
        )
        logger.error("template.render error: %s", e)
        # Log only the top-level keys of data. The values are often the full
        # build/step config and can hold literal credentials. Multi-line templates
        # (whole files) are described, not shown, for the same reason.
        logger.error(
            "failed to use the data (top-level keys: %s) to fill the template:\n%s",
            data_keys(data),
            label,
        )
        raise RuntimeError(
            f"failed to use the data to fill the template:\n{label}"
        ) from e


def traverse_obj(
    obj: Any, f: Callable[[str], str], skip_keys: Optional[Iterable[str]] = None
) -> Any:
    """
    Traverse the fields of an object, applying the function to string
    Example: treat string fields as Jinja2 templates and fill them.
    """
    skip_keys = set(skip_keys or ())
    if isinstance(obj, str):
        filled_str = f(obj)
        return filled_str
    if isinstance(obj, dict):
        new_obj_dict = {}
        for k, v in obj.items():
            # skip filling if any skip keys is passed
            if skip_keys is not None and k in skip_keys:
                new_obj_dict[k] = v
            else:
                new_obj_dict[k] = traverse_obj(v, f, skip_keys)
        return new_obj_dict
    if isinstance(obj, list):
        new_obj_list = []
        for x in obj:
            new_obj_list.append(traverse_obj(x, f, skip_keys))
        return new_obj_list
    if isinstance(obj, BaseModel):
        obj_dict = obj.model_dump()
        new_obj_dict = traverse_obj(obj_dict, f, skip_keys)
        return new_obj_dict
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # https://docs.python.org/3/library/dataclasses.html#dataclasses.is_dataclass
        obj_dict = dataclasses.asdict(obj)
        new_obj_dict = traverse_obj(obj_dict, f, skip_keys)
        return new_obj_dict
    return obj


def fill_objtemplate(
    obj: Any,
    data: dict,
    strict: bool = False,
    skip_keys: Optional[Iterable[str]] = None,
) -> Any:
    """
    Traverses the object, finding fields of type string which
    it treats it as a template and tries to fill with the given data.
    Use skip_keys to specify a set of keys that should be skipped.
    """

    def fill_template_internal(s: str) -> str:
        return fill_template(templ=s, data=data, strict=strict)

    new_obj = traverse_obj(obj, fill_template_internal, skip_keys=skip_keys)
    return new_obj


def fill_template_in_file(filepath: Path, data: dict, strict: bool = False):
    """
    Reads a file, treats it as a template and fills it,
    then writes it back to the same location.
    """
    if data is None:
        data = {}
    with open(filepath, "r", encoding="utf-8") as file:
        string = file.read()
    try:
        filled = fill_template(string, data, strict, source=str(filepath))
        with open(filepath, "w", encoding="utf-8") as file:
            logger.info("filepath: %s", filepath)
            file.write(filled)
    except Exception as e:
        raise ValueError(f"failed to fill the template at path {filepath}") from e

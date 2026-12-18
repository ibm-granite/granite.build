# SPDX-License-Identifier: Apache-2.0

import functools
import json
import logging
import os
import re
from typing import List

import yaml
from jinja2 import Environment, StrictUndefined, Template
from jinja2.exceptions import UndefinedError
from jsonpatch import apply_patch

from gbcli.utils.gbconstants import BUILD_PARAMETERS_APPLIED_FILE

logger = logging.getLogger(__name__)


def render_parameters(contents: str, params_dict: dict) -> str:
    """Render ``$${NAME}`` parameter placeholders in a yaml template.

    Uses the build.yaml parameter syntax: ``$${NAME}`` variables and ``<% %>``
    blocks. Plain ``{{ }}`` is left untouched for gbserver's runtime templating.
    Has no side effects. The compiled template is cached on ``contents``
    (``_build_template``), so rendering the same text again only re-renders it.

    Args:
        contents: The template text.
        params_dict: Parameter values; nested dicts are reachable with dots
            (``$${a.b}``).

    Returns:
        The rendered text.

    Raises:
        jinja2.exceptions.UndefinedError: A referenced parameter has no value.
        jinja2.exceptions.TemplateSyntaxError: The template is malformed.
    """
    return _build_template(contents).render(params_dict)


# "'NAME' is undefined": the message StrictUndefined raises for a missing
# top-level parameter.
_UNDEFINED_NAME = re.compile(r"^'([^']+)' is undefined$")


def undefined_parameters(
    contents: str, params_dict: dict, limit: int = 100
) -> List[str]:
    """Name the top-level parameters a template's render needs but lacks.

    Renders repeatedly, giving each missing name found a placeholder, so only
    parameters the render reaches count: one used under ``| default(...)``, in
    a false ``<% if %>`` or after a short-circuiting ``and`` is optional.

    Args:
        contents: The template text.
        params_dict: Parameter values available to it.
        limit: Stop after naming this many.

    Returns:
        The missing names, in the order the render met them (empty when it
        renders). A missing nested key (``$${a.b}`` with ``a`` set) is not
        named; the render's own error describes it.

    Raises:
        jinja2.exceptions.TemplateSyntaxError: The template is malformed.
    """
    trial = dict(params_dict)
    missing: List[str] = []
    while len(missing) < limit:
        try:
            render_parameters(contents, trial)
            break
        except UndefinedError as e:
            match = _UNDEFINED_NAME.match(str(e))
            if match is None or match.group(1) in trial:
                break
            missing.append(match.group(1))
            trial[match.group(1)] = ""
    return missing


@functools.lru_cache(maxsize=16)
def _build_template(contents: str) -> Template:
    """Compile a build file's text as a parameter template, cached on the text.

    Compiling a large build.yaml costs far more than rendering it, and the same text
    is often rendered many times with different parameters (a test grid, or a CLI
    session rendering one recipe repeatedly). A compiled Template holds no render
    state, so one instance can be rendered any number of times.

    :param contents: the build file's text, with ``$${...}`` variables and
        ``<% ... %>`` blocks.
    :returns: the compiled template, rendering undefined names as errors.
    :raises jinja2.exceptions.TemplateSyntaxError: when ``contents`` is not a valid
        template (not cached, so a fixed file compiles again).
    """
    return _parameters_env().from_string(contents)


def _parameters_env() -> Environment:
    """The Jinja environment for build/environment parameter templates."""
    return Environment(
        undefined=StrictUndefined,
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )


def apply_parameters(contents, params, params_from_file, build_folder_path):
    """Render a build file's text with its parameters.

    The parameters are ``params_from_file`` with each ``params`` entry
    (``name=xyz``, ``name0.name1=abc``, ...) applied over it; when there are any,
    they are also written to ``BUILD_PARAMETERS_APPLIED_FILE`` in
    ``build_folder_path``. It renders with ``render_parameters``, whose compiled
    template is cached on ``contents`` (``_build_template``), so rendering the same
    text again only re-renders it.

    :param contents: the build file's text.
    :param params: ``key=value`` overrides; a dotted key sets a nested value.
    :param params_from_file: the parameters read from the parameter files (updated
        in place by ``params``).
    :param build_folder_path: directory to write the applied parameters to.
    :returns: the rendered text.
    :raises jinja2.exceptions.TemplateSyntaxError: when the text is not a valid
        template.
    :raises jinja2.exceptions.UndefinedError: when the text uses an undefined name.
    :raises Exception: when a ``params`` entry is not ``key=value``, or a dotted key
        runs through a value that is not a mapping.
    """
    params_dict = parse_params(params, params_from_file)
    params_replacement = render_parameters(contents, params_dict)
    if len(params_dict) > 0:
        params_applied_path = os.path.join(
            build_folder_path, BUILD_PARAMETERS_APPLIED_FILE
        )
        with open(params_applied_path, "w", encoding="utf-8") as f:
            f.write(yaml.safe_dump(params_dict))
    return params_replacement


def parse_params(params, params_from_file):
    data = params_from_file
    for param in params:
        data = add_parameter(data, param)
    return data


def process_build_validation_response(validate_response):
    """
    validation response contains array of 'errors' and 'warnings'

    process those two arrays, return as a single array
    returns: single processed array
    """

    def adapt_response(validation, level):
        validation["level"] = level
        summary, separator, detail = validation.get(level).partition("\n")
        validation["summary"] = summary
        validation["detail"] = detail
        try:
            solution = validation.get("solution")
            solution_dict = json.loads(solution)
            if solution_dict and "json_patches" in solution_dict:
                validation["json_patch"] = solution_dict.get("json_patches")
            else:
                raise Exception
        except:
            validation["json_patch"] = None
        return validation

    errs = [adapt_response(x, "error") for x in validate_response.get("errors", [])]
    warnings = [
        adapt_response(x, "warning") for x in validate_response.get("warnings", [])
    ]
    return errs + warnings


def add_parameter(data, param):
    """Add a parameter noted as 'key=value', where key allows a dot notation."""
    key_value = param.split("=", 1)
    if len(key_value) != 2:
        raise Exception(
            f"Invalid parameter {param}. Parameters must be written in the format 'key=value'."
        )
    return add_key_value(data, key_value[0].strip(), key_value[1].strip())


def add_key_value(data, key, value):
    """Add a key/value pair to the data structure, where key allows a dot notation.
    For example, key='key.subkey.subsubkey' and value='value' will be added to the data structure as
    { "key": { "subkey": { "subsubkey": "value"}}}
    and a new data structure is returned
    """

    def add_branch(data_rec, prefix, key_vector, value):
        key = key_vector[0]
        if not isinstance(data_rec, dict):
            raise Exception(
                f"Error: param {prefix}.{key} cannot be used because the prefix {prefix} is already in use."
            )

        if len(key_vector) == 1:
            data_rec[key] = value
        else:
            data_rec[key] = add_branch(
                data_rec[key] if key in data_rec else {},
                f"{prefix}.{key}",
                key_vector[1:],
                value,
            )
        return data_rec

    return add_branch(data, "", key.split("."), value)


def build_updated_yaml(build_yaml_dict, json_patches):
    """
    accepts original yaml as a python dictionary, array of json_patches
    returns: yaml string with applied updates to original yaml
    """
    if (
        not build_yaml_dict
        or not isinstance(build_yaml_dict, dict)
        or not json_patches
        or not isinstance(json_patches, list)
        or len(json_patches) < 1
    ):
        return None

    try:
        return apply_patch(doc=build_yaml_dict, patch=json_patches)
    except Exception as e:
        return {"error": f"Could not apply patches to build file: {e}"}


def safely_load_yaml_file(yaml_path: str, callback):
    """
    safely loads yaml from provided file path
    """
    try:
        with open(yaml_path, "r", encoding="utf-8") as file:
            yaml_str = file.read()
        return yaml_str
    except FileNotFoundError:
        if callback is not None:
            callback(
                callback_event="error",
                callback_args={"reason": f"The file {yaml_path} could not be found"},
            )
            return None
    except Exception as e:
        if callback is not None:
            callback(
                callback_event="error",
                callback_args={
                    "reason": f"Error occurred while loading yaml file: {e}"
                },
            )
            return None


def get_yaml_diff(build_yaml_dict: dict, validation: dict):
    json_patch = validation.get("json_patch")
    if not json_patch:
        return None

    return build_updated_yaml(
        build_yaml_dict,
        json_patch,
    )


def get_yaml_patches_in_steps(original_build_yaml_dict: dict, validations: dict):
    """
    applies each jsonpatch to the the updated yaml after the prior patch

    updates validation["updated_yaml"] in place in validations
    if there is a patch that works
    """
    next_build_yaml_dict = original_build_yaml_dict
    for validation in validations:
        updated_yaml_dict = get_yaml_diff(next_build_yaml_dict, validation)

        # get_yaml_diff returns None when there is no patch to apply, and a dict
        # carrying an "error" key when a patch fails to apply. In both cases the
        # build state must not advance and no updated_yaml is recorded. Any other
        # dict (including an empty one) is a successfully applied patch.
        if isinstance(updated_yaml_dict, dict) and "error" not in updated_yaml_dict:
            validation["updated_yaml"] = yaml.safe_dump(updated_yaml_dict)
            next_build_yaml_dict = updated_yaml_dict

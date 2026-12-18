# SPDX-License-Identifier: Apache-2.0

"""``gb environment render-templates``: every environment template, rendered and created.

The environment templates are ``<templates-dir>/<name>/environment.yaml`` (by
default the shipped ``configurations/templates/environments/``), each with an
``example-parameters.yaml`` showing its keys. A developer keeps one parameter
file per template, ``<params-dir>/<name>.yaml``, outside the repo. This renders
each template that has one, as ``gb environment generate`` does, and creates the
result at path ``<name>``:

* ``local``: in the GB home's assets (``space://home/environments/<name>``), with
  the template's other files (e.g. ``steps/``) beside it. No server.
* ``remote``: in one space through gbserver (``space://environments/<name>``).
"""

import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gbcli.services.service_environment import (
    EnvironmentServiceError,
    create_local_content,
    create_remote_content,
    environment_generate,
    home_envs_root,
)

TEMPLATE_FILE = "environment.yaml"
EXAMPLE_PARAMETERS_FILE = "example-parameters.yaml"
# Files of a template dir that are not copied beside the rendered environment.
_NOT_EXTRAS = (TEMPLATE_FILE, EXAMPLE_PARAMETERS_FILE)
# Space variables that name a template's rendered environment (printed after a
# remote run, since no API sets space variables).
SPACE_VARIABLES = {"skypilot-slurm": "SKYPILOT_SLURM_ENVIRONMENT_URI"}
LOCAL, REMOTE = "local", "remote"


@dataclass
class RenderTemplatesResult:
    """What a render-templates run did.

    ``rendered`` maps a template name to its URI. ``skipped`` are templates with
    no parameter file, ``unmatched`` parameter files with no template,
    ``not_uploaded`` (remote) template files ``create`` could not send, and
    ``failed`` the templates not created when a remote create failed.
    """

    target: str
    rendered: Dict[str, str] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)
    unmatched: List[str] = field(default_factory=list)
    not_uploaded: Dict[str, List[str]] = field(default_factory=dict)
    failed: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    dry_run: bool = False


def default_templates_dir() -> Path:
    """The shipped templates: ``<configurations>/templates/environments``.

    Raises:
        EnvironmentServiceError: No configurations root is found.
    """
    # Local import: gbserver.types.constants is only needed here.
    from gbserver.types.constants import find_configurations_root

    root = find_configurations_root()
    if root is None:
        raise EnvironmentServiceError(
            "no configurations/ directory found; pass --templates-dir"
        )
    return root / "templates" / "environments"


def match_templates(
    params_dir: Path, templates_dir: Path
) -> Tuple[List[Tuple[str, Path, Path]], List[str], List[str]]:
    """Pair ``params_dir/<name>.yaml`` with ``templates_dir/<name>/environment.yaml``.

    Args:
        params_dir: The parameter files.
        templates_dir: The template dirs.

    Returns:
        ``(name, template dir, parameter file)`` for each pair, the template
        names with no parameter file, and the parameter files with no template.

    Raises:
        EnvironmentServiceError: Either directory does not exist.
    """
    for label, d in (("parameter", params_dir), ("templates", templates_dir)):
        if not d.is_dir():
            raise EnvironmentServiceError(f"{d}: no such {label} directory")
    names = sorted(p.parent.name for p in templates_dir.glob(f"*/{TEMPLATE_FILE}"))
    matched, skipped = [], []
    for name in names:
        params = params_dir / f"{name}.yaml"
        if params.is_file():
            matched.append((name, templates_dir / name, params))
        else:
            skipped.append(name)
    unmatched = sorted(str(p) for p in params_dir.glob("*.yaml") if p.stem not in names)
    return matched, skipped, unmatched


def template_extras(template_dir: Path) -> List[Path]:
    """The template dir's files to copy beside the rendered environment."""
    return sorted(p for p in template_dir.iterdir() if p.name not in _NOT_EXTRAS)


def copy_template_extras(template_dir: Path, dest: Path) -> None:
    """Copy the template dir's other files (e.g. ``steps/``) into ``dest``.

    Args:
        template_dir: The template's directory.
        dest: The rendered environment's directory.
    """
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for entry in template_extras(template_dir):
        if entry.is_dir():
            shutil.copytree(entry, dest / entry.name, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, dest / entry.name)


def render_template(template_dir: Path, params_file: Path) -> str:
    """Render one template from its parameter file (validated as an environment).

    Raises:
        GenerateError: A parameter has no value, or the result is invalid.
    """
    return environment_generate(str(template_dir / TEMPLATE_FILE), [str(params_file)])


def environment_render_templates(
    params_dir: str,
    target: str,
    space: Optional[str] = None,
    templates_dir: Optional[str] = None,
    dry_run: bool = False,
    token: str = "",
) -> RenderTemplatesResult:
    """Render every template that has a parameter file, and create each one.

    Every template is rendered before any is created, so a missing parameter
    changes nothing. Each is created at path ``<name>`` with ``force``, so a
    re-run replaces it.

    Args:
        params_dir: The directory of ``<name>.yaml`` parameter files.
        target: LOCAL (the GB home's assets) or REMOTE (``space``, via gbserver).
        space: The space, for REMOTE.
        templates_dir: The templates; default the shipped ones.
        dry_run: Run every check, create nothing.
        token: The gbserver token, for REMOTE.

    Returns:
        What was rendered, skipped and unmatched.

    Raises:
        GenerateError: A template does not render (it is named).
        EnvironmentServiceError: No parameter file matches a template, or a
            create failed (the message names those already created).
    """
    tdir = Path(templates_dir) if templates_dir else default_templates_dir()
    matched, skipped, unmatched = match_templates(Path(params_dir), tdir)
    if not matched:
        raise EnvironmentServiceError(
            f"no parameter file in {params_dir} matches a template in {tdir}"
        )
    result = RenderTemplatesResult(
        target=target, skipped=skipped, unmatched=unmatched, dry_run=dry_run
    )
    texts = {name: render_template(d, p) for name, d, p in matched}
    for name, template_dir, _ in matched:
        _create_one(result, name, template_dir, texts[name], space, token)
    if target == LOCAL and _old_home_layout():
        result.warnings.append(_OLD_LAYOUT_WARNING)
    return result


def _create_one(
    result: RenderTemplatesResult,
    name: str,
    template_dir: Path,
    text: str,
    space: Optional[str],
    token: str,
) -> None:
    """Create one rendered template at path ``name``, recording it in ``result``.

    Raises:
        EnvironmentServiceError: The create failed; the message names the
            templates already created and those left.
    """
    try:
        if result.target == LOCAL:
            change = create_local_content(text, name, True, result.dry_run)
            if not result.dry_run:
                dest = home_envs_root() / "environments" / name
                copy_template_extras(template_dir, dest)
        else:
            change = create_remote_content(
                token, text, name, space, True, result.dry_run
            )
            extras = [p.name for p in template_extras(template_dir)]
            if extras:
                result.not_uploaded[name] = extras
    except EnvironmentServiceError as e:
        done = ", ".join(result.rendered) or "none"
        raise EnvironmentServiceError(f"{name}: {e} (already created: {done})") from e
    result.rendered[name] = change["uri"]
    result.warnings += change.get("warnings") or []


_OLD_LAYOUT_WARNING = (
    "your GB home still has the old layout ($GB_HOME/local-space/overlay), which"
    " nothing reads: move it by hand, see configurations/templates/environments/"
    "README.md, 'Moving an existing home'"
)


def _old_home_layout() -> bool:
    """Whether the pre-#886 ``$GB_HOME/local-space/overlay`` dir is still there."""
    return (home_envs_root().parents[2] / "local-space" / "overlay").is_dir()


def space_variable_hints(result: RenderTemplatesResult) -> List[str]:
    """``VARIABLE: <uri>`` lines for the space variables that name the results."""
    return [
        f"{SPACE_VARIABLES[name]}: {uri}"
        for name, uri in result.rendered.items()
        if name in SPACE_VARIABLES
    ]


def to_dict(result: RenderTemplatesResult) -> Dict[str, Any]:
    """The result as a JSON-ready dict, with its space-variable hints."""
    data = asdict(result)
    if result.target == REMOTE:
        data["space_variables"] = space_variable_hints(result)
    return data

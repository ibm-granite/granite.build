# SPDX-License-Identifier: Apache-2.0

"""The shared SkyPilot-on-SLURM environment template, for the recipe site tests.

configurations/templates/environments/skypilot-slurm/environment.yaml is rendered from a private
parameter file by make templated-envs (`gb environment render-templates --local`).
example-parameters.yaml beside it has a fake value for every key. Each recipe that
runs on it ships a site.example.yaml holding only the recipe's own keys, and a test
that renders the template from its example parameters and scans the recipe for
site-specific tokens. These helpers are what those tests share: the paths, the
renderer `gb environment` uses (in-process), the template's keys and the leak guard.
"""

import pathlib
import re
from typing import List, Set

import jinja2
from jinja2 import meta

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SLURM_TEMPLATE = (
    REPO_ROOT
    / "configurations"
    / "templates"
    / "environments"
    / "skypilot-slurm"
    / "environment.yaml"
)
# The templated environments (make templated-envs): one directory per template,
# TEMPLATES_DIR/<name>/, holding environment.yaml, example-parameters.yaml and any
# files copied beside the rendered environment (e.g. a steps/ directory).
TEMPLATES_DIR = REPO_ROOT / "configurations" / "templates" / "environments"
TEMPLATE_FILE = "environment.yaml"
EXAMPLE_PARAMETERS_FILE = "example-parameters.yaml"

# Tokens that identify one site's infrastructure. Case-insensitive. The
# project's public image org, quay.io/granitebuild, is not one: the step
# images live there. Site names are written with a bracket class (blue[v]ela,
# b[v]_ssh) so the pattern matches them while `git grep` for the name does not.
LEAK = re.compile(
    r"blue[v]ela|rmf\.ibm|ibm\.com|/proj/|us\.icr\.io|cil15|grp_granite"
    r"|(?<!quay\.io/)granitebuild"
    r"|mlx5_|login[0-9]+\.blue[v]ela"
    r"|data-eng|llmb-read-write|g4os|gpu-mid|b[v]_ssh|1password"
    r"|\bp[0-9]+-r[0-9]+-n[0-9]+\b",
    re.IGNORECASE,
)

# Keys a parameter file may leave out: EVAL_QOS defaults to "", and EVAL_PARTITION
# is read only when EVAL_QOS is set. A recipe with no eval lane omits both.
# IO_TIME_LIMIT defaults to "00:45:00" (the I/O steps' SLURM time limit).
OPTIONAL_KEYS = frozenset({"EVAL_QOS", "EVAL_PARTITION", "IO_TIME_LIMIT"})

_VALUE = re.compile(r"\$\$\{\s*([A-Za-z_][A-Za-z0-9_]*)")
_LOOP_VAR = re.compile(r"<%-?\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b")


def render(site_path, out_path, template=SLURM_TEMPLATE) -> str:
    """Render ``template`` from ``site_path`` into ``out_path``, as `gb environment` does.

    In-process, through ``gbcli.services.service_environment.environment_generate``:
    the build.yaml parameter syntax, a missing parameter named, and the result
    validated as an environment. Written owner-only (0600).

    Args:
        site_path: The parameter file.
        out_path: Where to write the rendered environment.yaml.
        template: The template file.

    Returns:
        The rendered text.

    Raises:
        gbcli.utils.generateutil.GenerateError: The template does not render
            (e.g. a parameter has no value, which the message names).
    """
    from gbcli.services.service_environment import environment_generate
    from gbcli.utils.generateutil import write_generated

    text = environment_generate(str(template), [str(site_path)])
    write_generated(
        text, str(out_path), [str(template), str(site_path)], overwrite=True
    )
    return text


def render_templated_env(name: str, dest: pathlib.Path) -> pathlib.Path:
    """Render a templated environment with its example parameters, as a test fixture.

    Writes ``dest/environment.yaml`` from ``TEMPLATES_DIR/<name>/environment.yaml``
    and its ``example-parameters.yaml``, and copies the rest of the template's
    directory (e.g. its own ``steps/``) into ``dest``, as ``make templated-envs`` lays
    it out in the GB home's assets.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.
        dest: The environment directory to create.

    Returns:
        ``dest``.

    Raises:
        RuntimeError: If the template does not render.
    """
    from gbcli.services.service_environment_templates import copy_template_extras
    from gbcli.utils.generateutil import GenerateError

    src = TEMPLATES_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    try:
        render(
            src / EXAMPLE_PARAMETERS_FILE,
            dest / TEMPLATE_FILE,
            template=src / TEMPLATE_FILE,
        )
    except GenerateError as e:
        raise RuntimeError(f"cannot render {name}: {e}") from e
    copy_template_extras(src, dest)
    return dest


def render_templated_home(gb_home: pathlib.Path) -> pathlib.Path:
    """Render every templated environment into a GB home, as ``make templated-envs``.

    Each ``TEMPLATES_DIR/<name>/`` template is rendered with its example parameters into
    ``gb_home/configurations/assets/home/environments/<name>/``, where the public
    space's ``file://$GB_HOME/configurations/assets`` base finds it as
    ``space://home/environments/<name>``. Point ``GB_HOME_DIR`` at ``gb_home``.

    Args:
        gb_home: The GB home directory to populate.

    Returns:
        ``gb_home``.
    """
    envs = gb_home / "configurations" / "assets" / "home" / "environments"
    for template in sorted(TEMPLATES_DIR.glob(f"*/{TEMPLATE_FILE}")):
        name = template.parent.name
        render_templated_env(name, envs / name)
    return gb_home


def value_keys(template=SLURM_TEMPLATE) -> Set[str]:
    """The keys the template substitutes as $${KEY}, loop variables excluded."""
    text = pathlib.Path(template).read_text(encoding="utf-8")
    return set(_VALUE.findall(text)) - set(_LOOP_VAR.findall(text))


def undeclared_keys(template=SLURM_TEMPLATE) -> Set[str]:
    """Every key the template reads, in a value or a <% %> block."""
    jenv = jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )
    text = pathlib.Path(template).read_text(encoding="utf-8")
    return meta.find_undeclared_variables(jenv.parse(text))


def leak_hits(files) -> List[str]:
    """`path:line: token` for every LEAK match in the text files given."""
    hits = []
    for p in files:
        try:
            text = pathlib.Path(p).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            m = LEAK.search(line)
            if m:
                hits.append(
                    f"{pathlib.Path(p).relative_to(REPO_ROOT)}:{n}: {m.group(0)}"
                )
    return hits

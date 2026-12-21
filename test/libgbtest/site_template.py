# SPDX-License-Identifier: Apache-2.0

"""The shared SkyPilot-on-SLURM environment template, for the recipe site tests.

configurations/templates/environments/skypilot-slurm/environment.yaml is rendered from a private
parameter file by make templated-envs (scripts/setup-templated-envs.sh, which runs
scripts/render-env.sh per template). example-parameters.yaml beside it has a
fake value for every key. Each recipe that runs on it ships a site.example.yaml
holding only the recipe's own keys, and a test that renders the template from its
example parameters and scans the recipe for site-specific tokens. These helpers are
what those tests share: the paths, the renderer run as render-env.sh runs
it, the template's keys and the leak guard.
"""

import os
import pathlib
import re
import shutil
import subprocess
import sys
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
RENDER_ENV_TEMPLATE = REPO_ROOT / "scripts" / "render_env_template.py"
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
# UV_CACHE_DIR defaults to "", which keeps gbserver's <workdir>/.sky_uv default.
OPTIONAL_KEYS = frozenset(
    {"EVAL_QOS", "EVAL_PARTITION", "IO_TIME_LIMIT", "UV_CACHE_DIR"}
)

_VALUE = re.compile(r"\$\$\{\s*([A-Za-z_][A-Za-z0-9_]*)")
_LOOP_VAR = re.compile(r"<%-?\s*for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b")


def render(site_path, out_path, template=SLURM_TEMPLATE) -> subprocess.CompletedProcess:
    """scripts/render_env_template.py TEMPLATE SITE OUT, as a subprocess."""
    return subprocess.run(
        [
            sys.executable,
            str(RENDER_ENV_TEMPLATE),
            str(template),
            str(site_path),
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "GBSERVER_MODE": "standalone"},
    )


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
    src = TEMPLATES_DIR / name
    dest.mkdir(parents=True, exist_ok=True)
    proc = render(
        src / EXAMPLE_PARAMETERS_FILE,
        dest / TEMPLATE_FILE,
        template=src / TEMPLATE_FILE,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cannot render {name}: {proc.stderr.strip()}")
    for entry in src.iterdir():
        if entry.name in (TEMPLATE_FILE, EXAMPLE_PARAMETERS_FILE):
            continue
        if entry.is_dir():
            shutil.copytree(entry, dest / entry.name, dirs_exist_ok=True)
        else:
            shutil.copy2(entry, dest / entry.name)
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

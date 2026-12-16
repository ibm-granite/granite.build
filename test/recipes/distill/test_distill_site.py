# SPDX-License-Identifier: Apache-2.0

"""recipes/distill/: the SLURM environment template the recipes run on, and their example site file.

The template (configurations/templates/environments/skypilot-slurm/environment.yaml)
is rendered from its own example-parameters.yaml, the way make templated-envs
renders it, by scripts/render_env_template.py run as a subprocess, so these tests
exercise the real gb CLI parameter syntax (dollar-dollar-brace values, <% %> blocks).

The example site file holds only the recipes' own keys: the environment is the
space's templated one, named by the SKYPILOT_SLURM_ENVIRONMENT_URI space variable.

The leak guard walks every file under recipes/distill/ and the template: nothing
site-specific may be committed there, only in a private site file.
"""

import pathlib
import re

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    LEAK,
    OPTIONAL_KEYS,
    REPO_ROOT,
    SLURM_TEMPLATE,
    leak_hits,
    render,
    undeclared_keys,
    value_keys,
)
from libgbtest.templated_envs import templated_env_dir

_DISTILL = REPO_ROOT / "recipes" / "distill"
_TEMPLATE = SLURM_TEMPLATE
_SITE = _DISTILL / "site.example.yaml"
_ENV_EXAMPLE = SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE
_LOCAL_SPACE = REPO_ROOT / "configurations" / "spaces" / "local" / "space.yaml"
_SPACE_VARIABLE = "SKYPILOT_SLURM_ENVIRONMENT_URI"
_BUILDS = [_DISTILL / recipe / "build.yaml" for recipe in ("distill", "distill-eval")]
# Site paths the containerized targets write under, so must be visible inside them.
_OUTPUT_ROOTS = (
    "WORKDIR_ROOT",
    "SAGE_OUTPUT_DIR",
    "SAGE_RESULTS_DIR",
    "BFCL_OUTPUT_DIR",
    "BFCL_RESULTS_DIR",
)


# The developer's rendered skypilot-slurm environment (make templated-envs), when
# they have one: the tests comparing against it skip otherwise, since the site's own
# environment is no longer in the public repo. Same path as the build tests' gate
# (``templated_env_dir``). Looked up at import on purpose: test/recipes/conftest.py
# points GB_HOME_DIR at an empty temp dir for every test, so at test time it would
# never find the developer's environment.
_REAL_ENV_PATH = templated_env_dir("skypilot-slurm") / "environment.yaml"


def _real_env() -> pathlib.Path:
    """The rendered environment found at import (see ``_REAL_ENV_PATH``).

    Returns:
        The path to its ``environment.yaml``, which may not exist.
    """
    return _REAL_ENV_PATH


_GBSERVER_TEMPLATE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}")

# The keys the distill recipes' build files read that their parameters.yaml don't
# default: exactly what the example site file holds.
_RECIPE_KEYS = {
    "ENVIRONMENT_URI",
    "WORKDIR_ROOT",
    "TEACHER_MODEL_URI",
    "STUDENT_MODEL_URI",
    "DATASET_URI",
    "DATASET_SPLITS",
    "SMOKE_DATASET_URI",
    "CHAT_TEMPLATE_URI",
    "GPU_ACCELERATOR",
    "GPU_PARTITION",
    "CPU_PARTITION",
    "EVAL_PARTITION",
    "EVAL_ACCELERATOR",
    "EXPORT_PARTITION",
    "EVAL_IMAGE_REGISTRY",
    "NCCL_IB_HCA",
    "SAGE_OUTPUT_DIR",
    "SAGE_RESULTS_DIR",
    "BFCL_OUTPUT_DIR",
    "BFCL_RESULTS_DIR",
    "OE_EVAL_BCB_API_URL",
}

# Recipe keys that name the environment's partitions, so must equal its parameter
# file's. EVAL_PARTITION is not one: it may be any partition, and the template only
# reads it (optionally) for an eval lane with its own QOS.
_SHARED_KEYS = {"GPU_PARTITION", "CPU_PARTITION"}


def _load(path: pathlib.Path) -> dict:
    """Load a YAML mapping.

    Args:
        path: The YAML file.

    Returns:
        Its top-level mapping.
    """
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _site() -> dict:
    """The recipes' example site file, recipes/distill/site.example.yaml."""
    return _load(_SITE)


def _env_params() -> dict:
    """The skypilot-slurm template's example parameter file."""
    return _load(_ENV_EXAMPLE)


def _render(site_path, tmp_path):
    out = tmp_path / "rendered.yaml"
    proc = render(site_path, out)
    assert proc.returncode == 0, proc.stderr
    return out.read_text(encoding="utf-8")


@pytest.fixture(name="rendered_example")
def _rendered_example(tmp_path):
    return _render(_ENV_EXAMPLE, tmp_path)


def test_example_site_is_a_flat_mapping():
    site = _site()
    assert isinstance(site, dict)
    for key in site:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), key


def test_template_renders_from_example(rendered_example):
    assert "$${" not in rendered_example
    assert "<%" not in rendered_example
    assert isinstance(yaml.safe_load(rendered_example), dict)


def test_rendered_env_shape(rendered_example):
    site = _env_params()
    env = yaml.safe_load(rendered_example)
    assert env["name"] == site["ENV_NAME"]
    assert env["type"] == "Skypilot"
    assert env["subtype"] == "slurm"
    # The values build files reference as {{ environment.variables.NAME }}.
    names = ("GPU_PARTITION", "CPU_PARTITION", "GPU_TYPE")
    assert env["variables"] == {name: site[name] for name in names}
    cfg = env["config"]
    assert cfg["default_cloud"] == "slurm"
    assert list(cfg["cloud_config"]["slurm"]["cluster_configs"]) == [cfg["cluster"]]
    (block,) = cfg["cluster_ssh_configs"]["slurm"]
    assert block["Host"] == cfg["cluster"]
    assert isinstance(block["HostName"], list)
    assert block["HostName"] == site["LOGIN_HOSTS"]
    assert len(block["HostName"]) == len(site["LOGIN_HOSTS"])
    assert block["IdentityKey"] == site["SSH_KEY_SECRET"]
    mounts = cfg["cloud_config"]["slurm"]["cluster_configs"][cfg["cluster"]][
        "container_mounts"
    ]
    assert len(mounts) == len(site["CONTAINER_MOUNTS"])


def test_gbserver_templates_pass_through(rendered_example):
    template = _TEMPLATE.read_text(encoding="utf-8")
    found = _GBSERVER_TEMPLATE.findall(template)
    for t in found:
        assert t in rendered_example, t
    if _real_env().is_file():
        source = _real_env().read_text(encoding="utf-8")
        assert sorted(_GBSERVER_TEMPLATE.findall(source)) == sorted(found)


def test_every_template_key_is_in_the_example_parameters():
    """Every required key; the optional eval-lane ones are commented out there."""
    site = set(_env_params()) | OPTIONAL_KEYS
    values = value_keys()
    assert values, "the template uses no site values"
    assert values <= site, sorted(values - site)
    undeclared = undeclared_keys()
    assert undeclared <= site, sorted(undeclared - site)


def test_example_site_holds_only_the_recipes_own_keys():
    site = set(_site())
    assert not _RECIPE_KEYS - site, sorted(_RECIPE_KEYS - site)
    assert not site - _RECIPE_KEYS, sorted(site - _RECIPE_KEYS)


def test_environment_is_the_spaces_slurm_environment():
    assert _site()["ENVIRONMENT_URI"] == f"{{{{ space.variables.{_SPACE_VARIABLE} }}}}"
    assert _SPACE_VARIABLE in _load(_LOCAL_SPACE)["variables"]


def test_example_site_agrees_with_the_example_environment():
    site, env = _site(), _env_params()
    for key in _SHARED_KEYS:
        assert site[key] == env[key], key


def _keys_the_builds_need() -> set:
    """The keys the distill builds read that their parameters.yaml don't default.

    The builds' guards name deliberately undefined, mixed-case keys (for example
    ``RUN_NAME_must_be_set_per_run_...``) so that a bad value fails the render with
    a readable message. They are not site keys, so only all-uppercase names count.

    Returns:
        The union, over distill and distill-eval, of the keys a site file supplies.
    """
    need = set()
    for build in _BUILDS:
        defaults = set(_load(build.parent / "parameters.yaml"))
        need |= {k for k in undeclared_keys(build) - defaults if k.isupper()}
    return need


def test_recipe_keys_are_what_the_builds_need():
    need = _keys_the_builds_need()
    assert need == _RECIPE_KEYS, (
        f"builds need but not listed: {sorted(need - _RECIPE_KEYS)}; "
        f"listed but not needed: {sorted(_RECIPE_KEYS - need)}"
    )


def test_output_roots_are_visible_in_the_container():
    """The targets run in containers, which see only the environment's mounts and
    cluster workdir: the example's output roots are under one of the example
    environment's."""
    site, env = _site(), _env_params()
    roots = [m["container_path"] for m in env["CONTAINER_MOUNTS"]]
    roots.append(env["CLUSTER_WORKDIR"])
    for key in _OUTPUT_ROOTS:
        path = pathlib.PurePosixPath(site[key])
        assert any(path.is_relative_to(r) for r in roots), (key, site[key])


def test_example_site_uris_are_full_uris():
    for key, value in _site().items():
        if key.endswith("_URI") and key not in (
            "OE_EVAL_BCB_API_URL",
            "ENVIRONMENT_URI",
        ):
            assert re.match(r"[a-z][a-z0-9+]*://", str(value)), (key, value)


def test_no_site_specific_tokens_under_recipes_distill():
    files = [p for p in _DISTILL.rglob("*") if p.is_file()]
    assert _SITE in files
    hits = leak_hits([*files, _TEMPLATE])
    assert not hits, "\n".join(hits)


def test_leak_guard_matches_the_source_env():
    """The guard would catch the values this template was derived from."""
    if not _real_env().is_file():
        pytest.skip("source environment not present")
    with open(_real_env(), encoding="utf-8") as f:
        real = yaml.safe_load(f)
    site = _site_from_real_env(real)
    for key in ("CLUSTER", "SLURM_ACCOUNT", "SHARED_WORKDIR", "SSH_USER"):
        assert LEAK.search(str(site[key])), key
    for host in site["LOGIN_HOSTS"]:
        assert LEAK.search(host), host


def _gpu_constraint(cfg, cc):
    """The GPU constraint of a rendered environment, wherever its template version put it.

    Args:
        cfg: The environment's ``config``.
        cc: Its one ``cloud_config.slurm.cluster_configs`` entry.

    Returns:
        The GPU partition's ``constraint``; for an environment rendered before it
        moved there, the env-wide ``config.sbatch_options.constraint``; else ``""``.
    """
    gpu = (cc.get("partition_configs") or {}).get(cfg["zone"]) or {}
    if "constraint" in (gpu.get("sbatch_options") or {}):
        return gpu["sbatch_options"]["constraint"]
    return (cfg.get("sbatch_options") or {}).get("constraint", "")


def _site_from_real_env(env):
    """The site values that reproduce env, read from env itself.

    Raises:
        pytest.fail.Exception: If env has no `variables:`, so it was rendered from the
            template before #906; it can't be compared, and re-rendering fixes it.
    """
    if "variables" not in env:
        pytest.fail(
            "the rendered skypilot-slurm environment predates the template's "
            "`variables:` (#906); re-run `make templated-envs ENV_PARAMS_DIR=<dir>`"
        )
    cfg = env["config"]
    slurm = cfg["cloud_config"]["slurm"]
    (cluster,) = slurm["cluster_configs"]
    cc = slurm["cluster_configs"][cluster]
    cpu_partition = env["variables"]["CPU_PARTITION"]
    (ssh,) = cfg["cluster_ssh_configs"]["slurm"]
    cache = cfg["slurm_image_cache"]
    hf_pull = next(
        a for a in env["assetstores"] if a["store_uri"] == "space://assetstores/hf"
    )
    site = {
        "ENV_NAME": "rendered-for-comparison",
        "CLUSTER": cfg["cluster"],
        "GPU_PARTITION": cfg["zone"],
        "CPU_PARTITION": cpu_partition,
        "GPU_CONSTRAINT": _gpu_constraint(cfg, cc),
        "SLURM_ACCOUNT": slurm["sbatch_options"]["account"],
        "SLURM_QOS": slurm["sbatch_options"]["qos"],
        "CPU_QOS": cc["partition_configs"][cpu_partition]["sbatch_options"]["qos"],
        # The source env has no eval-lane entry: its evals share the GPU partition.
        "EVAL_PARTITION": cfg["zone"],
        "EVAL_QOS": "",
        "SHARED_WORKDIR": cfg["shared_workdir"],
        "CLUSTER_WORKDIR": cc["workdir"],
        "CLUSTER_TMPDIR": cc["tmpdir"],
        "CONTAINER_MOUNTS": [
            {"container_path": k, "host_path": v["host_path"], "mode": v["mode"]}
            for k, v in cc["container_mounts"].items()
        ],
        "IMAGE_CACHE_SHARE_PATH": cache["share_path"],
        "LOGIN_HOSTS": ssh["HostName"],
        "SSH_USER": ssh["User"],
        "SSH_KEY_SECRET": ssh["IdentityKey"],
        "HF_CACHE_PATH": hf_pull["pull"][0]["config"]["cache_path"],
        "GPU_TYPE": env["variables"]["GPU_TYPE"],
    }
    # Values the template derives from one key rather than repeating it.
    assert cluster == cfg["cluster"] == ssh["Host"]
    assert env["variables"]["GPU_PARTITION"] == cfg["zone"]
    assert env["variables"]["CPU_PARTITION"] == cpu_partition
    assert cache["partition"] == cpu_partition
    assert cfg["steps"]["hfpull"]["zone"] == cpu_partition
    assert cfg["steps"]["hfpush"]["zone"] == cpu_partition
    assert cache["sbatch_options"] == {
        "account": site["SLURM_ACCOUNT"],
        "qos": site["CPU_QOS"],
    }
    return site


def test_real_values_reproduce_the_source_env(tmp_path):
    if not _real_env().is_file():
        pytest.skip("source environment not present")
    with open(_real_env(), encoding="utf-8") as f:
        real = yaml.safe_load(f)
    site_path = tmp_path / "site.yaml"
    site_path.write_text(yaml.safe_dump(_site_from_real_env(real)), encoding="utf-8")
    rendered = yaml.safe_load(_render(site_path, tmp_path))
    real.pop("name")
    assert rendered.pop("name") == "rendered-for-comparison"
    assert rendered == real


def _partition_configs(site, tmp_path):
    site_path = tmp_path / "site.yaml"
    site_path.write_text(yaml.safe_dump(site), encoding="utf-8")
    cfg = yaml.safe_load(_render(site_path, tmp_path))["config"]
    (cc,) = cfg["cloud_config"]["slurm"]["cluster_configs"].values()
    return cfg, cc["partition_configs"]


def test_eval_qos_gets_its_own_partition_entry(tmp_path):
    site = _env_params()
    site["EVAL_PARTITION"] = "gpu-preemptible"
    site["EVAL_QOS"] = "burst"
    cfg, parts = _partition_configs(site, tmp_path)
    # The eval partition also keeps the GPU constraint, as the GPU partition does.
    assert parts["gpu-preemptible"] == {
        "sbatch_options": {"qos": "burst", "constraint": site["GPU_CONSTRAINT"]}
    }
    assert parts[site["CPU_PARTITION"]] == {"sbatch_options": {"qos": site["CPU_QOS"]}}
    # The env-wide QOS, which the training targets use, is unchanged.
    assert cfg["cloud_config"]["slurm"]["sbatch_options"]["qos"] == site["SLURM_QOS"]


@pytest.mark.parametrize(
    "partition,qos",
    [("gpu-preemptible", ""), ("GPU", "burst"), ("CPU", "burst")],
    ids=["empty-qos", "eval-on-gpu-partition", "eval-on-cpu-partition"],
)
def test_eval_qos_adds_nothing_when_not_needed(tmp_path, partition, qos):
    site = _env_params()
    site["EVAL_PARTITION"] = {
        "GPU": site["GPU_PARTITION"],
        "CPU": site["CPU_PARTITION"],
    }.get(partition, partition)
    site["EVAL_QOS"] = qos
    _, parts = _partition_configs(site, tmp_path)
    assert set(parts) == {site["CPU_PARTITION"], site["GPU_PARTITION"]}


def test_the_eval_lane_keys_may_be_left_out(tmp_path):
    site = _env_params()
    # The example leaves them out (commented), as most sites do.
    assert not OPTIONAL_KEYS & set(site), sorted(OPTIONAL_KEYS & set(site))
    _, parts = _partition_configs(site, tmp_path)
    assert set(parts) == {site["CPU_PARTITION"], site["GPU_PARTITION"]}


def test_an_eval_qos_needs_an_eval_partition(tmp_path):
    site = _env_params()
    site["EVAL_QOS"] = "burst"
    site.pop("EVAL_PARTITION", None)
    site_path = tmp_path / "site.yaml"
    site_path.write_text(yaml.safe_dump(site), encoding="utf-8")
    proc = render(site_path, tmp_path / "rendered.yaml")
    assert proc.returncode == 2, proc.stderr
    assert "EVAL_PARTITION" in proc.stderr


def test_empty_gpu_constraint_drops_the_directive(tmp_path):
    site = _env_params()
    site["GPU_CONSTRAINT"] = ""
    site_path = tmp_path / "site.yaml"
    site_path.write_text(yaml.safe_dump(site), encoding="utf-8")
    cfg = yaml.safe_load(_render(site_path, tmp_path))["config"]
    assert "sbatch_options" not in cfg
    # The CPU I/O steps carry only their time limit: no constraint to clear.
    for slug in ("hfpull", "hfpush", "s3pull", "s3push"):
        assert cfg["steps"][slug]["launcher_config"]["sbatch_options"] == {
            "time": "00:45:00"
        }, slug
    assert cfg["steps"]["hfpull"]["zone"] == site["CPU_PARTITION"]


def test_a_render_without_variables_asks_for_a_re_render(tmp_path):
    """A home environment rendered before the template had `variables:` (#906)."""
    env = yaml.safe_load(_render(_ENV_EXAMPLE, tmp_path))
    env.pop("variables")
    with pytest.raises(pytest.fail.Exception, match="make templated-envs"):
        _site_from_real_env(env)

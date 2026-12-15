# SPDX-License-Identifier: Apache-2.0

"""Checks against the image's own Open-Instruct source and venv.

They skip where that source is absent (the repo venv). Run them in the image,
with this step directory mounted, after a build or an Open-Instruct pin bump:

    # The image has no uv; `uv pip check` runs the Dockerfile's uv stage, mounted.
    UV=ghcr.io/astral-sh/uv:0.13.5@sha256:\\
32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff
    podman pull "$UV"
    podman run --rm --platform linux/amd64 --security-opt label=disable \\
      --entrypoint bash \\
      --mount type=image,source="$UV",destination=/opt/gb-uv \\
      -v "$PWD:/step:ro" <IMAGE_REF> \\
      -c 'PATH=/opt/gb-uv:$PATH python -m pytest -p no:cacheprovider \\
            /step/test/test_grpo_flags_in_image.py'

OPEN_INSTRUCT_HOME (default /opt/open-instruct) points them at another checkout.
"""

import ast
import importlib.metadata
import os
import pathlib
import re
import shutil
import tomllib

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_OI_HOME = pathlib.Path(os.environ.get("OPEN_INSTRUCT_HOME", "/opt/open-instruct"))
_OI = _OI_HOME / "open_instruct"
_GRPO = _OI / "grpo_fast.py"

pytestmark = pytest.mark.skipif(
    not _GRPO.is_file(), reason=f"no Open-Instruct source at {_OI_HOME}"
)

# The dataclasses grpo_fast.py's parser is built from (its __main__), and where.
_PARSER_CLASSES = [
    ("grpo_utils.py", "GRPOExperimentConfig"),
    ("olmo_core_utils.py", "ExperimentConfig"),
    ("olmo_core_utils.py", "TrainingConfig"),
    ("olmo_core_utils.py", "LoggingConfig"),
    ("olmo_core_utils.py", "CheckpointConfig"),
    ("dataset_transformation.py", "TokenizerConfig"),
    ("model_utils.py", "ModelConfig"),
    ("data_loader.py", "StreamingDataLoaderConfig"),
    ("data_loader.py", "VLLMConfig"),
    ("environments/tools/utils.py", "EnvsConfig"),
]


def _fields(path: pathlib.Path, cls: str) -> set[str]:
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            return {
                s.target.id
                for s in node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            }
    raise AssertionError(f"no class {cls} in {path}")


def _flags() -> set[str]:
    out: set[str] = set()
    for rel, cls in _PARSER_CLASSES:
        out |= _fields(_OI / rel, cls)
    return out


def _owned() -> list[str]:
    text = (_STEP_DIR / "macros" / "validate.j2").read_text()
    return re.findall(r'"(\w+)"', re.search(r"set owned = \[(.*?)\]", text).group(1))


def _run_script_flags() -> set[str]:
    text = (_STEP_DIR / "src" / "openinstruct_rl_run.sh").read_text()
    return set(re.findall(r"^\s+--(\w+) ", text, re.M)) | set(
        re.findall(r"\(--(\w+) ", text)
    )


def test_parser_classes_are_still_these():
    main = _GRPO.read_text().split('if __name__ == "__main__":')[1]
    for _, cls in _PARSER_CLASSES:
        if cls in (
            "ExperimentConfig",
            "TrainingConfig",
            "LoggingConfig",
            "CheckpointConfig",
        ):
            continue  # GRPOExperimentConfig's bases
        assert cls in main, cls


def test_owned_flags_exist():
    missing = [f for f in _owned() if f not in _flags()]
    assert not missing


def test_flags_the_run_script_passes_exist():
    missing = sorted(
        f for f in _run_script_flags() if f.islower() and "_" in f and f not in _flags()
    )
    assert not missing


def test_no_flag_is_a_proper_prefix_of_an_owned_one():
    owned = _owned()
    clashes = [
        (f, o)
        for f in _flags()
        for o in owned
        if f != o and f not in owned and o.startswith(f)
    ]
    assert not clashes


def test_patches_are_in():
    assert "allow_abbrev=False" in _GRPO.read_text()
    gtu = (_OI / "ground_truth_utils.py").read_text()
    assert "class GeneralRMVerifier(VerifierFunction)" in gtu
    assert "class GeneralIdentityRMVerifier(VerifierFunction)" in gtu
    assert "def _code_api_auth_headers()" in gtu
    assert "**self._auth_headers}" in gtu


@pytest.mark.parametrize("name", ["ifeval", "gsm8k", "code"])
def test_verifiers_the_recipes_use_exist(name):
    assert f'super().__init__("{name}"' in (_OI / "ground_truth_utils.py").read_text()


def test_rays_agent_vendors_nothing():
    # The Dockerfile empties thirdparty_files, so the runtime-env agent imports the
    # venv's aiohttp stack, which the overrides keep consistent.
    try:
        import ray
    except ImportError:
        pytest.skip("ray is not installed here (a checkout, not the image)")
    vendored = (
        pathlib.Path(ray.__file__).parent
        / "_private"
        / "runtime_env"
        / "agent"
        / "thirdparty_files"
    )
    assert vendored.is_dir() and not any(vendored.iterdir())


def test_ray_starts_and_runs_a_task(tmp_path):
    # grpo_fast starts a local Ray instance; its raylet dies when the runtime-env
    # agent cannot import aiohttp (oi-v0.3.0-7-rc1: a vendored yarl too old for the
    # venv's aiohttp). CPU only, so it runs wherever the image does.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    code = (
        "import ray; ray.init(num_cpus=1, include_dashboard=False); "
        "print(ray.get(ray.remote(lambda: 42).remote())); ray.shutdown()"
    )
    # Ray's default /tmp/ray: a pytest tmp_path would push its unix sockets past
    # the 107-character limit.
    env = dict(os.environ, HOME=str(tmp_path))
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.returncode == 0 and out.stdout.strip().endswith("42"), out.stderr[-3000:]


def test_wandb_runs_disabled_without_its_core_binary(tmp_path):
    # The Dockerfile deletes wandb-core (README.md, "Scanning"); the step's
    # WANDB_MODE=disabled run must not need it.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    import wandb

    assert not (pathlib.Path(wandb.__file__).parent / "bin" / "wandb-core").exists()
    code = "import wandb; r = wandb.init(project='x'); wandb.log({'a': 1}, step=1); r.finish(); print(r.url)"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "WANDB_MODE": "disabled",
    }
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "None"


def test_both_dataset_readers_take_the_run_scripts_data_dir(tmp_path):
    # The run script passes --dataset_mixer_list <stage>/data, the directory that
    # holds the converted train.jsonl. grpo_fast reads the entry twice: its tool
    # discovery (datasets.load_dataset(<entry>), which refuses a file path) and
    # the training loader's DatasetConfig. Both must accept the directory.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(
        '{"messages": [{"role": "user", "content": "q"}], "tools": ["python"]}\n'
    )
    code = (
        "import sys\n"
        "from open_instruct.dataset_transformation import DatasetConfig\n"
        "from open_instruct.grpo_fast import _discover_tools_from_datasets\n"
        "d = sys.argv[1]\n"
        "c = DatasetConfig(dataset_name=d, dataset_split='train', dataset_revision='main')\n"
        "print(len(c.dataset), sorted(_discover_tools_from_datasets([d, '1.0'], ['train'])))\n"
    )
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}
    out = subprocess.run(
        [sys.executable, "-c", code, str(data)],
        env=env,
        cwd=_OI_HOME,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "1 ['python']"


def test_cv2_imports_and_leaves_sys_path_alone():
    # vLLM imports cv2 while its engine starts. opencv-python-headless links
    # libxcb.so.1 (the Dockerfile installs libxcb1); without it the import fails
    # and leaves site-packages/cv2 on sys.path, where cv2/typing shadows the stdlib
    # typing in vLLM's spawned engine process.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    code = (
        "import sys, cv2\n"
        "assert not any(p.rstrip('/').endswith('/cv2') for p in sys.path), sys.path\n"
        "import typing; print(typing.__file__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "/cv2/" not in out.stdout


def test_ifeval_verifier_finds_its_nltk_data():
    # The IFEval verifier (ifeval rows) tokenizes replies with NLTK: word_tokenize
    # needs punkt_tab, count_sentences punkt, and the keyword helpers the words
    # corpus. Without them the first IF reward raises LookupError and training
    # stops; the Dockerfile installs all three into the venv's nltk_data.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    code = (
        "from open_instruct.IFEvalG import instructions_util as u\n"
        "print(len(u.nltk.word_tokenize('One two. Three!')),"
        " u.count_sentences('One two. Three four.'),"
        " len(u.nltk.corpus.words.words()) > 0)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=_OI_HOME,
        env={k: v for k, v in os.environ.items() if k != "NLTK_DATA"},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["5", "2", "True"]


def test_grpo_fast_calls_wandb_only_under_with_tracking():
    # What makes deleting wandb-core safe: an upstream bump that starts wandb
    # outside `if args.with_tracking` fails here first.
    tree = ast.parse(_GRPO.read_text())
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "with_tracking" in ast.unparse(node.test):
            guarded |= {id(n) for child in node.body for n in ast.walk(child)}
    starts = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func)
        in ("wandb.init", "wandb.login", "maybe_use_ai2_wandb_entity")
    ]
    assert starts
    for call in starts:
        assert (
            id(call) in guarded
        ), f"grpo_fast.py:{call.lineno} starts wandb outside with_tracking"


def test_vllm_is_the_scan_ignored_version():
    # scan-ignore accepts vllm's advisory for this version only.
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("vllm is not installed here (a checkout, not the image)")
    assert version == "0.19.1"


def _overrides() -> dict[str, str]:
    """The ``name==version`` pins of requirements-overrides.txt."""
    text = (_STEP_DIR / "requirements-overrides.txt").read_text()
    return dict(re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)", text, re.M))


def test_every_override_is_installed():
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    pins = _overrides()
    assert pins
    wrong = {
        pkg: (importlib.metadata.version(pkg), want)
        for pkg, want in pins.items()
        if importlib.metadata.version(pkg) != want
    }
    assert not wrong


_CHECK_LINE = re.compile(r"The package `([^`]+)` requires `([A-Za-z0-9_.-]+)")


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _unexplained(check_output: str, missing_ok: frozenset = frozenset()) -> list[str]:
    """The `uv pip check` reports no deliberate choice explains.

    Explained: open-instruct requiring a package requirements-overrides.in pins (the
    image moves past upstream's own pin on purpose: litellm, wandb); a package in
    upstream's ``override-dependencies`` (its lock already goes past the bound, as
    transformers does vLLM's); and a ``missing_ok`` package that is not installed.
    Any other report is a gap in the compiled overrides.
    """
    pins = (_STEP_DIR / "requirements-overrides.in").read_text()
    pinned = {_canonical(n) for n in re.findall(r"^([A-Za-z0-9_.-]+)==", pins, re.M)}
    project = tomllib.loads((_OI_HOME / "pyproject.toml").read_text())
    overridden = {
        _canonical(re.split(r"[<>=!~;\s\[]", spec, maxsplit=1)[0])
        for spec in project.get("tool", {})
        .get("uv", {})
        .get("override-dependencies", [])
    }
    bad = []
    for line in check_output.splitlines():
        if "requires" not in line:
            continue
        m = _CHECK_LINE.search(line)
        if not m:
            bad.append(line.strip())
            continue
        by, dep = _canonical(m[1]), _canonical(m[2])
        if by == "open-instruct" and dep in pinned:
            continue
        if dep in overridden:
            continue
        if dep in missing_ok and "not installed" in line:
            continue
        bad.append(line.strip())
    return bad


def _pip_check_problems(
    returncode: int, output: str, missing_ok: frozenset = frozenset()
) -> list[str]:
    """What fails the venv check: a non-zero `uv pip check` with no report (uv itself
    failing, a broken interpreter) or with a report _unexplained does not explain."""
    if returncode == 0:
        return []
    if not any("requires" in line for line in output.splitlines()):
        return [f"uv pip check exited {returncode} without a report"]
    return _unexplained(output, missing_ok)


def test_a_failed_check_needs_a_report():
    assert not _pip_check_problems(0, "")
    assert _pip_check_problems(2, "error: failed to query interpreter") == [
        "uv pip check exited 2 without a report"
    ]
    report = "The package `foo` requires `bar>=2`, but `1.0` is installed"
    assert _pip_check_problems(1, report) == [report]


def test_the_venv_is_consistent():
    # The overrides go in with --no-deps, so nothing else checks that what they
    # need is there; `uv pip check` does, less the reports _unexplained explains.
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    # The image carries no uv: the docstring's podman line mounts the build's pinned
    # uv at /opt/gb-uv and puts it on PATH.
    uv = shutil.which("uv")
    assert (
        uv
    ), "no uv on PATH: mount the Dockerfile's uv stage (see this file's docstring)"
    p = subprocess.run(
        [uv, "pip", "check", "--python", sys.executable],
        capture_output=True,
        text=True,
        check=False,
    )
    out = p.stdout + p.stderr
    assert not _pip_check_problems(p.returncode, out), out


def test_ground_truth_utils_imports():
    # grpo_fast imports it, and it imports litellm, which open-instruct pins
    # below 1.75.2 and the image moves past (README.md, "Scanning").
    import subprocess
    import sys

    if not pathlib.Path(sys.prefix).resolve().is_relative_to(_OI_HOME.resolve()):
        pytest.skip(
            f"not the image's venv (sys.prefix {sys.prefix} is outside {_OI_HOME})"
        )
    p = subprocess.run(
        [sys.executable, "-c", "import open_instruct.ground_truth_utils"],
        cwd=_OI_HOME,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr[-2000:]

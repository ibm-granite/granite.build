# SPDX-License-Identifier: Apache-2.0

"""Checks against the image's own Open-Instruct source and venv.

They skip where that source is absent (the repo venv). Run them in the image,
with this step directory mounted, after a build or an Open-Instruct pin bump:

    podman run --rm --platform linux/amd64 --entrypoint bash \\
      -v "$PWD:/step:ro" <IMAGE_REF> \\
      -c 'python -m pytest -p no:cacheprovider /step/test/test_grpo_flags_in_image.py'

OPEN_INSTRUCT_HOME (default /opt/open-instruct) points them at another checkout.
"""

import ast
import importlib.metadata
import os
import pathlib
import re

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


def test_vllm_is_the_scan_ignored_version():
    # scan-ignore accepts vllm's advisory for this version only.
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("vllm is not installed here (a checkout, not the image)")
    assert version == "0.19.1"

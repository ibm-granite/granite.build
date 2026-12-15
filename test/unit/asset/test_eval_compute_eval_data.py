# SPDX-License-Identifier: Apache-2.0

"""The bird, ifbench and nemoskills images must not ship compute-eval's problem sets.

compute-eval (a git dependency nemo-skills pulls into the bird, ifbench and
nemoskills extras) force-includes its problem sets in its wheel as
compute_eval/releases, under the NVIDIA Evaluation Dataset License, which bars
distributing them (#947). Each of the six Dockerfiles therefore deletes the
directory from the venv in the same RUN as every `uv sync` of the extras -- a
deletion in a later layer would leave the data in the earlier image layer,
besides the overlay whiteout the image gate refuses -- and asserts after the
install layer that it is gone, so a nemo-skills bump cannot bring it back
unnoticed. This test checks all six Dockerfiles offline, before any image is
built.
"""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_EVAL = REPO_ROOT / "steps" / "eval"
_FAMILIES = ("bird", "ifbench", "nemoskills")
_DOCKERFILES = [
    _EVAL / family / f"Dockerfile.{env}"
    for family in _FAMILIES
    for env in ("gpu", "cpu")
]

# The pieces every removal and the assert are built from: the path resolved
# through the venv's own python (no hard-coded minor version) and tolerant of
# an extra that resolves without compute-eval (an empty ce_releases), the
# deletion, and the check that it happened.
_RESOLVE = 'find_spec("compute_eval")'
_REMOVE = 'rm -rf "$ce_releases"'
_VERIFY = 'test ! -e "$ce_releases"'
_VENV_PYTHON = "/opt/granite-evals/.venv/bin/python"


def _runs(text):
    """The RUN instructions, each with its continuation lines joined."""
    runs = []
    for line in text.splitlines():
        if line.startswith("RUN"):
            runs.append(line)
        elif runs and runs[-1].endswith("\\"):
            runs[-1] += "\n" + line
    return runs


def test_all_six_dockerfiles_are_covered():
    # Guards the parametrized checks below against a rename or a move that
    # would make them pass vacuously.
    assert len(_DOCKERFILES) == 6
    for dockerfile in _DOCKERFILES:
        assert dockerfile.is_file(), dockerfile


@pytest.mark.parametrize(
    "dockerfile", _DOCKERFILES, ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_every_extras_sync_deletes_compute_eval_releases_in_layer(dockerfile):
    """Each `uv sync` layer must remove the directory in the same RUN.

    Only a same-layer deletion keeps the data out of the image: removing it in
    a later layer leaves it in the sync layer's diff (and adds a whiteout).
    """
    syncs = [r for r in _runs(dockerfile.read_text()) if "uv sync" in r]
    assert syncs, f"{dockerfile} has no `uv sync` layer"
    for sync in syncs:
        last_sync = sync.rfind("uv sync")
        for piece in (_VENV_PYTHON, _RESOLVE, _REMOVE, _VERIFY):
            assert piece in sync[last_sync:], (
                f"{dockerfile}: the `uv sync` layer\n{sync}\nmust delete "
                f"compute_eval/releases after its last sync, but {piece!r} "
                f"is missing there (#947)"
            )


@pytest.mark.parametrize(
    "dockerfile", _DOCKERFILES, ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_asserts_compute_eval_releases_absent_after_the_install_layer(dockerfile):
    """A layer after the last sync must fail the build if the data is back."""
    runs = _runs(dockerfile.read_text())
    sync_indexes = [i for i, run in enumerate(runs) if "uv sync" in run]
    assert sync_indexes, f"{dockerfile} has no `uv sync` layer"
    asserts = [
        run
        for run in runs[sync_indexes[-1] + 1 :]
        if _VENV_PYTHON in run and _RESOLVE in run and _VERIFY in run
    ]
    assert asserts, (
        f"{dockerfile}: no layer after the last extras sync asserts that "
        "compute_eval/releases is absent, so a nemo-skills bump could bring "
        "the problem sets back into the image unnoticed (#947)"
    )
    for run in asserts:
        assert "uv sync" not in run and _REMOVE not in run, (
            f"{dockerfile}: the post-install assert\n{run}\nmust only check "
            "absence; the deletion belongs to the sync layers"
        )

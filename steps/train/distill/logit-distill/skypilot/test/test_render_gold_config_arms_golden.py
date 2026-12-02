# SPDX-License-Identifier: Apache-2.0

r"""Every loss arm renders as recorded in render_gold_config_golden.json.

The fixture holds, for every arm, on- and off-policy, with last_message_only false and true,
the renderer's exit code and output bytes. It was first recorded from main's renderer at
a86c3405 ("move the distill images to vLLM 0.33 and trl 1.18 (#779)"), where the renderer
dropped last_message_only off-policy (_ONLINE_ONLY), so the uld arm could not get the
last_message_only=true its alignment needs. It was then regenerated from the current
renderer, and only the four uld cases changed: false now fails to render (rc 2), and true
off-policy gains `last_message_only: true`. Every other arm is byte-identical to main's.

Two tests. test_every_arm_renders_as_recorded compares the current renderer with the fixture
for every case. test_uld_contract_is_pinned_in_the_fixture reads the fixture and pins what
uld's entries must say, so that regenerating it from a renderer that lost the contract fails
there instead of being recorded.

After a deliberate renderer change that alters some arm's output, regenerate the fixture from
the CURRENT renderer, review its diff (it must show only the intended change) and say so in
that commit. Run from the step directory (steps/train/distill/logit-distill/skypilot):

    python3 test/test_render_gold_config_arms_golden.py --write src/render_gold_config.py test/render_gold_config_golden.json
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RENDER = _HERE.parent / "src" / "render_gold_config.py"
_GOLDEN = _HERE / "render_gold_config_golden.json"

_REQUIRED = [
    "--model-name-or-path",
    "/shared/models/student_overlays/granite-4.1-3b-base-hub",
    "--teacher-model-name-or-path",
    "/shared/models/teacher_overlays/granite-4.2-30b",
    "--dataset-name",
    "/shared/data/subsampled_0.4_shuffled_nothink.jsonl",
]

# What each arm needs to render at all; requirements it does not meet are covered by the
# last_message_only axis and by the policy axis (an arm that is on-policy only fails
# off-policy, on main and now).
_ARM_ARGS = {
    "": [],
    "jsd": [],
    "kl_interpolation": ["--beta", "0.5"],
    "liger_fused_jsd": ["--use-liger-fused-jsd", "true"],
    "liger_fused_kl_interpolation": ["--use-liger-fused-jsd", "true", "--beta", "0.5"],
    "distillm2": [],
    "distillm2_like": [],
    "reversed_distillm2_like": [],
    "sampled_opd": ["--use-sampled-opd-loss", "true"],
    "uld": [],
    "ce": [],
    "adaptive_kld": [],  # refused outright
}
_POLICY_ARGS = {
    "off": (1, ["--lmbda", "0.0"]),
    "on": (2, ["--vllm-num-servers", "1", "--lmbda", "0.5"]),
    # sampled_opd's lmbda; also a second on-policy shape for every other arm.
    "on-lmbda1": (2, ["--vllm-num-servers", "1", "--lmbda", "1.0"]),
}
_LMO = ("false", "true")


def _cases():
    for arm, arm_args in _ARM_ARGS.items():
        for policy, (nodes, policy_args) in _POLICY_ARGS.items():
            for lmo in _LMO:
                case_id = (
                    f"arm={arm or '<none>'} policy={policy} last_message_only={lmo}"
                )
                extra = ["--loss-arm", arm, *arm_args, *policy_args]
                extra += ["--last-message-only", lmo]
                yield case_id, nodes, extra


def _run(renderer, nodes, extra):
    """Render one case; return (exit code, output text or None)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "gold_config.yaml"
        cmd = [sys.executable, str(renderer), "--output", str(out)]
        cmd += ["--total-nodes", str(nodes), *_REQUIRED, *extra]
        rc = subprocess.run(cmd, capture_output=True, text=True, check=False).returncode
        return rc, (out.read_text(encoding="utf-8") if rc == 0 else None)


def _render_all(renderer):
    return {
        case_id: dict(zip(("rc", "yaml"), _run(renderer, nodes, extra)))
        for case_id, nodes, extra in _cases()
    }


def _load():
    return json.loads(_GOLDEN.read_text(encoding="utf-8"))


def test_every_arm_renders_as_recorded():
    golden = _load()
    current = _render_all(_RENDER)
    assert sorted(current) == sorted(
        golden
    ), "the case list moved; regenerate the fixture"
    # Sanity: the matrix is not vacuous. Every arm renders somewhere (but adaptive_kld,
    # which is refused), and both policies render for the arms that allow both.
    rendered_arms = {c.split()[0] for c, g in golden.items() if g["rc"] == 0}
    assert rendered_arms == {f"arm={a or '<none>'}" for a in _ARM_ARGS} - {
        "arm=adaptive_kld"
    }
    changed = sorted(c for c in golden if current[c] != golden[c])
    assert not changed, f"rendered differently from the fixture: {changed}"


def test_uld_contract_is_pinned_in_the_fixture():
    """The uld arm's contract, read from the fixture so that regenerating it from a
    renderer that lost the contract fails here rather than being recorded."""
    golden = _load()
    for policy in _POLICY_ARGS:
        assert golden[f"arm=uld policy={policy} last_message_only=false"] == {
            "rc": 2,
            "yaml": None,
        }, policy
        yaml_true = golden[f"arm=uld policy={policy} last_message_only=true"]["yaml"]
        assert "last_message_only: true\n" in yaml_true, policy


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--write":
        sys.exit(
            "usage: test_render_gold_config_arms_golden.py --write RENDERER OUT.json"
        )
    rendered = _render_all(Path(sys.argv[2]))
    # rc 0 is a rendered config and rc 2 is a refusal; anything else is a crash, which must
    # not be recorded as the expected output.
    crashed = sorted(c for c, g in rendered.items() if g["rc"] not in (0, 2))
    if crashed:
        sys.exit(
            f"refusing to write: the renderer crashed (rc not 0 or 2) on {crashed}"
        )
    Path(sys.argv[3]).write_text(
        json.dumps(rendered, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )

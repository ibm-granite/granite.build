# SPDX-License-Identifier: Apache-2.0

"""The DPK tokenization image the ``dpk-tok-image`` build test runs, from the tester.

granite.build publishes no image for this test. It is built from the ``Dockerfile``
beside the fixture (public ``data-prep-toolkit-transforms[tokenization2arrow]`` on a
Debian base) and pushed to a registry the cluster's nodes can pull from. From the
repository root, building for the nodes' architecture (``linux/amd64`` for most
clusters; without ``--platform``, Apple Silicon builds an arm64 image they can't run)::

    docker build --platform linux/amd64 \\
        -t <registry>/<namespace>/dpk-tokenization:dpk-1.1.8 \\
        test-data/integration/standalone/buildrunner/skypilot_slurm_templated/dpk-tok-image
    docker push <registry>/<namespace>/dpk-tokenization:dpk-1.1.8
    export GBTEST_DPK_TOKENIZATION_IMAGE=<registry>/<namespace>/dpk-tokenization:dpk-1.1.8

The fixture's ``build.yaml`` and ``buildtest.yaml`` name the image with
:data:`IMAGE_PLACEHOLDER`; the test fills it in before the build runs, and skips
when :data:`ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE` is unset. Only the pytest class
fills it, as with the hf-push and S3 placeholders: the ``gbtest`` CLI runs the
fixture with the literal placeholder, so use pytest for this fixture.

granite.build supplies no registry credentials on the SkyPilot SLURM path (the pull
happens at provision time), so a private registry works only if the nodes' enroot
already holds credentials for it.
"""

from pathlib import Path
from typing import Any, Mapping, Optional

from libgbtest.buildrunner.buildtest import BuildTestSpecification

ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE = "GBTEST_DPK_TOKENIZATION_IMAGE"

IMAGE_PLACEHOLDER = "__GBTEST_DPK_TOKENIZATION_IMAGE__"


def dpk_tokenization_image(environ: Mapping[str, str]) -> Optional[str]:
    """The image named by ``GBTEST_DPK_TOKENIZATION_IMAGE``, or None when unset or blank.

    :param environ: The environment to read, e.g. ``os.environ``.
    """
    return environ.get(ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE, "").strip() or None


def skip_reason() -> str:
    """Why the test skips without an image, and how to provide one."""
    return (
        f"{ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE} is not set: build the Dockerfile "
        "beside the dpk-tok-image fixture, push it to a registry the cluster can "
        f"pull from, and set {ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE} to it "
        "(see libgbtest/dpk_image.py)"
    )


def render_image_build_yaml(src: Path, dest_dir: Path, image: str) -> Path:
    """Write ``src`` with :data:`IMAGE_PLACEHOLDER` replaced by ``image`` into ``dest_dir``.

    :param src: The fixture's build.yaml.
    :param dest_dir: Directory for the rendered copy.
    :param image: The image reference to use.
    :returns: The rendered build.yaml (``dest_dir / src.name``).
    :raises AssertionError: If ``src`` doesn't contain the placeholder.
    """
    text = src.read_text(encoding="utf-8")
    assert IMAGE_PLACEHOLDER in text, f"{src} doesn't name {IMAGE_PLACEHOLDER}"
    dest = dest_dir / src.name
    dest.write_text(text.replace(IMAGE_PLACEHOLDER, image), encoding="utf-8")
    return dest


def _fill(value: Any, image: str) -> Any:
    if isinstance(value, str):
        return value.replace(IMAGE_PLACEHOLDER, image)
    if isinstance(value, dict):
        return {k: _fill(v, image) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, image) for v in value]
    return value


def fill_expected_image(
    spec: BuildTestSpecification, image: str
) -> BuildTestSpecification:
    """``spec`` with :data:`IMAGE_PLACEHOLDER` replaced in its expected step configs.

    :param spec: The loaded buildtest.yaml.
    :param image: The image reference the build ran.
    :returns: A copy of ``spec``; ``spec`` itself is unchanged.
    """
    targets = [
        target.model_copy(
            update={
                "expected_steps": [
                    step.model_copy(update={"config": _fill(step.config, image)})
                    for step in target.expected_steps
                ]
            }
        )
        for target in spec.target_expectations
    ]
    return spec.model_copy(update={"target_expectations": targets})

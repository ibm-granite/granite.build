# SPDX-License-Identifier: Apache-2.0

"""Build validation rejects inputs/outputs on stores the environment can't serve.

A ``cos://`` / ``s3://`` store on an LSF (or K8s) environment has no
``pullasset_*`` / ``pushasset_*`` handler (ibm-granite/granite.build#1017).
Without a validation-time check, an output would fail only when its push ran,
after the workload finished, and an input only when its target started.

``Build`` and ``Lsf`` are made with ``__new__`` and given only what validation
reads, avoiding space/step loading and LSF/SSH setup.
"""

import asyncio
from types import SimpleNamespace
from typing import Dict, Optional

import pytest

from gbcommon.uri.uri import URI
from gbserver.asset.cosstore import Cosstore
from gbserver.asset.hfstore import Hfstore
from gbserver.build.build import Build
from gbserver.types.assetstoreconfig import AssetStoreConfig
from gbserver.types.buildconfig import (
    BuildConfig,
    BuildTargetConfig,
    BuildTargetInputConfig,
    BuildTargetOutputConfig,
)
from gbserver.types.environmentconfig import AssetStoreEnvironmentConfig

COS_URI = "cos://bucket/data"
HF_URI = "hf://models/org/repo"


def _lsf_env():
    """An Lsf environment declaring a cos:// and an hf:// store.

    :returns: the environment, with ``input_exists`` stubbed to True.
    """
    from gbserver.environment.lsf import Lsf

    env = Lsf.__new__(Lsf)
    env.pullasset_types = env._get_fns_with_prefix(prefix="pullasset_")
    env.pushasset_types = env._get_fns_with_prefix(prefix="pushasset_")
    cos = Cosstore(AssetStoreConfig(base_uri="cos://bucket/", config={}), secrets={})
    hf = Hfstore(AssetStoreConfig(base_uri="hf:/", config={}), secrets={})
    env.supported_assetstores = {
        cos: AssetStoreEnvironmentConfig(store_uri="space://assetstores/cos"),
        hf: AssetStoreEnvironmentConfig(store_uri="space://assetstores/hf"),
    }
    env.event_q = asyncio.Queue()
    env.input_exists = lambda uri: True
    return env


def _build(
    env,
    inputs: Optional[Dict[str, str]] = None,
    outputs: Optional[Dict[str, str]] = None,
) -> Build:
    """A one-target Build whose target runs on ``env``.

    :param env: the target's loaded environment.
    :param inputs: input name -> URI.
    :param outputs: output name -> URI (may be a template).
    :returns: the Build.
    """
    target = BuildTargetConfig(
        environment_uri="space://environments/lsf",
        steps=[],
        inputs={k: BuildTargetInputConfig(uri=v) for k, v in (inputs or {}).items()},
        outputs={k: BuildTargetOutputConfig(uri=v) for k, v in (outputs or {}).items()},
    )
    build = Build.__new__(Build)
    build.config = BuildConfig(targets={"train": target})
    build.targets = {"train": SimpleNamespace(environment=env)}
    build.space = None
    return build


def _errors(errors) -> list:
    """The error messages in a GBValidationErrors."""
    return [e.error for e in errors.errors]


def test_unsupported_store_error_names_environment_and_direction():
    """The environment reports the dispatch error for an unsupported store."""
    env = _lsf_env()
    message = env.unsupported_store_error(URI.get_uri(COS_URI), "push")
    assert message is not None
    assert "the Lsf environment does not support push" in message
    assert "'cosstore'" in message
    assert env.unsupported_store_error(URI.get_uri(HF_URI), "pull") is None


def test_unsupported_store_error_rejects_bad_direction():
    """Only 'pull' and 'push' are directions."""
    with pytest.raises(ValueError, match="direction must be"):
        _lsf_env().unsupported_store_error(URI.get_uri(COS_URI), "load")


def test_cos_output_fails_validation():
    """A cos:// output is rejected when the build is validated."""
    build = _build(_lsf_env(), outputs={"model": COS_URI + "/{{ unique_hash }}"})
    errors = _errors(build._Build__validate_target_outputs())
    assert len(errors) == 1
    assert errors[0].startswith("Target `train` Output `model`:")
    assert "does not support push" in errors[0]


def test_supported_and_unrendered_outputs_pass():
    """An hf:// output passes; an output that won't parse unrendered is skipped."""
    build = _build(
        _lsf_env(), outputs={"model": HF_URI, "logs": "{{ OUTPUT_ROOT }}/logs"}
    )
    assert _errors(build._Build__validate_target_outputs()) == []


def test_cos_input_fails_before_existence_check():
    """A cos:// input is rejected, and its existence is never checked."""
    env = _lsf_env()

    def _must_not_check(uri):
        raise AssertionError(f"input_exists called for {uri}")

    env.input_exists = _must_not_check
    build = _build(env, inputs={"data": COS_URI})
    errors = _errors(build._Build__validate_target_inputs())
    assert len(errors) == 1
    assert errors[0].startswith("Target `train` Input `data`:")
    assert "does not support pull" in errors[0]


@pytest.mark.parametrize(
    "uristr, expected",
    [
        ("cos://bucket/run/{{ unique_hash }}", "cos://bucket/run/"),
        ("cos://bucket/{% if x %}a{% endif %}", "cos://bucket/"),
        ("cos://bucket/plain", "cos://bucket/plain"),
        ("{{ OUTPUT_ROOT }}/logs", None),
        ("no-scheme/{{ x }}", None),
        ("", None),
        (None, None),
    ],
)
def test_untemplated_prefix_uri(uristr, expected):
    """Routing uses the literal prefix before the first template tag."""
    from gbserver.build.build import _untemplated_prefix_uri

    uri = _untemplated_prefix_uri(uristr)
    assert (URI.get_uristr(uri) if uri is not None else None) == expected


def test_supported_input_passes():
    """An hf:// input on LSF still validates."""
    build = _build(_lsf_env(), inputs={"model": HF_URI})
    assert _errors(build._Build__validate_target_inputs()) == []

# SPDX-License-Identifier: Apache-2.0

import logging
import types

import pytest

from gbcommon.utils import template as gbcommon_template
from gbserver.build.targetstep import TargetStep
from gbserver.utils.template import (
    fill_objtemplate,
    fill_template,
    fill_template_in_file,
)

SECRET = "sk-SENTINEL-do-not-log-5f3a9c"
URL_TOKEN = "ghp_SENTINELdonotlog0123456789"  # gitleaks:allow fake test sentinel
URL_TEMPLATE = f"https://x-access-token:{URL_TOKEN}@github.com/org/{{{{ missing }}}}"


def _secret_data() -> dict:
    """A config-like data dict holding the sentinel secret at several depths."""
    return {
        "api_key": SECRET,
        "model_provider": {"extra_headers": {"Authorization": f"Bearer {SECRET}"}},
        "step": {"name": "my-step"},
    }


def _assert_secret_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    for record in caplog.records:
        assert SECRET not in record.getMessage(), record.getMessage()
    assert SECRET not in caplog.text


class TestFillObjTemplate:
    """Tests for the fill_objtemplate function."""

    def test_1(self):
        test_cases = [
            {
                "description": "empty dict",
                "obj": {},
                "data": {},
                "strict": True,
                "expected_obj": {},
            },
            {
                "description": "empty data",
                "obj": {"k1": "v1"},
                "data": {},
                "strict": True,
                "expected_obj": {"k1": "v1"},
            },
            {
                "description": "simple string fill",
                "obj": {"k1": "this is a {{ mytype }} template"},
                "data": {"mytype": "test1"},
                "strict": True,
                "expected_obj": {"k1": "this is a test1 template"},
            },
            {
                "description": "key in template is missing in data",
                "obj": {"k1": "this is a {{ mytype }} template"},
                "data": {},
                "strict": True,
                "raises": "failed to use the data to fill the template:\nthis is a {{ mytype }} template",
                "raises_inner": "'mytype' is undefined",
            },
            {
                "description": "realistic valid output URI",
                "obj": {
                    "uri": "s3://{{ space.variables.DEFAULT_LH_ENVIRONMENT }}/{{ space.variables.DEFAULT_LH_NAMESPACE }}/models/{{ space.variables.DEFAULT_LH_MODEL_TABLE }}/gb_tuned_model_{{ run_metadata.targetsteprun_id | short_hash }}_{{ binding.path | path_basename }}",
                },
                "data": {
                    "space": {
                        "variables": {
                            "DEFAULT_LH_ENVIRONMENT": "prod",
                            "DEFAULT_LH_NAMESPACE": "granite_dot_build.public",
                            "DEFAULT_LH_MODEL_TABLE": "model_shared",
                        }
                    },
                    "run_metadata": {
                        "targetsteprun_id": "9a5e0004-8205-402a-aedc-a8b9c37d80cb"
                    },
                    "binding": {
                        "path": "/aaa/bbb/ccc/dddd/checkpoint-10",
                    },
                },
                "strict": True,
                "expected_obj": {
                    "uri": "s3://prod/granite_dot_build.public/models/model_shared/gb_tuned_model_zchlki1g_checkpoint-10",
                },
            },
            {
                "description": "referring to a non-existent space variable DEFAULT_LH_MODEL_TABLE",
                "obj": {
                    "uri": "s3://{{ space.variables.DEFAULT_LH_ENVIRONMENT }}/{{ space.variables.DEFAULT_LH_NAMESPACE }}/models/{{ space.variables.DEFAULT_LH_MODEL_TABLE }}/gb_tuned_model_{{ run_metadata.targetsteprun_id | short_hash }}_{{ binding.path | path_basename }}",
                },
                "data": {
                    "space": {
                        "variables": {
                            "DEFAULT_LH_ENVIRONMENT": "prod",
                            "DEFAULT_LH_NAMESPACE": "granite_dot_build.public",
                        }
                    },
                    "run_metadata": {"targetsteprun_id": "targetsteprun_id_xxxxxxx"},
                    "binding": {
                        "path": "/aaa/bbb/ccc/dddd/checkpoint-10",
                    },
                },
                "strict": True,
                "raises": "failed to use the data to fill the template:\ns3://{{ space.variables.DEFAULT_LH_ENVIRONMENT }}/{{ space.variables.DEFAULT_LH_NAMESPACE }}/models/{{ space.variables.DEFAULT_LH_MODEL_TABLE }}/gb_tuned_model_{{ run_metadata.targetsteprun_id | short_hash }}_{{ binding.path | path_basename }}",
                "raises_inner": "'dict object' has no attribute 'DEFAULT_LH_MODEL_TABLE'",
            },
        ]
        for test_case in test_cases:
            print("test_case", test_case)
            raises_e = test_case.get("raises", None)
            if raises_e:
                assert isinstance(raises_e, str)
                with pytest.raises(Exception) as exc_info:
                    filled_obj = fill_objtemplate(
                        obj=test_case["obj"],
                        data=test_case["data"],
                        strict=test_case["strict"],
                    )
                assert raises_e in str(exc_info.value)
                raises_inner = test_case.get("raises_inner", None)
                nested_e = exc_info.value.__cause__
                if raises_inner is None:
                    assert nested_e is None
                else:
                    assert raises_inner == str(nested_e)
            else:
                filled_obj = fill_objtemplate(
                    obj=test_case["obj"],
                    data=test_case["data"],
                    strict=test_case["strict"],
                )
                assert filled_obj == test_case["expected_obj"]


class TestFillTemplateRenderFailureLogging:
    """A render failure must not write data values to the log (issue #580)."""

    @pytest.mark.parametrize(
        "templ, strict, inner_type, inner_text",
        [
            ("value: {{ missing_var }}", True, Exception, "'missing_var' is undefined"),
            (
                "{{ raise_error('model_provider.api_key is invalid') }}",
                True,
                ValueError,
                "model_provider.api_key is invalid",
            ),
            ("{{ api_key | json_dumps(bad_kwarg=1) }}", False, TypeError, "bad_kwarg"),
        ],
        ids=["strict-undefined", "raise-error", "filter-exception"],
    )
    def test_secret_not_logged(self, caplog, templ, strict, inner_type, inner_text):
        caplog.set_level(logging.DEBUG)
        with pytest.raises(RuntimeError) as exc_info:
            fill_template(templ, _secret_data(), strict=strict)

        # Same exception type and message as before the fix.
        assert str(exc_info.value) == (
            f"failed to use the data to fill the template:\n{templ}"
        )
        assert isinstance(exc_info.value.__cause__, inner_type)
        assert inner_text in str(exc_info.value.__cause__)
        assert SECRET not in str(exc_info.value)
        assert SECRET not in str(exc_info.value.__cause__)

        _assert_secret_not_logged(caplog)
        # The log still carries the exception text, the data keys and the template.
        assert inner_text in caplog.text
        assert "['api_key', 'model_provider', 'step']" in caplog.text
        assert templ in caplog.text

    def test_fill_template_in_file_secret_not_logged(self, caplog, tmp_path):
        caplog.set_level(logging.DEBUG)
        filepath = tmp_path / "step.yaml"
        # The file itself holds a literal secret, as well as the data.
        filepath.write_text(
            f"token: {SECRET}\nkey: {{{{ missing_var }}}}\n", encoding="utf-8"
        )
        with pytest.raises(ValueError) as exc_info:
            fill_template_in_file(filepath, _secret_data(), strict=True)
        assert str(exc_info.value) == f"failed to fill the template at path {filepath}"
        cause = exc_info.value.__cause__
        assert isinstance(cause, RuntimeError)
        assert str(cause) == (
            f"failed to use the data to fill the template:\n<contents of {filepath}>"
        )
        assert SECRET not in str(cause)
        _assert_secret_not_logged(caplog)
        assert "'missing_var' is undefined" in caplog.text
        assert str(filepath) in caplog.text

    def test_invalid_file_template_text_not_shown(self, caplog, tmp_path):
        caplog.set_level(logging.DEBUG)
        filepath = tmp_path / "step.yaml"
        filepath.write_text(f"token: {SECRET}\nkey: {{{{ unclosed\n", encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            fill_template_in_file(filepath, {}, strict=True)
        cause = exc_info.value.__cause__
        assert str(cause) == f"the template is invalid:\n<contents of {filepath}>"
        _assert_secret_not_logged(caplog)

    def test_step_default_failure_names_file(self, caplog, tmp_path):
        caplog.set_level(logging.DEBUG)
        filepath = tmp_path / "step_default.yaml"
        # raise_error fails even with strict=False, where a missing variable alone
        # would be preserved and not fail.
        filepath.write_text(
            f"token: {SECRET}\nkey: {{{{ raise_error('key is required') }}}}\n",
            encoding="utf-8",
        )
        # load_step_default_config only sets self.step_default_file_path, so a
        # plain namespace stands in for a TargetStep instance.
        with pytest.raises(RuntimeError) as exc_info:
            TargetStep.load_step_default_config(
                types.SimpleNamespace(), filepath, _secret_data()
            )
        assert str(exc_info.value) == (
            f"failed to use the data to fill the template:\n<contents of {filepath}>"
        )
        assert SECRET not in str(exc_info.value)
        _assert_secret_not_logged(caplog)
        assert str(filepath) in caplog.text

    @pytest.mark.parametrize(
        "module",
        [fill_template, gbcommon_template.fill_template],
        ids=["gbserver", "gbcommon"],
    )
    def test_multiline_template_text_not_shown(self, caplog, module):
        caplog.set_level(logging.DEBUG)
        templ = f"token: {SECRET}\nkey: {{{{ api_key.no_such_method() }}}}\n"
        with pytest.raises(RuntimeError) as exc_info:
            module(templ, _secret_data(), strict=True)
        assert str(exc_info.value) == (
            "failed to use the data to fill the template:\n"
            f"<2-line template, {len(templ)} chars, not shown>"
        )
        _assert_secret_not_logged(caplog)

    def test_single_line_template_credentials_redacted(self, caplog):
        caplog.set_level(logging.DEBUG)
        with pytest.raises(RuntimeError) as exc_info:
            fill_template(URL_TEMPLATE, {}, strict=True)
        assert "<redacted>" in str(exc_info.value)
        assert URL_TOKEN not in str(exc_info.value)
        assert "<redacted>" in caplog.text
        assert URL_TOKEN not in caplog.text

    def test_objtemplate_field_credentials_redacted(self, caplog):
        caplog.set_level(logging.DEBUG)
        with pytest.raises(RuntimeError) as exc_info:
            fill_objtemplate({"repo": URL_TEMPLATE}, {}, strict=True)
        assert "<redacted>" in str(exc_info.value)
        assert URL_TOKEN not in str(exc_info.value)
        assert "<redacted>" in caplog.text
        assert URL_TOKEN not in caplog.text

    def test_gbcommon_fill_template_secret_not_logged(self, caplog):
        caplog.set_level(logging.DEBUG)
        templ = "{{ api_key.no_such_method() }}"
        with pytest.raises(RuntimeError) as exc_info:
            gbcommon_template.fill_template(templ, _secret_data())
        assert SECRET not in str(exc_info.value.__cause__)
        _assert_secret_not_logged(caplog)
        assert "no_such_method" in caplog.text
        assert "['api_key', 'model_provider', 'step']" in caplog.text

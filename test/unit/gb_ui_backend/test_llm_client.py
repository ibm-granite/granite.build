#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""LLMClient's auth header and URL layout, and the settings behind them."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from gb_ui_backend import config as config_module
from gb_ui_backend.services import llm_client as llm_client_module
from gb_ui_backend.services.llm_client import LLMClient

_COMPLETION = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


@pytest.fixture
def captured(monkeypatch) -> list[httpx.Request]:
    """Route every httpx.AsyncClient the module opens through a MockTransport."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_COMPLETION)

    real_client = httpx.AsyncClient

    def fake_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(llm_client_module.httpx, "AsyncClient", fake_client)
    return requests


async def _call(client: LLMClient) -> None:
    await client.chat_completion([{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
class TestRequestShape:
    async def test_defaults_are_plain_openai(self, captured):
        await _call(LLMClient("https://llm.example.com/", "k", ["gpt-x"]))

        (req,) = captured
        assert str(req.url) == "https://llm.example.com/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer k"
        assert json.loads(req.content)["model"] == "gpt-x"

    async def test_custom_header_sends_bare_key_and_no_authorization(self, captured):
        await _call(
            LLMClient("https://gw.example.com", "k", ["m"], api_key_header="api-key")
        )

        (req,) = captured
        assert req.headers["api-key"] == "k"
        assert "authorization" not in req.headers

    async def test_authorization_header_name_is_case_insensitive(self, captured):
        await _call(
            LLMClient(
                "https://llm.example.com", "k", ["m"], api_key_header="authorization"
            )
        )

        assert captured[0].headers["authorization"] == "Bearer k"

    async def test_slug_prefixed_puts_explicit_slug_in_path(self, captured):
        await _call(
            LLMClient(
                "https://gw.example.com",
                "k",
                ["granite-4-h-small:ibm-granite/granite-4.0-h-small"],
                url_layout="slug-prefixed",
            )
        )

        (req,) = captured
        assert (
            str(req.url)
            == "https://gw.example.com/granite-4-h-small/v1/chat/completions"
        )
        assert json.loads(req.content)["model"] == "ibm-granite/granite-4.0-h-small"

    async def test_slug_prefixed_derives_slug_from_plain_name(self, captured):
        await _call(
            LLMClient(
                "https://gw.example.com",
                "k",
                ["ibm-granite/granite-3.3-8b-instruct"],
                url_layout="slug-prefixed",
            )
        )

        assert (
            str(captured[0].url)
            == "https://gw.example.com/granite-3-3-8b-instruct/v1/chat/completions"
        )

    async def test_openai_layout_sends_model_name_unchanged(self, captured):
        # A colon is part of the name here ("name:tag"), not a slug separator.
        await _call(LLMClient("https://llm.example.com", "k", ["granite3.3:8b"]))

        (req,) = captured
        assert str(req.url) == "https://llm.example.com/v1/chat/completions"
        assert json.loads(req.content)["model"] == "granite3.3:8b"

    @pytest.mark.parametrize("header", ["Authorization", "x-api-key"])
    async def test_empty_key_sends_no_auth_header(self, captured, header):
        await _call(
            LLMClient("http://localhost:8000", "", ["m"], api_key_header=header)
        )

        (req,) = captured
        assert header.lower() not in req.headers
        assert "authorization" not in req.headers


def test_unknown_url_layout_is_rejected():
    with pytest.raises(ValueError, match="url_layout"):
        LLMClient("https://llm.example.com", "k", ["m"], url_layout="azure")


def test_invalid_header_name_is_rejected():
    with pytest.raises(ValueError, match="api_key_header"):
        LLMClient("https://llm.example.com", "k", ["m"], api_key_header="Bad Header:")


def _config(**kwargs) -> config_module.Config:
    return config_module.Config(_env_file=None, **kwargs)


class TestConfig:
    def test_defaults(self, monkeypatch):
        monkeypatch.delenv("GB_UI_LLM_API_KEY_HEADER", raising=False)
        monkeypatch.delenv("GB_UI_LLM_URL_LAYOUT", raising=False)
        c = _config()
        assert c.llm_api_key_header == "Authorization"
        assert c.llm_url_layout == "openai"

    def test_read_from_env(self, monkeypatch):
        monkeypatch.setenv("GB_UI_LLM_API_KEY_HEADER", "x-api-key")
        monkeypatch.setenv("GB_UI_LLM_URL_LAYOUT", "slug-prefixed")
        c = _config()
        assert c.llm_api_key_header == "x-api-key"
        assert c.llm_url_layout == "slug-prefixed"

    def test_blank_means_default(self):
        # A ConfigMap key present but empty is the usual k8s "unset".
        c = _config(llm_api_key_header="  ", llm_url_layout="")
        assert c.llm_api_key_header == "Authorization"
        assert c.llm_url_layout == "openai"

    def test_invalid_layout_rejected(self):
        with pytest.raises(ValidationError, match="GB_UI_LLM_URL_LAYOUT"):
            _config(llm_url_layout="azure")

    def test_invalid_header_name_rejected(self):
        with pytest.raises(ValidationError, match="GB_UI_LLM_API_KEY_HEADER"):
            _config(llm_api_key_header="Bad Header:")

    def test_chat_inherits_with_the_base_url(self):
        c = _config(
            llm_base_url="https://gw.example.com",
            llm_api_key="analysis-key",
            llm_api_key_header="x-api-key",
            llm_url_layout="slug-prefixed",
            chat_llm_api_key="",
            chat_llm_api_key_header="",
            chat_llm_url_layout="",
            chat_llm_base_url="",
        )
        assert c.resolved_chat_llm_api_key == "analysis-key"
        assert c.resolved_chat_llm_api_key_header == "x-api-key"
        assert c.resolved_chat_llm_url_layout == "slug-prefixed"

    def test_chat_with_own_endpoint_does_not_inherit(self):
        c = _config(
            llm_base_url="https://gw.example.com",
            llm_api_key="analysis-key",
            llm_api_key_header="x-api-key",
            llm_url_layout="slug-prefixed",
            chat_llm_base_url="http://localhost:11434",
            chat_llm_api_key="",
            chat_llm_api_key_header="",
            chat_llm_url_layout="",
        )
        assert c.resolved_chat_llm_api_key == ""  # not sent to another endpoint
        assert c.resolved_chat_llm_api_key_header == "Authorization"
        assert c.resolved_chat_llm_url_layout == "openai"

    def test_chat_explicit_values_win(self):
        c = _config(
            chat_llm_base_url="https://other.example.com",
            chat_llm_api_key_header="api-key",
            chat_llm_url_layout="slug-prefixed",
        )
        assert c.resolved_chat_llm_api_key_header == "api-key"
        assert c.resolved_chat_llm_url_layout == "slug-prefixed"

    def test_url_without_key_enables_analysis_and_chat(self):
        c = _config(
            llm_base_url="http://localhost:8000",
            llm_api_key="",
            chat_llm_base_url="",
            chat_llm_api_key="",
            ai_analysis_enabled=True,
        )
        assert c.ai_enabled
        assert config_module.has_openai_compat_chat_config(c)

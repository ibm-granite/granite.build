# SPDX-License-Identifier: Apache-2.0

"""
OpenAI-compatible LLM client with model fallback chain.

api_key_header (default "Authorization"): the header carrying api_key.
  "Authorization" sends "Bearer <key>"; any other name (e.g. Azure OpenAI's
  "api-key", a gateway's "x-api-key") sends the bare key. An empty api_key
  sends no auth header.

url_layout (default "openai"):
  "openai":        <base_url>/v1/chat/completions; the model spec is sent
                   unchanged as "model" (a colon in it is part of the name).
  "slug-prefixed": <base_url>/<slug>/v1/chat/completions, one route per
                   model; the spec is "slug:full/model-name", or a plain name
                   the slug is derived from.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Optional

import httpx

logger = logging.getLogger(__name__)

DEFAULT_API_KEY_HEADER = "Authorization"
URL_LAYOUTS = ("openai", "slug-prefixed")
DEFAULT_URL_LAYOUT = "openai"

# RFC 9110 field-name ("token") characters.
_HTTP_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def is_valid_header_name(name: str) -> bool:
    return bool(_HTTP_TOKEN.fullmatch(name))


def _parse_model_spec(spec: str) -> tuple[str, str]:
    """Return (url_slug, model_name) from a model spec string.

    Explicit slug: "granite-4-h-small:ibm-granite/granite-4.0-h-small"
    Plain name:    "granite-3.3-8b-instruct"  -> slug derived automatically
    """
    if ":" in spec:
        slug, name = spec.split(":", 1)
        return slug.strip(), name.strip()
    name = spec.strip()
    slug = name.split("/")[-1].replace(".", "-")
    return slug, name


class LLMClient:
    """Async OpenAI-compatible chat completions client with model fallback."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        models: list[str],
        timeout: int = 60,
        api_key_header: str = DEFAULT_API_KEY_HEADER,
        url_layout: str = DEFAULT_URL_LAYOUT,
    ) -> None:
        if url_layout not in URL_LAYOUTS:
            raise ValueError(
                f"url_layout must be one of {URL_LAYOUTS}, got {url_layout!r}"
            )
        api_key_header = api_key_header.strip() or DEFAULT_API_KEY_HEADER
        if not is_valid_header_name(api_key_header):
            raise ValueError(
                f"api_key_header is not a valid HTTP header name: {api_key_header!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.models = models
        self.timeout = timeout
        self.api_key_header = api_key_header
        self.url_layout = url_layout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if not self.api_key:
            return headers
        if self.api_key_header.lower() == "authorization":
            headers[self.api_key_header] = f"Bearer {self.api_key}"
        else:
            headers[self.api_key_header] = self.api_key
        return headers

    def _url(self, model_spec: str) -> tuple[str, str]:
        """Return (endpoint_url, model_name) for the given model spec."""
        if self.url_layout == "slug-prefixed":
            slug, name = _parse_model_spec(model_spec)
            return f"{self.base_url}/{slug}/v1/chat/completions", name
        return f"{self.base_url}/v1/chat/completions", model_spec.strip()

    async def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        tools: Optional[list[dict]] = None,
    ) -> dict[str, Any]:
        """Try each model in order, returning the first successful response."""
        models_to_try = [model] if model else self.models
        last_exc: Exception = RuntimeError("No models configured")

        for m in models_to_try:
            try:
                return await self._call(m, messages, temperature, max_tokens, tools)
            except Exception as e:
                logger.warning("LLM: model %s failed: %s", m, e)
                last_exc = e

        raise last_exc

    async def _call(
        self,
        model_spec: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        tools: Optional[list[dict]],
    ) -> dict[str, Any]:
        url, model_name = self._url(model_spec)
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            return resp.json()

    async def chat_completion_stream(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Yield text chunks from a streaming chat completion."""
        m = model or (self.models[0] if self.models else "default")
        url, model_name = self._url(m)
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            yield delta
                    except Exception:
                        continue

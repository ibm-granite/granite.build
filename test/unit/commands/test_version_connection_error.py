#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb version` errors, and the `make_gbserver_call` failure kinds they branch on.

An unreachable or unresponsive server gets a hint naming the server the command
used; a rejected token gets the re-login instruction; a server that answers with
an error gets what it returned (readably, even when its detail isn't a string).
"""

from unittest.mock import patch

import pytest
import requests
from click.testing import CliRunner

from gbcli.commands.command_version import _version_error_message
from gbcli.commands.command_version import cli as version_cli
from gbcli.utils import context as gbcontext
from gbcli.utils.gbconstants import SERVER_CONNECTION_HINT
from gbcli.utils.gbserver import make_gbserver_call
from gbcli.utils.gbserver_errors import (
    GBServerAuthError,
    GBServerHTTPError,
    format_detail,
)

SAVED = gbcontext.Context(
    name="staging", server="https://gb.example.com", origin=gbcontext._FROM_CONFIG
)
FROM_HOST_ENV = gbcontext.Context(
    name="gb.example.com",
    server="https://gb.example.com",
    origin=gbcontext._FROM_HOST_ENV,
)


@pytest.fixture(autouse=True)
def _no_local_credentials():
    """GBServerAuthError builds its re-login hint from ~/.gbcli; keep the tests off
    the developer's config."""
    with patch(
        "gbcli.utils.gbserver_errors.relogin_hint",
        return_value="Run 'gb auth login' to re-authenticate.",
    ):
        yield


def _run_version(side_effect):
    """Run `gb version` with get_server_version raising ``side_effect``."""
    with (
        patch("gbcli.commands.command_version.get_user_token", return_value="tok"),
        patch("gbcli.services.service_version.server_url", return_value="http://x"),
        patch(
            "gbcli.services.service_version.get_server_version",
            side_effect=side_effect,
        ),
        patch.object(gbcontext, "active_context", return_value=SAVED),
    ):
        return CliRunner().invoke(version_cli, [])


# --- gb version ----------------------------------------------------------------


def test_unreachable_server_names_the_server():
    """No connection → "Unable to connect", naming the server and context used."""
    result = _run_version(requests.exceptions.ConnectionError("refused"))
    assert result.exit_code == 1, result.output
    assert "Unable to connect to the server." in result.output
    assert "https://gb.example.com (context 'staging')" in result.output
    assert "'gb config view staging'" in result.output
    assert "VPN" not in result.output


def test_timeout_gets_the_hint_not_a_traceback():
    """A server that accepts but doesn't answer (ReadTimeout) → the hint, not the
    raw `HTTPConnectionPool... Read timed out` chain."""
    result = _run_version(
        requests.exceptions.ReadTimeout("HTTPConnectionPool: Read timed out.")
    )
    assert result.exit_code == 1, result.output
    assert "gbserver didn't respond in time." in result.output
    assert "https://gb.example.com" in result.output
    assert "HTTPConnectionPool" not in result.output


def test_rejected_token_says_to_log_in_again():
    """A 401 → the re-login instruction (the old text match never fired)."""
    with patch(
        "gbcli.commands.command_version.relogin_hint",
        return_value="Run 'gb auth login' to re-authenticate.",
    ):
        result = _run_version(GBServerAuthError("the token is invalid"))
    assert result.exit_code == 1, result.output
    assert "The server rejected your credentials." in result.output
    assert "Run 'gb auth login' to re-authenticate." in result.output
    assert "Unable to connect" not in result.output


def test_server_error_is_not_reported_as_a_connection_failure():
    """The server answered with an error → what it returned, not a connection hint."""
    result = _run_version(GBServerHTTPError(500, "Internal Server Error"))
    assert result.exit_code == 1, result.output
    assert "gbserver returned '500 Internal Server Error'." in result.output
    assert "Unable to connect" not in result.output


def test_structured_detail_is_readable():
    """A FastAPI 422 detail (a list of dicts) is shown as text, not a Python repr."""
    detail = [{"loc": ["body", "name"], "msg": "field required", "type": "missing"}]
    result = _run_version(GBServerHTTPError(422, detail))
    assert result.exit_code == 1, result.output
    assert "gbserver returned '422 name: field required'." in result.output
    assert "{'loc'" not in result.output


def test_empty_reason_falls_back_to_a_message():
    """An error event with no reason doesn't print a blank line."""
    assert _version_error_message({}) == "The server request failed."
    assert _version_error_message({"kind": "http", "reason": ""}) == (
        "The server request failed."
    )


# --- make_gbserver_call kinds -------------------------------------------------------


@pytest.mark.parametrize(
    "make_exc, kind",
    [
        # Factories, so GBServerAuthError is built under the relogin_hint patch.
        (lambda: GBServerAuthError("bad token"), "auth"),
        (lambda: GBServerHTTPError(500, "boom"), "http"),
        (lambda: requests.exceptions.ConnectionError("refused"), "connection"),
        # ConnectTimeout is both a ConnectionError and a Timeout: it never connected.
        (lambda: requests.exceptions.ConnectTimeout("connect timed out"), "connection"),
        (lambda: requests.exceptions.ReadTimeout("read timed out"), "timeout"),
    ],
)
def test_make_gbserver_call_reports_the_failure_kind(make_exc, kind):
    """Callers branch on ``kind`` rather than matching the reason's text."""
    events = []

    def call():
        raise make_exc()

    with patch.object(gbcontext, "active_context", return_value=SAVED):
        assert make_gbserver_call(call, callback=lambda **kw: events.append(kw)) is None
    (event,) = events
    assert event["callback_event"] == "error"
    assert event["callback_args"]["kind"] == kind
    assert event["callback_args"]["reason"]


# --- the hint and detail formatting ----------------------------------------------


def test_hint_for_a_saved_context_names_it():
    """A saved context → its server, its name and how to view it."""
    with patch.object(gbcontext, "active_context", return_value=SAVED):
        hint = gbcontext.server_connection_hint()
    assert "https://gb.example.com (context 'staging')" in hint
    assert "'gb config view staging'" in hint


def test_hint_for_gbserver_host_names_only_the_server():
    """A GBSERVER_HOST context isn't saved, so `gb config view <name>` can't show it."""
    with patch.object(gbcontext, "active_context", return_value=FROM_HOST_ENV):
        hint = gbcontext.server_connection_hint()
    assert (
        hint
        == "Check that the server at https://gb.example.com is running and reachable."
    )


@pytest.mark.parametrize(
    "ctx",
    [
        gbcontext.Context(
            name="local", server="http://127.0.0.1:8080", origin=gbcontext._BUILTIN
        ),
        gbcontext.Context(
            name="new",
            server="http://127.0.0.1:8080",
            origin=gbcontext._FROM_CONFIG,
            pending=True,
        ),
    ],
    ids=["builtin-local", "pending"],
)
def test_hint_for_an_unsaved_context_names_only_the_server(ctx):
    """The built-in `local` and a not-yet-saved login target aren't in the config."""
    with patch.object(gbcontext, "active_context", return_value=ctx):
        hint = gbcontext.server_connection_hint()
    assert "http://127.0.0.1:8080" in hint
    assert "context '" not in hint


@pytest.mark.parametrize("exc", [OSError("unreadable"), SystemExit(1)])
def test_hint_survives_an_unreadable_config(exc):
    """Resolving the context can exit on a corrupt ~/.gbcli/config; the hint
    falls back instead."""
    with patch.object(gbcontext, "active_context", side_effect=exc):
        assert gbcontext.server_connection_hint() == SERVER_CONNECTION_HINT


def test_hint_without_a_context_falls_back():
    """No resolvable context → the generic hint, without exiting."""
    with patch.object(
        gbcontext, "active_context", side_effect=gbcontext.ContextError("none")
    ):
        assert gbcontext.server_connection_hint() == SERVER_CONNECTION_HINT
    assert "VPN" not in SERVER_CONNECTION_HINT


@pytest.mark.parametrize(
    "detail, text",
    [
        ("plain", "plain"),
        (
            [{"loc": ["body", "spec", "name"], "msg": "field required"}],
            "spec.name: field required",
        ),
        ([{"loc": [], "msg": "a"}, {"msg": "b"}], "a; b"),
        # Only a leading "body" is FastAPI's location; a field named body is kept.
        ([{"loc": ["body", "spec", "body"], "msg": "x"}], "spec.body: x"),
        ([{"loc": ["query", "limit"], "msg": "x"}], "query.limit: x"),
        # A null or non-list loc doesn't crash.
        ([{"loc": None, "msg": "x"}], "x"),
        ([{"loc": "body", "msg": "x"}], "x"),
        ({"error": "x"}, '{"error": "x"}'),
    ],
)
def test_format_detail(detail, text):
    """gbserver's detail as user text: strings as-is, 422 lists joined, else JSON."""
    assert format_detail(detail) == text

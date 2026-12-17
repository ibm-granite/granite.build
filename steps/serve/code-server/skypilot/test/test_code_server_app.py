# SPDX-License-Identifier: Apache-2.0

"""src/code_server_app.py: upstream's code API behind a bearer token.

A stand-in for open_instruct.code_utils.api (a FastAPI app with upstream's three
routes) is put in sys.modules, so these run without an Open-Instruct checkout.
"""

import importlib.util
import pathlib
import sys
import types

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

_APP = pathlib.Path(__file__).resolve().parents[1] / "src" / "code_server_app.py"


@pytest.fixture
def stub_upstream(monkeypatch):
    upstream = fastapi.FastAPI()
    calls = []

    @upstream.get("/health")
    async def health():
        return {"status": "healthy"}

    @upstream.post("/test_program")
    async def test_program(body: dict):
        calls.append(body)
        return {"results": [1], "runtimes": [0.0]}

    @upstream.post("/test_program_stdio")
    async def test_program_stdio(body: dict):
        calls.append(body)
        return {"results": [1], "runtimes": [0.0]}

    mod = types.ModuleType("open_instruct.code_utils.api")
    mod.app = upstream
    for name in ("open_instruct", "open_instruct.code_utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "open_instruct.code_utils.api", mod)
    return calls


def _load(monkeypatch, token_file):
    if token_file is None:
        monkeypatch.delenv("CODE_SERVER_TOKEN_FILE", raising=False)
    else:
        monkeypatch.setenv("CODE_SERVER_TOKEN_FILE", str(token_file))
    spec = importlib.util.spec_from_file_location("code_server_app", _APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def client(stub_upstream, monkeypatch, tmp_path):
    tok = tmp_path / "code-server.token"
    tok.write_text("s3cret-token\n")
    return TestClient(_load(monkeypatch, tok).app), stub_upstream


_BODY = {"program": "x = 1", "tests": ["assert x == 1"]}


def test_health_is_open(client):
    c, _ = client
    r = c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "healthy"}


@pytest.mark.parametrize("path", ["/test_program", "/test_program_stdio"])
def test_the_token_lets_a_request_through(client, path):
    c, calls = client
    r = c.post(path, json=_BODY, headers={"Authorization": "Bearer s3cret-token"})
    assert r.status_code == 200 and r.json()["results"] == [1]
    assert calls == [_BODY]


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": "s3cret-token"},
        {"Authorization": "Bearer s3cret-token-and-more"},
        {"Authorization": "Basic s3cret-token"},
    ],
)
@pytest.mark.parametrize("path", ["/test_program", "/test_program_stdio"])
def test_refused_without_the_token(client, path, headers):
    c, calls = client
    r = c.post(path, json=_BODY, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert calls == []


@pytest.mark.parametrize("method, path", [("GET", "/docs"), ("POST", "/health")])
def test_only_get_health_is_open(client, method, path):
    c, _ = client
    assert c.request(method, path).status_code == 401


def test_no_token_file_variable(stub_upstream, monkeypatch):
    with pytest.raises(SystemExit, match="CODE_SERVER_TOKEN_FILE is not set"):
        _load(monkeypatch, None)


def test_a_missing_token_file(stub_upstream, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="cannot read"):
        _load(monkeypatch, tmp_path / "missing")


def test_an_empty_token_file(stub_upstream, monkeypatch, tmp_path):
    tok = tmp_path / "t"
    tok.write_text("\n")
    with pytest.raises(SystemExit, match="holds no token"):
        _load(monkeypatch, tok)

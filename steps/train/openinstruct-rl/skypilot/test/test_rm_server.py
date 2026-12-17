# SPDX-License-Identifier: Apache-2.0

"""src/rm_server.py: the request checks and the HTTP app, with a fake scorer.

Loading and running the real reward model is the rm-server step's build test.
"""

import importlib.util
import math
import pathlib

import pytest

_PATH = pathlib.Path(__file__).resolve().parents[1] / "src" / "rm_server.py"
_spec = importlib.util.spec_from_file_location("rm_server", _PATH)
rm_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm_server)

_CHAT = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "abc"}]


@pytest.mark.parametrize(
    "pad, eos, unpadded",
    [(None, 2, True), (2, 2, True), (0, 2, False), (None, None, True)],
)
def test_padding_never_reuses_eos(pad, eos, unpadded):
    assert rm_server.pads_with_eos(pad, eos) is unpadded


class TestCheckChats:
    def test_good(self):
        assert rm_server.check_chats({"chats": [_CHAT]}) == [_CHAT]

    def test_extra_message_keys_dropped(self):
        chat = [{"role": "user", "content": "q", "name": "x"}]
        assert rm_server.check_chats({"chats": [chat]}) == [
            [{"role": "user", "content": "q"}]
        ]

    @pytest.mark.parametrize(
        "body",
        [
            None,
            [],
            {},
            {"chats": []},
            {"chats": [[]]},
            {"chats": ["hi"]},
            {"chats": [[{"role": "user"}]]},
            {"chats": [[{"role": "user", "content": 3}]]},
        ],
    )
    def test_bad(self, body):
        with pytest.raises(rm_server.BadRequest):
            rm_server.check_chats(body)


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    calls = []

    def scorer(chats):
        calls.append(chats)
        return [float(len(c[-1]["content"])) for c in chats]

    c = TestClient(rm_server.build_app(scorer, "/models/rm", b"s3cret"))
    c.headers["Authorization"] = "Bearer s3cret"
    return c, calls


class TestApp:
    def test_health(self, client):
        c, _ = client
        assert c.get("/health").json() == {"status": "ok", "model": "/models/rm"}

    def test_scores(self, client):
        c, calls = client
        r = c.post("/get_scores", json={"chats": [_CHAT, _CHAT[:1]]})
        assert r.status_code == 200
        assert r.json() == {"scores": [3.0, 1.0]}
        assert calls == [[_CHAT, _CHAT[:1]]]

    def test_bad_request(self, client):
        c, calls = client
        assert c.post("/get_scores", json={"chats": "x"}).status_code == 400
        assert c.post("/get_scores", content=b"not json").status_code == 400
        assert calls == []

    def test_non_finite_score_is_an_error(self):
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        c = TestClient(rm_server.build_app(lambda chats: [math.nan], "/m", b"t"))
        r = c.post(
            "/get_scores",
            json={"chats": [_CHAT]},
            headers={"Authorization": "Bearer t"},
        )
        assert r.status_code == 500


class TestAuth:
    @pytest.mark.parametrize(
        "auth", [None, "Bearer wrong", "s3cret", "Bearer s3cret2", "bearer s3cret"]
    )
    def test_scores_refused_without_the_token(self, client, auth):
        c, calls = client
        headers = {} if auth is None else {"Authorization": auth}
        if auth is None:
            del c.headers["Authorization"]
        r = c.post("/get_scores", json={"chats": [_CHAT]}, headers=headers)
        assert r.status_code == 401
        assert r.headers["www-authenticate"] == "Bearer"
        assert calls == []

    def test_health_needs_no_token(self, client):
        c, _ = client
        del c.headers["Authorization"]
        assert c.get("/health").status_code == 200

    def test_other_paths_need_the_token(self, client):
        c, _ = client
        del c.headers["Authorization"]
        assert c.get("/docs").status_code == 401
        assert c.post("/health").status_code == 401

    def test_empty_token_refused(self):
        with pytest.raises(ValueError):
            rm_server.BearerTokenMiddleware(object(), b"")

    @pytest.mark.parametrize("content", [None, "", " \n"])
    def test_bad_token_file(self, tmp_path, content):
        p = tmp_path / "rm-server.token"
        if content is not None:
            p.write_text(content)
        with pytest.raises(SystemExit, match="token"):
            rm_server.read_token(str(p))

    def test_token_file_stripped(self, tmp_path):
        p = tmp_path / "rm-server.token"
        p.write_text("abc\n")
        assert rm_server.read_token(str(p)) == b"abc"

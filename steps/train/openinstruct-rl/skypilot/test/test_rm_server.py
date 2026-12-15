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

    return TestClient(rm_server.build_app(scorer, "/models/rm")), calls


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

        c = TestClient(rm_server.build_app(lambda chats: [math.nan], "/m"))
        assert c.post("/get_scores", json={"chats": [_CHAT]}).status_code == 500

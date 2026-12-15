# SPDX-License-Identifier: Apache-2.0

"""The build event subscription REST API against a local RabbitMQ.

The full client flow, with the server in-process and a RabbitMQ anyone can start:

  1. POST /api/v1/builds/{build_id}/events/subscribe (GitHub-token auth, GitHub mocked)
  2. Connect to RabbitMQ with the scoped credentials it returns
  3. Publish an event with the admin credentials, as the server would
  4. Check that the scoped consumer receives it

``make start-rabbitmq`` starts the broker in a container (``make stop-rabbitmq``
removes it); it listens on localhost:5672 (AMQP) and localhost:15672 (management),
which match the GBSERVER_RABBITMQ_* defaults. Without a reachable broker, or without
aio_pika (the ``thirdparty`` extra), the tests skip and say why.
"""

import asyncio
import base64
import json
import socket
import time
import urllib.error
import urllib.request
import uuid
from urllib.parse import quote, urlparse

import pytest
from libgbtest.api.utils import AbstractMockedGitHubAPITest
from libgbtest.constants import extended_testing_only

from gbserver.storage.stored_build import StoredBuild
from gbserver.types.constants import (
    GBSERVER_BUILD_EVENTS_EXCHANGE,
    GBSERVER_RABBITMQ_MGMT_PASSWORD,
    GBSERVER_RABBITMQ_MGMT_URL,
    GBSERVER_RABBITMQ_MGMT_USER,
    PUBLIC_SPACE_NAME,
)
from gbserver.types.status import Status
from gbserver.utils.optional_imports import HAS_RABBITMQ

_MGMT_HOST = urlparse(GBSERVER_RABBITMQ_MGMT_URL).hostname or "localhost"
_MGMT_PORT = urlparse(GBSERVER_RABBITMQ_MGMT_URL).port or 15672
_AMQP_PORT = 5672


def _reachable(host: str, port: int) -> bool:
    """Whether ``host:port`` accepts a TCP connection."""
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.standalone,
    pytest.mark.docker_required,
    extended_testing_only,
    pytest.mark.skipif(
        not HAS_RABBITMQ, reason="aio_pika not installed (the `thirdparty` extra)"
    ),
]


@pytest.fixture(autouse=True, scope="module")
def _require_rabbitmq():
    """Skip unless the local test broker is up. Probed here, not at import, so that
    collecting the module (which every run does, even when -m deselects it) opens no
    sockets. Module scope runs it before the class-scoped server and exchange setup.

    The broker comes from GBSERVER_RABBITMQ_MGMT_URL, which the server reads too. The
    tests create users and publish events on it, so they run only against a local one.
    """
    if _MGMT_HOST not in ("localhost", "127.0.0.1", "::1"):
        pytest.skip(
            f"GBSERVER_RABBITMQ_MGMT_URL names {_MGMT_HOST}; these tests create users "
            "and publish events, so they run only against a local broker "
            "(make start-rabbitmq)"
        )
    if not (_reachable(_MGMT_HOST, _MGMT_PORT) and _reachable(_MGMT_HOST, _AMQP_PORT)):
        pytest.skip(
            f"RabbitMQ not available on {_MGMT_HOST}:{_AMQP_PORT}/{_MGMT_PORT} "
            "(run 'make start-rabbitmq')"
        )


_SUBSCRIBE_URL = "api/v1/builds/{build_id}/events/subscribe"


class TestSubscribeAPIRabbitMQ(AbstractMockedGitHubAPITest):
    """The subscribe endpoint provisioning real scoped RabbitMQ credentials."""

    @pytest.fixture(autouse=True, scope="class")
    def _declare_build_events_exchange(self):
        """Declare the build events exchange, as the server's publisher does at startup.

        Provisioning grants topic permissions on it, which fails if it doesn't exist.
        """
        asyncio.run(_declare_exchange(GBSERVER_BUILD_EVENTS_EXCHANGE))

    @pytest.fixture
    def scoped_users(self):
        """The scoped users a test's subscriptions provision, deleted after the test.

        Against the throwaway ``make start-rabbitmq`` broker they would go with the
        container, but a long-lived local broker would keep them until their TTL.
        """
        usernames: list[str] = []
        yield usernames
        for username in usernames:
            _delete_user(username)

    def _subscribe(self, build_id: str, scoped_users: list[str]):
        """POST the subscribe endpoint as the default caller; record the user it provisions.

        Args:
            build_id: The build to subscribe to.
            scoped_users: The ``scoped_users`` fixture, which deletes them afterwards.

        Returns:
            The response.
        """
        resp = self.get_test_client().post(_SUBSCRIBE_URL.format(build_id=build_id))
        if resp.status_code == 200:
            scoped_users.append(resp.json()["username"])
        return resp

    def _server_env(self) -> dict[str, str]:
        """Take the RabbitMQ path: in STANDALONE the server picks NATS unless RABBITMQ_HOST is set.

        Returns:
            The base env, with RABBITMQ_HOST and a plain (non-TLS) AMQP port.
        """
        return {
            **super()._server_env(),
            "RABBITMQ_HOST": _MGMT_HOST,
            "GBSERVER_RABBITMQ_AMQP_PORT": str(_AMQP_PORT),
            "RABBITMQ_TLS": "false",
        }

    def _add_running_build(self) -> str:
        """Store a running build owned by the default caller; return its id."""
        build_id = f"rmq-{uuid.uuid4()}"
        self.storage.build_storage.add(
            StoredBuild(
                uuid=build_id,
                name="subscribe-test",
                space_name=PUBLIC_SPACE_NAME,
                source_uri="",
                username=self.get_caller_username(),
                build_archive="",
                status=Status.RUNNING,
            )
        )
        return build_id

    def test_subscribe_returns_credentials(self, scoped_users):
        build_id = self._add_running_build()

        resp = self._subscribe(build_id, scoped_users)

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["delivery_type"] == "rabbitmq"
        assert data["host"] == _MGMT_HOST
        assert data["port"] == _AMQP_PORT
        assert data["username"]
        assert data["password"]
        assert data["exchange"]
        assert data["routing_key"] == f"build.{build_id}.#"
        assert data["expires_at"] > int(time.time())

    def test_subscribe_and_receive_events(self, scoped_users):
        build_id = self._add_running_build()

        resp = self._subscribe(build_id, scoped_users)
        assert resp.status_code == 200, resp.text

        received = asyncio.run(_consume_one_published_event(build_id, resp.json()))

        assert len(received) == 1, f"expected 1 event, got {received}"
        assert received[0]["build_id"] == build_id
        assert received[0]["event_type"] == "status_event"

    def test_subscribe_unknown_build_returns_404(self):
        resp = self.get_test_client().post(
            _SUBSCRIBE_URL.format(build_id="nonexistent-build-00000")
        )
        assert resp.status_code == 404

    def test_subscribe_other_users_build_returns_403(self):
        build_id = self._add_running_build()

        resp = self.get_test_client(self.non_admin_identity()).post(
            _SUBSCRIBE_URL.format(build_id=build_id)
        )

        assert resp.status_code == 403, resp.text

    def test_subscribe_without_auth_returns_401(self):
        client = self.get_test_client()
        client.headers.pop("authorization")
        resp = client.post(_SUBSCRIBE_URL.format(build_id="dummy-build-id-12345"))
        assert resp.status_code == 401


def _delete_user(username: str) -> None:
    """Delete broker user ``username`` through the management API; gone already is fine.

    Args:
        username: The RabbitMQ user to delete.
    """
    auth = base64.b64encode(
        f"{GBSERVER_RABBITMQ_MGMT_USER}:{GBSERVER_RABBITMQ_MGMT_PASSWORD}".encode()
    ).decode()
    req = urllib.request.Request(
        f"{GBSERVER_RABBITMQ_MGMT_URL.rstrip('/')}/api/users/{quote(username, safe='')}",
        method="DELETE",
        headers={"Authorization": f"Basic {auth}"},
    )
    try:
        urllib.request.urlopen(req, timeout=5).close()
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise


async def _admin_connect():
    """Connect to the broker with the admin credentials the server publishes with."""
    import aio_pika

    return await aio_pika.connect(
        host=_MGMT_HOST,
        port=_AMQP_PORT,
        login=GBSERVER_RABBITMQ_MGMT_USER,
        password=GBSERVER_RABBITMQ_MGMT_PASSWORD,
    )


async def _declare_exchange(name: str) -> None:
    """Declare the durable topic exchange ``name`` (a no-op if it exists)."""
    import aio_pika

    conn = await _admin_connect()
    try:
        chan = await conn.channel()
        await chan.declare_exchange(name, aio_pika.ExchangeType.TOPIC, durable=True)
    finally:
        await conn.close()


async def _consume_one_published_event(build_id: str, sub: dict) -> list[dict]:
    """Consume as the scoped user while the admin publishes one event for ``build_id``.

    Args:
        build_id: The build the subscription is for.
        sub: The subscribe endpoint's response.

    Returns:
        The decoded events the scoped consumer received.
    """
    import aio_pika

    received: list[dict] = []
    consumer_conn = await aio_pika.connect(
        host=sub["host"],
        port=sub["port"],
        login=sub["username"],
        password=sub["password"],
    )
    pub_conn = await _admin_connect()
    try:
        pub_chan = await pub_conn.channel()
        pub_exchange = await pub_chan.declare_exchange(
            sub["exchange"], aio_pika.ExchangeType.TOPIC, durable=True
        )

        consumer_chan = await consumer_conn.channel()
        # A temporary queue, as docs/builds/event-notifications.md tells clients to
        # declare (RabbitMQ 4 refuses transient non-exclusive queues).
        queue = await consumer_chan.declare_queue(
            sub["queue"], exclusive=True, auto_delete=True
        )
        exchange = await consumer_chan.get_exchange(sub["exchange"], ensure=False)
        await queue.bind(exchange, routing_key=sub["routing_key"])

        async def on_message(message: aio_pika.abc.AbstractIncomingMessage):
            async with message.process():
                received.append(json.loads(message.body))

        await queue.consume(on_message)

        event = {
            "build_id": build_id,
            "event_type": "status_event",
            "timestamp": int(time.time()),
            "source": "subscribe-api-test",
            "status": "running",
        }
        await pub_exchange.publish(
            aio_pika.Message(json.dumps(event).encode()),
            routing_key=f"build.{build_id}.status_event",
        )
        for _ in range(20):
            if received:
                break
            await asyncio.sleep(0.5)
    finally:
        await consumer_conn.close()
        await pub_conn.close()
    return received

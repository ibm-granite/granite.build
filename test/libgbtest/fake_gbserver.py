# SPDX-License-Identifier: Apache-2.0

"""A fake ``gbserver standalone --service-dir`` for ``gb server`` / gbmcp tests.

The fake keeps the real server's contract (takes the pid lock, records its
state, stamps ``stopped_at`` on SIGTERM, answers the ready probe) without
booting gbserver, so start/stop/restart/crash run in seconds.
"""

import os
import signal
import socket
import sys
import textwrap
import threading

from gbcommon.utils import server_service as ss

FAKE_SERVER = textwrap.dedent("""
    import http.server, os, signal, sys
    from gbcommon.utils import server_service as ss

    port, root, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    if mode == "fail":
        print("boom: startup failed", flush=True)
        sys.exit(1)
    paths = ss.ServicePaths.resolve(root)
    lock = ss.acquire_server_lock(paths)
    ss.record_started(paths, port=port, host="127.0.0.1",
                      url=f"http://127.0.0.1:{port}", cwd=os.getcwd())

    class Ready(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/api/v1/deployment-config" else 404)
            self.end_headers()
        def log_message(self, *a):
            pass

    def on_term(*_):
        if mode == "ignore-term":
            return
        ss.mark_stopped(paths, os.getpid())
        lock.release()
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    print("fake server up", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), Ready).serve_forever()
    """)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeReadyServer:
    """Something answering the ready probe, like an untracked gbserver."""

    def __init__(self, port):
        import http.server

        class Ready(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", port), Ready)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def occupy(port):
    s = socket.socket()
    # The port may be in TIME_WAIT from a server the test just stopped.
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen()
    return s


def install_fake(monkeypatch, tmp_path, svc):
    """Make ``svc.start`` launch the fake; set ``.mode`` on the result to pick its
    behavior ("ok", "fail", "ignore-term").

    Also clears GBSERVER_PORT (it would count as an asked-for port) and moves the
    picked-port range to a free base, away from 8080 where a developer's server
    may run, so nothing answers there and no untracked server is reported.
    """
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)

    class Fake:
        mode = "ok"

    def command(port, host, space_dir, service_paths):
        return [
            sys.executable,
            str(script),
            str(port),
            str(service_paths.root),
            Fake.mode,
        ]

    monkeypatch.setattr(svc, "_command", command)
    monkeypatch.delenv("GBSERVER_PORT", raising=False)
    monkeypatch.setattr(svc, "DEFAULT_PORT", free_port())
    monkeypatch.setattr(svc, "AUTO_PORT_TRIES", 3)
    return Fake


def kill_tracked(paths) -> None:
    """SIGKILL a fake a test left running (and its process group)."""
    pid = ss.running_pid(paths)
    if pid:
        os.killpg(pid, signal.SIGKILL)

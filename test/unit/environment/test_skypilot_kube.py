# SPDX-License-Identifier: Apache-2.0

"""``kube_configs``: one kubeconfig per environment instance, per request (#571)."""

import ast
import asyncio
import inspect
import os
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from gbserver.environment import skypilot as sp
from gbserver.environment import skypilot_kube as sk
from gbserver.types.environmentconfig import EnvironmentConfig, KubeConfigEntry
from gbserver.types.errors import SkypilotConfigCollisionError

pytestmark = pytest.mark.skipif(not sp.HAS_SKYPILOT, reason="needs skypilot")


def _kubeconfig(context="remote", user=None, cluster=None, ctx_extra=None):
    return yaml.safe_dump(
        {
            "apiVersion": "v1",
            "kind": "Config",
            "clusters": [
                {"name": "c", "cluster": cluster or {"server": "https://a:6443"}}
            ],
            "users": [{"name": "u", "user": user or {"token": "t1"}}],
            "contexts": [
                {
                    "name": context,
                    "context": {"cluster": "c", "user": "u", **(ctx_extra or {})},
                }
            ],
        }
    )


def _user_kubeconfig(path, *names, current=None):
    path.write_text(
        yaml.safe_dump(
            {
                "clusters": [
                    {"name": n, "cluster": {"server": "https://u"}} for n in names
                ],
                "users": [{"name": n, "user": {"token": "u"}} for n in names],
                "contexts": [
                    {"name": n, "context": {"cluster": n, "user": n}} for n in names
                ],
                **({"current-context": current} if current else {}),
            }
        )
    )


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    """Never touch the real ~/.sky or kubeconfig."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("KUBECONFIG", str(tmp_path / "user-kubeconfig"))
    monkeypatch.delenv("SKYPILOT_IN_CLUSTER_CONTEXT_NAME", raising=False)
    # Each test's home gets its own owner lock, as one process's home would.
    monkeypatch.setattr(sk, "_OWNER_LOCK", None)
    yield
    if sk._OWNER_LOCK is not None and sk._OWNER_LOCK.pid == os.getpid():
        os.close(sk._OWNER_LOCK.fd)  # releases the flock too


@pytest.fixture
def local_server(monkeypatch):
    """A local server that keeps the forwarded KUBECONFIG; no real server."""
    monkeypatch.setattr(sp, "_ensure_skypilot_api_running", lambda: None)
    monkeypatch.setattr(sk, "check_server_forwards_kubeconfig", lambda env: None)


def _build(text, context="remote", secret="kc"):
    return sk.build_instance_kubeconfig(
        [KubeConfigEntry(context=context, kubeconfig=secret)], {secret: text}, "env"
    )


def _env(config=None, secrets=None, name="env-k"):
    return sp.Skypilot(
        event_q=asyncio.Queue(),
        environment_config=EnvironmentConfig(
            name=name, type="Skypilot", config=config or _config()
        ),
        secrets=secrets if secrets is not None else {"kc": _kubeconfig()},
    )


def _config(contexts=("remote",), kube=True):
    cfg = {
        "default_cloud": "kubernetes",
        "cloud_config": {"kubernetes": {"allowed_contexts": list(contexts)}},
    }
    if kube:
        cfg["kube_configs"] = [{"context": "remote", "kubeconfig": "kc"}]
    return cfg


# --------------------------------------------------------------------------- #
# Validation of the secret
# --------------------------------------------------------------------------- #


class TestSecretValidation:
    @pytest.mark.parametrize(
        "user",
        [
            {"exec": {"command": "touch", "args": ["/tmp/PWNED"]}},
            {"auth-provider": {"name": "oidc", "config": {}}},
            {"client-key": "k.pem", "client-certificate": "c.pem"},
            {"tokenFile": "/var/run/token"},
        ],
    )
    def test_commands_and_file_paths_refused(self, user):
        with pytest.raises(ValueError, match="not allowed in kube_configs") as e:
            _build(_kubeconfig(user=user))
        assert "PWNED" not in str(e.value) and "/var/run" not in str(e.value)

    def test_ca_file_path_refused(self):
        with pytest.raises(ValueError, match="cluster fields"):
            _build(_kubeconfig(cluster={"server": "s", "certificate-authority": "ca"}))

    @pytest.mark.parametrize(
        "user",
        [
            {"token": "t"},
            {"client-certificate-data": "Y2VydA==", "client-key-data": "a2V5"},
            {"username": "u", "password": "p"},
        ],
    )
    def test_static_credentials_accepted(self, user):
        doc = _build(_kubeconfig(user=user))
        assert doc["users"][0] == {"name": "gbserver/remote", "user": user}

    @pytest.mark.parametrize(
        "user", [{"token": {"a": 1}}, {"token": 1}, {"client-key-data": "not b64!"}]
    )
    def test_bad_values_refused(self, user):
        with pytest.raises(ValueError, match="invalid values"):
            _build(_kubeconfig(user=user))

    def test_line_wrapped_base64_accepted(self):
        """kubectl accepts certs pasted as YAML block scalars."""
        wrapped = "Y2Vy\ndEhl\ncmU=\n"  # "certhere" wrapped
        doc = _build(
            _kubeconfig(cluster={"server": "s", "certificate-authority-data": wrapped})
        )
        assert doc["clusters"][0]["cluster"]["certificate-authority-data"] == wrapped

    def test_bool_flags_must_be_bool(self):
        with pytest.raises(ValueError, match="invalid values"):
            _build(
                _kubeconfig(cluster={"server": "s", "insecure-skip-tls-verify": "y"})
            )
        _build(_kubeconfig(cluster={"server": "s", "insecure-skip-tls-verify": True}))

    def test_context_only_keeps_namespace(self):
        doc = _build(_kubeconfig(ctx_extra={"namespace": "team-a"}))
        assert doc["contexts"][0]["context"] == {
            "namespace": "team-a",
            "cluster": "gbserver/remote",
            "user": "gbserver/remote",
        }
        with pytest.raises(ValueError, match="context fields"):
            _build(_kubeconfig(ctx_extra={"extensions": []}))

    @pytest.mark.parametrize(
        "ns", ["a;touch /tmp/pwn;", "Team", "-a", "a" * 64, "a b", "a\n"]
    )
    def test_bad_namespace_refused(self, ns):
        """SkyPilot puts it unquoted into an SSH ProxyCommand on the host."""
        with pytest.raises(ValueError, match="namespace"):
            _build(_kubeconfig(ctx_extra={"namespace": ns}))

    @pytest.mark.parametrize("ns", ["default", "team-a", "a" * 63, "x1"])
    def test_good_namespace_accepted(self, ns):
        _build(_kubeconfig(ctx_extra={"namespace": ns}))

    def test_sibling_keys_dropped(self):
        doc = yaml.safe_load(_kubeconfig())
        doc["users"][0]["exec"] = {"command": "evil"}
        out = _build(yaml.safe_dump(doc))
        assert "evil" not in yaml.safe_dump(out)

    @pytest.mark.parametrize(
        "text",
        [None, 5, "[" * 20000, "a: [", "- 1", yaml.safe_dump({"contexts": 5})],
    )
    def test_malformed_secret_is_a_value_error(self, text):
        with pytest.raises(ValueError) as e:
            _build(text)
        assert e.value.__cause__ is None

    @pytest.mark.parametrize(
        "name", ["mine ", "a\tb", "-x", "in-cluster\u200b", "", "remote\n"]
    )
    def test_odd_context_names_refused(self, name):
        with pytest.raises(ValueError, match="may use only"):
            _build(_kubeconfig(context=name), context=name)

    @pytest.mark.parametrize(
        "name", ["in-cluster", "ssh-pool", "gbserver-no-default-context"]
    )
    def test_reserved_names_refused(self, name):
        with pytest.raises(ValueError, match="reserved"):
            _build(_kubeconfig(context=name), context=name)

    def test_missing_secret_does_not_echo_the_value(self):
        with pytest.raises(ValueError, match="not in the space's secrets") as e:
            sk.build_instance_kubeconfig(
                [KubeConfigEntry(context="remote", kubeconfig="apiVersion: v1 SECRET")],
                {},
                "env",
            )
        assert "SECRET" not in str(e.value)

    def test_repeated_context_refused(self):
        e = KubeConfigEntry(context="remote", kubeconfig="kc")
        with pytest.raises(ValueError, match="more than once"):
            sk.build_instance_kubeconfig([e, e], {"kc": _kubeconfig()}, "env")


# --------------------------------------------------------------------------- #
# The user's own kubeconfig
# --------------------------------------------------------------------------- #


class TestUserKubeconfig:
    @pytest.mark.parametrize("clash", ["remote", "gbserver/remote"])
    def test_name_clashes_refused(self, tmp_path, clash):
        _user_kubeconfig(tmp_path / "user-kubeconfig", clash)
        with pytest.raises(SkypilotConfigCollisionError, match="your own kubeconfig"):
            _build(_kubeconfig())

    def test_users_current_context_naming_it_refused(self, tmp_path):
        (tmp_path / "user-kubeconfig").write_text(
            yaml.safe_dump({"current-context": "remote"})
        )
        with pytest.raises(SkypilotConfigCollisionError, match="current-context"):
            _build(_kubeconfig())

    def test_placeholder_default_without_a_user_default(self):
        doc = _build(_kubeconfig())
        assert doc["current-context"] == "gbserver-no-default-context"
        names = {c["name"] for c in doc["contexts"]}
        assert names == {"remote", "gbserver-no-default-context"}

    def test_no_placeholder_when_the_user_has_a_default(self, tmp_path):
        _user_kubeconfig(tmp_path / "user-kubeconfig", "mine", current="mine")
        doc = _build(_kubeconfig())
        assert "current-context" not in doc
        assert [c["name"] for c in doc["contexts"]] == ["remote"]

    def test_user_files_come_first_on_the_request(self, tmp_path):
        f = tmp_path / "instance.yaml"
        assert sk.request_kubeconfig(f) == os.pathsep.join(
            [str(tmp_path / "user-kubeconfig"), str(f)]
        )


# --------------------------------------------------------------------------- #
# Instance files
# --------------------------------------------------------------------------- #


class TestInstanceFile:
    def test_written_0600_with_only_its_contexts(self, tmp_path):
        path = sk.instance_kubeconfig_path("abc")
        sk.write_instance_kubeconfig(_build(_kubeconfig()), path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.parent == tmp_path / ".sky" / sk.KUBE_DIR
        assert path.name.startswith(f"{sk._host_id()}-{os.getpid()}-")

    def test_sweep_keeps_live_processes_and_removes_the_rest(self, tmp_path):
        d = tmp_path / ".sky" / sk.KUBE_DIR
        d.mkdir(parents=True)
        me = sk._process_tag()
        host, pid, start = me.split("-")
        files = {
            "mine": d / f"{me}-a.yaml",
            "mine_tmp": d / f"{me}-a.x.tmp",
            "dead_pid": d / f"{host}-999999999-1-b.yaml",
            "reused_pid": d / f"{host}-{pid}-{int(start) - 1000}-c.yaml",
            "other_host": d / "deadbeef-999999999-1-d.yaml",
            "other": d / "notes.txt",
        }
        for f in files.values():
            f.write_text("x")
        sk.sweep_stale_instance_files(d)
        kept = {k for k, f in files.items() if f.exists()}
        assert kept == {"mine", "mine_tmp", "other_host", "other"}

    @staticmethod
    def _owner(d, key, held):
        """A fake owner ``key`` with one instance file; its lock fd if ``held``."""
        import fcntl

        (d / f"{key}-i.yaml").write_text("x")
        lock = d / f"{key}.lock"
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
        if held:
            fcntl.flock(fd, fcntl.LOCK_EX)
            return fd
        os.close(fd)
        return None

    def test_sweep_follows_the_owner_lock_not_the_pid(self, tmp_path):
        """Live: the lock is held, whatever its pid means here (another pid
        namespace, daw3rd's case). Gone: the lock is free, even if its pid now
        runs here (a restarted container, the review's case)."""
        d = tmp_path / ".sky" / sk.KUBE_DIR
        d.mkdir(parents=True)
        host = sk._host_id()
        me = sk._process_tag()
        live = self._owner(d, f"{host}-999999999-1-aaaa", held=True)
        self._owner(d, f"{me}-bbbb", held=False)  # pid alive here, owner gone
        # Another host's lock may live on a filesystem that doesn't share
        # locks with this one: free-looking, but never judged here.
        self._owner(d, "deadbeef-999999999-1-cccc", held=False)
        try:
            sk.sweep_stale_instance_files(d)
            names = sorted(p.name for p in d.iterdir())
        finally:
            os.close(live)
        assert names == sorted(
            [
                f"{host}-999999999-1-aaaa-i.yaml",
                f"{host}-999999999-1-aaaa.lock",
                "deadbeef-999999999-1-cccc-i.yaml",
                "deadbeef-999999999-1-cccc.lock",
            ]
        )

    def test_sweep_keeps_files_it_cannot_judge(self, tmp_path, monkeypatch):
        """No locking on this filesystem, or another host's files: keep."""
        import errno

        d = tmp_path / ".sky" / sk.KUBE_DIR
        d.mkdir(parents=True)
        self._owner(d, f"{sk._host_id()}-999999999-1-aaaa", held=False)
        self._owner(d, "deadbeef-999999999-1-cccc", held=False)

        def no_locks(fd, op):
            raise OSError(errno.ENOLCK, "no locks")

        monkeypatch.setattr(sk.fcntl, "flock", no_locks)
        sk.sweep_stale_instance_files(d)
        assert len(list(d.iterdir())) == 4

    def test_owner_lock_survives_a_concurrent_sweep(self, tmp_path, monkeypatch):
        """A sweep removing the lock file between create and lock: retry."""
        import fcntl

        d = tmp_path / ".sky" / sk.KUBE_DIR
        d.mkdir(parents=True)
        real = fcntl.flock
        calls = []

        def racing_flock(fd, op):
            if not calls:  # first lock: a sweep removed the file meanwhile
                (d / f"{sk._owner_key()}.lock").unlink()
            calls.append(op)
            return real(fd, op)

        monkeypatch.setattr(sk.fcntl, "flock", racing_flock)
        sk.hold_owner_lock(d)
        lock = sk._OWNER_LOCK.path
        assert len(calls) == 2 and lock.exists()
        assert os.fstat(sk._OWNER_LOCK.fd).st_ino == lock.stat().st_ino

    def test_sweep_skips_a_lock_replaced_while_taking_it(self, tmp_path, monkeypatch):
        import fcntl

        d = tmp_path / ".sky" / sk.KUBE_DIR
        d.mkdir(parents=True)
        key = f"{sk._host_id()}-999999999-1-aaaa"
        self._owner(d, key, held=False)
        real = fcntl.flock

        def replacing_flock(fd, op):
            real(fd, op)
            lock = d / f"{key}.lock"  # a new owner's file now has the name
            lock.unlink()
            lock.write_text("")

        monkeypatch.setattr(sk.fcntl, "flock", replacing_flock)
        sk.sweep_stale_instance_files(d)
        assert (d / f"{key}-i.yaml").exists()

    @pytest.mark.parametrize("ends", ["killed", "running", "exits"])
    def test_real_processes(self, tmp_path, ends):
        """A killed gbserver's files are swept; a running one's are kept; a
        normal exit removes its own lock file."""
        import signal
        import subprocess
        import sys

        code = (
            "import os, signal, sys, time\n"
            "from gbserver.environment import skypilot_kube as sk\n"
            "p = sk.instance_kubeconfig_path('x')\n"
            "sk.write_instance_kubeconfig({'a': 1}, p)\n"
            "print(p.name, flush=True)\n"
            f"mode = {ends!r}\n"
            "if mode == 'killed': os.kill(os.getpid(), signal.SIGKILL)\n"
            "if mode == 'running': time.sleep(60)\n"
        )
        env = {**os.environ, "HOME": str(tmp_path)}
        child = subprocess.Popen(
            [sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True
        )
        name = child.stdout.readline().strip()
        d = tmp_path / ".sky" / sk.KUBE_DIR
        try:
            if ends != "running":
                child.wait(timeout=30)
            before = sorted(p.name for p in d.iterdir())
            sk.sweep_stale_instance_files(d)
            left = sorted(p.name for p in d.iterdir())
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGKILL)
                child.wait()
        key = name[: -len("-x.yaml")]
        if ends == "running":
            assert left == sorted([name, f"{key}.lock"])
        else:
            assert left == []
        if ends == "exits":  # removed by the process itself, before any sweep
            assert before == []

    def test_existing_directory_is_tightened_to_0700(self, tmp_path):
        path = sk.instance_kubeconfig_path("abc")
        path.parent.mkdir(parents=True, mode=0o755)
        os.chmod(path.parent, 0o755)
        sk.write_instance_kubeconfig({"a": 1}, path)
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert not list(path.parent.glob("*.tmp"))

    def test_concurrent_writes_never_collide(self, tmp_path):
        import threading
        import time

        path = sk.instance_kubeconfig_path("same")
        doc = _build(_kubeconfig())

        errors = []

        def write():
            try:
                sk.write_instance_kubeconfig(doc, path)
            except Exception as e:  # pylint: disable=broad-exception-caught
                errors.append(e)

        # Daemon threads and a deadline: a failure, not a hang, if two threads
        # ever take the owner lock at once.
        threads = [threading.Thread(target=write, daemon=True) for _ in range(64)]
        for t in threads:
            t.start()
        deadline = time.monotonic() + 30
        for t in threads:
            t.join(timeout=max(0, deadline - time.monotonic()))
        assert not any(t.is_alive() for t in threads) and not errors
        assert yaml.safe_load(path.read_text()) == doc

    def test_file_removed_when_the_instance_is_collected(self, local_server):
        import gc

        env = _env()
        env._kube_request_kubeconfig(True)
        path = env._kube_file
        assert path.exists()
        del env
        gc.collect()
        assert not path.exists()


# --------------------------------------------------------------------------- #
# The SkyPilot client patch
# --------------------------------------------------------------------------- #


class TestRequestPatch:
    def test_forwards_the_contextvar_only_when_set(self, monkeypatch):
        from sky.server import common
        from sky.server.requests import payloads

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        sk.install()
        # Unset: SkyPilot's own value (the process KUBECONFIG) is untouched.
        assert (
            payloads.request_body_env_vars()["KUBECONFIG"] == os.environ["KUBECONFIG"]
        )
        token = sk.set_request_kubeconfig("/a:/b")
        try:
            assert payloads.request_body_env_vars()["KUBECONFIG"] == "/a:/b"
            body = payloads.RequestBody()
            assert body.env_vars["KUBECONFIG"] == "/a:/b"
        finally:
            sk.reset_request_kubeconfig(token)

    def test_not_forwarded_to_a_remote_server(self, monkeypatch):
        from sky.server import common
        from sky.server.requests import payloads

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: False)
        sk.install()
        token = sk.set_request_kubeconfig("/a:/b")
        try:
            assert payloads.request_body_env_vars().get("KUBECONFIG") != "/a:/b"
        finally:
            sk.reset_request_kubeconfig(token)

    def test_upgrade_guard(self):
        """Fails on a SkyPilot upgrade that breaks the single-entry-point assumption."""
        import pydantic
        from sky.server.requests import payloads

        original = getattr(payloads.request_body_env_vars, "__wrapped__", None)
        assert original is not None, "skypilot_kube.install() didn't patch"
        assert inspect.signature(original).parameters == {}
        assert "KUBECONFIG" in payloads.EXTERNAL_LOCAL_ENV_VARS
        assert "request_body_env_vars()" in inspect.getsource(
            payloads.RequestBody.__init__
        )
        others = {
            n
            for n, c in inspect.getmembers(payloads, inspect.isclass)
            if issubclass(c, pydantic.BaseModel)
            and c.__module__ == payloads.__name__
            and not issubclass(c, payloads.RequestBody)
        }
        # These only read an existing request (get, stream, status).
        assert others <= {
            "BasePayload",
            "RequestPayload",
            "RequestStatusBody",
            "StreamBody",
            "UploadZipFileResponse",
        }, others

    def test_concurrent_tasks_build_bodies_with_their_own_value(self, monkeypatch):
        from sky.server import common
        from sky.server.requests import payloads

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        sk.install()

        async def body_for(value):
            token = sk.set_request_kubeconfig(value)
            try:
                await asyncio.sleep(0)
                return await asyncio.to_thread(
                    lambda: payloads.RequestBody().env_vars["KUBECONFIG"]
                )
            finally:
                sk.reset_request_kubeconfig(token)

        async def run():
            return await asyncio.gather(*(body_for(f"/v{i}") for i in range(10)))

        assert asyncio.run(run()) == [f"/v{i}" for i in range(10)]

    def test_sky_executor_carries_the_contextvar(self):
        async def run():
            token = sk.set_request_kubeconfig("/scoped")
            try:
                return await sp._sky_submit_to_thread(sk.current_request_kubeconfig)
            finally:
                sk.reset_request_kubeconfig(token)

        assert asyncio.run(run()) == "/scoped"


# --------------------------------------------------------------------------- #
# The environment instance
# --------------------------------------------------------------------------- #


class TestEnvironmentInstance:
    def test_no_kube_configs_means_no_change(self):
        env = _env(_config(kube=False), secrets={})

        async def call():
            return sk.current_request_kubeconfig()

        with patch.object(sp, "_ensure_skypilot_api_running") as started:
            assert asyncio.run(sp._kube_scoped(True)(lambda self: call())(env)) is None
        started.assert_not_called()

    def test_scope_sets_and_resets_the_request_kubeconfig(self, local_server):
        env = _env()
        seen = []

        async def body(self):
            seen.append(sk.current_request_kubeconfig())
            seen.append(await asyncio.to_thread(sk.current_request_kubeconfig))

        asyncio.run(sp._kube_scoped(True)(body)(env))
        assert seen[0] == seen[1] == sk.request_kubeconfig(env._kube_file)
        assert sk.current_request_kubeconfig() is None
        assert os.environ["KUBECONFIG"].endswith("user-kubeconfig")  # untouched

    def test_two_instances_same_context_name_stay_apart(self, local_server):
        a = _env(secrets={"kc": _kubeconfig(user={"token": "A"})}, name="env-k")
        b = _env(secrets={"kc": _kubeconfig(user={"token": "B"})}, name="env-k")
        va, vb = a._kube_request_kubeconfig(True), b._kube_request_kubeconfig(True)
        assert va != vb and str(b._kube_file) not in va and str(a._kube_file) not in vb
        tokens = {
            p: yaml.safe_load(p.read_text())["users"][0]["user"]["token"]
            for p in (a._kube_file, b._kube_file)
        }
        assert tokens == {a._kube_file: "A", b._kube_file: "B"}

    def test_secrets_are_fixed_per_instance(self, local_server):
        """A rotated secret reaches the next build's instance, not a running one."""
        a = _env(secrets={"kc": _kubeconfig(user={"token": "old"})})
        a._kube_request_kubeconfig(True)
        b = _env(secrets={"kc": _kubeconfig(user={"token": "new"})})
        b._kube_request_kubeconfig(True)

        def tok(e):
            return yaml.safe_load(e._kube_file.read_text())["users"][0]["user"]["token"]

        assert (tok(a), tok(b)) == ("old", "new")

    def test_concurrent_first_calls_on_one_instance(self, local_server, monkeypatch):
        """Parallel steps of one environment share an instance: one file, one value."""
        import concurrent.futures
        import threading
        import time

        env = _env()
        real = sk.instance_kubeconfig_path

        def slow_path(instance_id, home=None):
            time.sleep(0.05)  # widen the first-use window
            return real(instance_id, home)

        monkeypatch.setattr(sk, "instance_kubeconfig_path", slow_path)
        barrier = threading.Barrier(8)

        def call(_):
            barrier.wait()
            return env._kube_request_kubeconfig(True)

        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            results = list(ex.map(call, range(8)))
        assert len(set(results)) == 1 and results[0]
        assert len(list(env._kube_file.parent.glob("*.yaml"))) == 1

    def test_teardown_keeps_the_file_when_validation_would_now_fail(
        self, local_server, monkeypatch
    ):
        """Teardown must reach the cluster even if a setting changed since launch."""
        env = _env()
        launched = env._kube_request_kubeconfig(True)
        monkeypatch.setenv("SKYPILOT_KUBECONFIG_REFRESH_INTERVAL_SECONDS", "60")
        with pytest.raises(ValueError, match="REFRESH_INTERVAL"):
            env._kube_request_kubeconfig(True)  # a new launch is still refused
        assert env._kube_request_kubeconfig(False) == launched

    def test_missing_file_is_rewritten(self, local_server):
        env = _env()
        env._kube_request_kubeconfig(True)
        env._kube_file.unlink()
        env._kube_request_kubeconfig(False)
        assert env._kube_file.exists()

    def test_bad_secret_fails_only_its_instance(self, local_server):
        bad = _env(secrets={"kc": "not: [yaml"})
        good = _env()
        with pytest.raises(ValueError):
            bad._kube_request_kubeconfig(True)
        assert good._kube_request_kubeconfig(True)

    def test_non_strict_failure_logs_once_and_resolves_nothing(self, tmp_path, caplog):
        """A failed rebuild must not fall back to the user's same-named context."""
        _user_kubeconfig(tmp_path / "user-kubeconfig", "remote")  # now clashes
        env = _env()
        first = env._kube_request_kubeconfig(False)
        assert (
            first == env._kube_request_kubeconfig(False) == sk.unresolvable_kubeconfig()
        )
        assert str(tmp_path / "user-kubeconfig") not in first
        assert not Path(first).exists()
        assert caplog.text.count("kube_configs not applied") == 1

    @pytest.mark.parametrize(
        "cloud_config,ok",
        [
            ({"kubernetes": {"allowed_contexts": ["remote"]}}, True),
            ({"kubernetes": {"allowed_contexts": "all"}}, True),
            ({"kubernetes": {"allowed_contexts": ["other"]}}, False),
            ({}, False),
            (
                {
                    "kubernetes": {"allowed_contexts": ["other"]},
                    "workspaces": {
                        "default": {"kubernetes": {"allowed_contexts": ["remote"]}}
                    },
                },
                True,
            ),
        ],
    )
    def test_contexts_must_be_pinned(self, cloud_config, ok):
        cfg = {**_config(), "cloud_config": cloud_config}
        env = _env(cfg)
        if ok:
            assert env._kube_config_entries()
        else:
            with pytest.raises(ValueError, match="must also be listed"):
                env._kube_config_entries()

    def test_malformed_entry_does_not_echo_the_input(self):
        cfg = {
            **_config(),
            "kube_configs": [{"context": "remote", "kubeconfig": {"token": "S3CRET"}}],
        }
        with pytest.raises(ValueError, match="malformed") as e:
            _env(cfg)._kube_config_entries()
        assert "S3CRET" not in str(e.value)

    @pytest.mark.parametrize(
        "cloud_config",
        [
            {
                "kubernetes": {
                    "allowed_contexts": ["remote"],
                    "remote_identity": "LOCAL_CREDENTIALS",
                }
            },
            {
                "kubernetes": {"allowed_contexts": ["remote"]},
                "workspaces": {
                    "w": {"kubernetes": {"remote_identity": "LOCAL_CREDENTIALS"}}
                },
            },
            {
                "kubernetes": {
                    "allowed_contexts": ["remote"],
                    "remote_identity": [{"gb-*": "LOCAL_CREDENTIALS"}],
                }
            },
        ],
    )
    def test_local_credentials_refused(self, cloud_config):
        """SkyPilot would leave the flattened credentials in a temp file."""
        with pytest.raises(ValueError, match="LOCAL_CREDENTIALS"):
            _env({**_config(), "cloud_config": cloud_config})._kube_config_entries()

    def test_host_config_does_not_decide(self, tmp_path):
        """The host-shared file is rewritten by other envs: it can't be checked
        once, and another env's value mustn't refuse this one. The server
        plugin refuses the upload itself (TestCredentialUpload)."""
        (tmp_path / ".sky").mkdir()
        (tmp_path / ".sky" / "config.yaml").write_text(
            yaml.safe_dump({"kubernetes": {"remote_identity": "LOCAL_CREDENTIALS"}})
        )
        assert _env()._kube_config_entries()

    def test_service_account_is_fine(self):
        cfg = {**_config()}
        cfg["cloud_config"]["kubernetes"]["remote_identity"] = "SERVICE_ACCOUNT"
        assert _env(cfg)._kube_config_entries()

    def test_no_kube_configs_leaves_the_instance_untouched(self):
        env = _env(_config(kube=False), secrets={})
        assert env._kube_file is None and env._kube_request_kubeconfig(True) is None

    def test_strict_checks_the_server_first(self, monkeypatch):
        monkeypatch.setattr(sp, "_ensure_skypilot_api_running", lambda: None)

        def refuse(env_name):
            raise ValueError("server drops it")

        monkeypatch.setattr(sk, "check_server_forwards_kubeconfig", refuse)
        env = _env()
        with pytest.raises(ValueError, match="server drops it"):
            env._kube_request_kubeconfig(True)
        assert env._kube_file is None


# --------------------------------------------------------------------------- #
# The API server precondition
# --------------------------------------------------------------------------- #


class TestServerPrecondition:
    def _response(self, ok=True, forwarded=True, reason=None):
        r = MagicMock(ok=ok)
        r.json.return_value = {"forwarded": forwarded}
        if reason:
            r.json.return_value["reason"] = reason
        return r

    def test_remote_server_refused(self, monkeypatch):
        from sky.server import common

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: False)
        with pytest.raises(ValueError, match="local SkyPilot API server"):
            sk.check_server_forwards_kubeconfig("e")

    @pytest.mark.parametrize(
        "response,ok",
        [((True, True), True), ((True, False), False), ((False, True), False)],
    )
    def test_endpoint_decides(self, monkeypatch, response, ok):
        from sky.server import common

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        monkeypatch.setattr(
            common,
            "make_authenticated_request",
            lambda *a, **k: self._response(*response),
        )
        if ok:
            sk.check_server_forwards_kubeconfig("e")
        else:
            with pytest.raises(ValueError, match="can't apply"):
                sk.check_server_forwards_kubeconfig("e")

    def test_servers_reason_is_reported(self, monkeypatch):
        from sky.server import common

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        monkeypatch.setattr(
            common,
            "make_authenticated_request",
            lambda *a, **k: self._response(True, False, "patches failed (boom)"),
        )
        with pytest.raises(ValueError, match=r"patches failed \(boom\)"):
            sk.check_server_forwards_kubeconfig("e")

    @pytest.mark.parametrize(
        "response,reason",
        [
            ((True, False), "the plugin gave no reason"),  # an older gbserver's
            ((False, True), "no answer from gbserver's plugin"),
        ],
    )
    def test_no_answer_is_told_from_no_reason(self, monkeypatch, response, reason):
        from sky.server import common

        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        monkeypatch.setattr(
            common,
            "make_authenticated_request",
            lambda *a, **k: self._response(*response),
        )
        with pytest.raises(ValueError, match=reason):
            sk.check_server_forwards_kubeconfig("e")

    @pytest.mark.parametrize(
        "flag,forwarded", [("0", True), ("1", False), (None, False)]
    )
    def test_endpoint_reports_the_servers_flag(self, monkeypatch, flag, forwarded):
        from sky.skylet import constants

        if flag is None:
            monkeypatch.delenv(
                constants.ENV_VAR_ENFORCE_MOUNT_CONTAINMENT, raising=False
            )
        else:
            monkeypatch.setenv(constants.ENV_VAR_ENFORCE_MOUNT_CONTAINMENT, flag)
        from gbserver.utils import sky_patches

        got = sky_patches.kubeconfig_forwarding_endpoint()
        assert got["forwarded"] is forwarded
        assert ("reason" in got) is not forwarded
        if not forwarded:
            assert constants.ENV_VAR_ENFORCE_MOUNT_CONTAINMENT in got["reason"]

    def test_plugin_serves_the_endpoint(self):
        from gbserver.utils import sky_patches

        app = MagicMock()
        with patch.object(sky_patches, "apply"):
            sky_patches.SkyPatchesPlugin().install(MagicMock(app=app))
        app.add_api_route.assert_called_once_with(
            sky_patches.KUBECONFIG_FORWARDING_ROUTE,
            sky_patches.kubeconfig_forwarding_endpoint,
            methods=["GET"],
        )

    def test_plugin_does_not_import_the_environment_package(self):
        """The API server must not load gbserver's environments (or its client patch)."""
        import subprocess
        import sys

        code = (
            "import sys; from gbserver.utils import sky_patches; "
            "print('gbserver.environment' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "False"

    def test_non_json_response_is_refused(self, monkeypatch):
        from sky.server import common

        r = MagicMock(ok=True)
        r.json.side_effect = ValueError("not json")
        monkeypatch.setattr(common, "is_api_server_local", lambda *a: True)
        monkeypatch.setattr(common, "make_authenticated_request", lambda *a, **k: r)
        with pytest.raises(ValueError, match="can't apply"):
            sk.check_server_forwards_kubeconfig("e")


# --------------------------------------------------------------------------- #
# The API server's Kubernetes client caches
# --------------------------------------------------------------------------- #

_SHARED_CACHE_SCRIPT = Path(__file__).with_name("kube_shared_cache_probe.py")


class TestServerClientCaches:
    """SkyPilot keys its Kubernetes client caches by context name only (#571)."""

    def _probe(self, mode):
        import json
        import subprocess
        import sys

        env = {k: v for k, v in os.environ.items() if k != "KUBECONFIG"}
        out = subprocess.run(
            [sys.executable, str(_SHARED_CACHE_SCRIPT), mode],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])

    def test_unpatched_server_shares_clients_across_kubeconfigs(self):
        """Documents SkyPilot's behaviour: if this stops leaking, drop the patch."""
        got = self._probe("unpatched")
        assert len(set(got["sequential"])) == 1, got

    def test_patched_server_keys_every_kind_of_cache(self):
        """Zero-argument and per-context caches, and per-request clearing."""
        got = self._probe("paths")
        assert got["current"] == ["ctx-a", "ctx-b"], got
        assert got["namespace"] == ["X-a", "X-b"], got
        assert got["after_clear"] == [0, 0], got

    def test_sync_refresh_keeps_keyed_clients_until_the_kubeconfig_changes(self):
        """The keyed caches keep SkyPilot's ``keep_if``."""
        got = self._probe("sync")
        assert got == {"kept": 1, "after_change": 0}, got

    def test_patched_server_keeps_each_kubeconfigs_client(self):
        """The main-process path (/validate, /logs): per-request env, shared threads."""
        got = self._probe("patched")
        expected = ["https://10.0.0.1:6443", "https://10.0.0.2:6443"]
        assert got["sequential"] == expected and got["concurrent"] == expected

    def test_every_kube_request_cache_is_rebound(self):
        """Guard: after apply(), no binding reaches an unkeyed Kubernetes cache.

        New request-scoped caches in a Kubernetes module are re-keyed
        automatically; one the patch can't rebind fails at server start.
        """
        got = self._probe("guard")
        assert got["count"] >= 19 and got["unkeyed"] == [], got
        assert got["patch_error"] is None and got["upload_refused"] is True, got

    def test_refresh_interval_env_var_refused(self, monkeypatch):
        """SkyPilot's refresh rebuilds clients from os.environ at refresh time."""
        monkeypatch.setenv("SKYPILOT_KUBECONFIG_REFRESH_INTERVAL_SECONDS", "60")
        with pytest.raises(ValueError, match="REFRESH_INTERVAL"):
            _env()._kube_config_entries()

    def test_unbindable_cache_fails_loudly(self):
        import functools

        from gbserver.utils import sky_patches

        orphan = functools.lru_cache()(lambda: 1)
        orphan.__module__, orphan.__qualname__ = __name__, "no_such_binding_xyz"
        globals()["no_such_binding_xyz"] = lambda: 2  # bound to something else
        try:
            with pytest.raises(RuntimeError, match="can't rebind"):
                sky_patches._rebind(orphan, lambda: 3)
        finally:
            del globals()["no_such_binding_xyz"]

    def test_patch_failure_refuses_only_kube_configs(self, monkeypatch):
        """A failed rebind must not stop the API server for every build."""
        from sky.skylet import constants

        from gbserver.utils import sky_patches

        def fail():
            raise RuntimeError("can't rebind x")

        monkeypatch.setattr(sky_patches, "_KUBE_PATCH_ERROR", None)
        monkeypatch.setattr(
            sky_patches, "_refuse_instance_credential_upload", lambda: None
        )
        monkeypatch.setattr(sky_patches, "_patch_kube_caches_by_kubeconfig", fail)
        monkeypatch.setenv(constants.ENV_VAR_ENFORCE_MOUNT_CONTAINMENT, "0")
        sky_patches._patch_for_kube_configs()  # doesn't raise
        got = sky_patches.kubeconfig_forwarding_endpoint()
        assert got["forwarded"] is False and "can't rebind x" in got["reason"]

    def test_keyed_cache_accepts_a_kubeconfig_keyword(self):
        import functools

        from gbserver.utils import sky_patches

        cached = functools.lru_cache()(lambda kubeconfig=None: kubeconfig)
        assert sky_patches._kubeconfig_keyed(cached)(kubeconfig="k") == "k"


class TestCredentialUpload:
    """The server plugin never uploads a kubeconfig holding an instance's file."""

    @pytest.fixture
    def guarded(self, monkeypatch):
        from sky.clouds import kubernetes as kube_cloud

        from gbserver.utils import sky_patches

        monkeypatch.setattr(
            kube_cloud.Kubernetes,
            "get_credential_file_mounts",
            lambda self: {"~/.kube/config": "merged"},
        )
        sky_patches._refuse_instance_credential_upload()
        return kube_cloud.Kubernetes

    def test_instance_file_is_never_uploaded(self, guarded, monkeypatch):
        from sky import exceptions

        path = sk.instance_kubeconfig_path("abc")
        monkeypatch.setenv("KUBECONFIG", sk.request_kubeconfig(path))
        with pytest.raises(exceptions.InvalidCloudConfigs, match="never uploaded"):
            guarded.get_credential_file_mounts(None)

    def test_other_kubeconfigs_upload_as_before(self, guarded, tmp_path, monkeypatch):
        monkeypatch.setenv("KUBECONFIG", str(tmp_path / "user-kubeconfig"))
        assert guarded.get_credential_file_mounts(None) == {"~/.kube/config": "merged"}

    def test_refusal_is_not_retried_as_a_capacity_error(self, guarded, monkeypatch):
        """SkyPilot's failover re-raises the refusal as ResourcesUnavailableError
        with the reason under "Provision failures"; gbserver must not retry it."""
        import textwrap

        from sky import exceptions

        from gbserver.utils import sky_patches

        monkeypatch.setenv(
            "KUBECONFIG", sk.request_kubeconfig(sk.instance_kubeconfig_path("abc"))
        )
        with pytest.raises(exceptions.InvalidCloudConfigs) as refused:
            guarded.get_credential_file_mounts(None)
        message = str(refused.value)
        assert message.startswith(sky_patches.KUBE_CREDENTIAL_UPLOAD_REFUSED)
        assert "\n" not in message  # kept whole by the failover's indented block
        assert sky_patches.KUBE_CREDENTIAL_UPLOAD_REFUSED.lower() in (
            sp._NON_TRANSIENT_PROVISION_SUBSTRINGS
        )
        # As cloud_vm_ray_backend's failover reports it, then ends it.
        per_cloud = exceptions.ResourcesUnavailableError(
            "Failed to provision on cloud Kubernetes due to invalid cloud "
            f"config: InvalidCloudConfigs: {message}"
        )
        final = exceptions.ResourcesUnavailableError(
            "Failed to provision all possible launchable resources.\n"
            "Provision failures (tried 1 infra):\n"
            f"\u2717 Kubernetes (kind-skypilot) \u2014 1x cpus=1\n"
            + textwrap.indent(str(per_cloud), "  "),
            failover_history=[per_cloud],
        )
        assert not sp._is_transient_provision_error(final, "kubernetes")
        # Control: the same shape without the refusal is retried.
        capacity = exceptions.ResourcesUnavailableError("Insufficient cpu")
        assert sp._is_transient_provision_error(capacity, "kubernetes")

    def test_server_and_client_agree_on_the_directory(self):
        from gbserver.utils import sky_patches

        assert sky_patches.GBSERVER_KUBE_DIR == sk.KUBE_DIR
        assert sky_patches.carries_instance_kubeconfig(sk.unresolvable_kubeconfig())
        assert not sky_patches.carries_instance_kubeconfig(None)


# --------------------------------------------------------------------------- #
# Managed jobs and wiring
# --------------------------------------------------------------------------- #


def test_managed_jobs_refuse_kube_configs():
    from gbserver.environment.skypilot_managed import Skypilot_managed

    with pytest.raises(ValueError, match="not supported for Skypilot_managed"):
        Skypilot_managed(
            event_q=asyncio.Queue(),
            environment_config=EnvironmentConfig(
                name="m", type="Skypilot_managed", config=_config()
            ),
            secrets={"kc": _kubeconfig()},
        )


def test_every_request_path_is_scoped():
    """Each Skypilot method that can reach a SkyPilot request must be scoped.

    Builds the module's call graph: functions that send a request directly
    (sky.<verb>), the log stream (sky.tail_logs in another module), and
    everything that reaches them. Every such method with no scoped caller
    must itself carry @_kube_scoped, so its requests carry the instance's
    KUBECONFIG. A new request path that forgets it fails here.
    """
    verbs = {
        "launch", "down", "status", "job_status", "tail_logs", "download_logs",
        "cancel", "exec", "stop", "queue", "api_cancel", "start", "autostop",
    }  # fmt: skip
    tree = ast.parse(Path(sp.__file__).read_text())
    funcs, scoped = {}, set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
        if isinstance(node, ast.ClassDef) and node.name == "Skypilot":
            for n in node.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    funcs["self." + n.name] = n
                    if any("_kube_scoped" in ast.unparse(d) for d in n.decorator_list):
                        scoped.add("self." + n.name)

    def sends(node):
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute):
                parts = ast.unparse(n).split(".")
                if parts[0] == "sky" and parts[-1] in verbs and len(parts) <= 3:
                    return True
        return False

    def callees(node):
        out = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute) and ast.unparse(n.value) == "self":
                out.add("self." + n.attr)
            if isinstance(n, ast.Name):
                out.add(n.id)
        return out & set(funcs)

    graph = {k: callees(v) for k, v in funcs.items()}
    senders = {k for k, v in funcs.items() if sends(v)} | {
        "self._start_log_stream_task"
    }
    assert senders >= {"_launch_with_cloud_config", "self._teardown"}  # sanity
    reach, changed = set(senders), True
    while changed:
        changed = False
        for k, cs in graph.items():
            if k not in reach and cs & reach:
                reach.add(k)
                changed = True
    # A function is covered when it is scoped, or it has callers and every
    # caller that reaches a request is covered. Iterate to a fixed point.
    callers = {
        k: {c for c, cs in graph.items() if k in cs and c in reach} for k in reach
    }
    covered = set(scoped & reach)
    changed = True
    while changed:
        changed = False
        for k in reach - covered:
            if callers[k] and callers[k] <= covered:
                covered.add(k)
                changed = True
    # retry_workload is called by the RetryHandler, whose task the scoped
    # monitor_skypilot_monitor starts (Environment._with_retry_handler), so it
    # runs in the monitor's scope.
    monitor_src = ast.unparse(funcs["self.monitor_skypilot_monitor"])
    assert "_with_retry_handler" in monitor_src
    covered.add("self.retry_workload")
    assert reach <= covered, sorted(reach - covered)
    # The entry points gbserver's dispatch calls by name are scoped, strict for
    # setup and launch.
    for name, strict in {
        "setup_skypilot": True,
        "launch_skypilot": True,
        "monitor_skypilot_monitor": False,
        "cleanup_skypilot": False,
        "teardown_skypilot": False,
        "launch_skypilot_teardown": False,
    }.items():
        assert getattr(sp.Skypilot, name).__kube_scoped__ is strict, name
    # retry_workload runs inside the monitor's scope and calls the scoped
    # cleanup/launch; scoping it again would hide its own errors.
    assert not hasattr(sp.Skypilot.retry_workload, "__kube_scoped__")

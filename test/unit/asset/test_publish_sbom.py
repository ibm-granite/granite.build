# SPDX-License-Identifier: Apache-2.0

"""steps/scripts/publish-sbom.sh: attach a pushed image's SPDX SBOM to its digest.

The publish targets run it right after their push (#948). It resolves the ref to the
digest the registry serves (oras), scans the local image's saved tar (syft), keeps a
copy under SBOM_DIR and attaches the SBOM to `<repository>@<digest>` (oras). Nothing
may be attached unless every earlier step succeeded, and a registry password must only
ever reach oras on stdin.

Runs the real script with a fake `podman` first on PATH that records every call and
plays the syft and oras containers (told apart by their image names, matched on
"oras" / "syft").
"""

import json
import os
import pathlib
import shutil
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "steps" / "scripts" / "publish-sbom.sh"
REF = "quay.io/org/steps/train/foo/skypilot:v1"
REPO = "quay.io/org/steps/train/foo/skypilot"
DIGEST = "sha256:" + "ab" * 32
CONFIG = "sha256:" + "cd" * 32
PASSWORD = "s3cr3t-robot-token"

# Records each call's argv as a line (and the stdin of `run -i`). For the oras image
# it answers `resolve` with $FAKE_DIGEST and `attach` with $FAKE_ATTACH_RC, and copies
# the auth file it was given to $FAKE_LOG/auth.json; `manifest fetch` prints a manifest
# whose config digest is $FAKE_CONFIG. For the syft image it prints $FAKE_SYFT_OUT (an
# SPDX stub by default) and exits $FAKE_SYFT_RC. `image inspect` prints the local image
# ID $FAKE_LOCAL_ID (podman style, no sha256: prefix; by default the pushed config) or,
# with $FAKE_LOCAL_RC non-zero, fails; `save -o <tar>` writes the tar. `image inspect
# <repo>@<digest>` finds it once pulled (or with $FAKE_DIGEST_LOCAL=1), as image ID
# $FAKE_PULLED_ID; `rmi` exits $FAKE_RMI_RC. `manifest fetch` of <repo>@$FAKE_CHILD
# (an index's image) prints the manifest with config $FAKE_CONFIG.
_FAKE_PODMAN = """#!/bin/sh
echo "$*" >> "$FAKE_LOG/podman.calls"
case "$*" in *" -i "*) cat >> "$FAKE_LOG/podman.stdin"; echo >> "$FAKE_LOG/podman.stdin" ;; esac
prev=""
for a in "$@"; do
  if [ "$prev" = -v ]; then
    case "$a" in
      *:/work:*) w="${a%:/work:*}"; [ -f "$w/auth/config.json" ] && cp "$w/auth/config.json" "$FAKE_LOG/auth.json" ;;
    esac
  fi
  prev="$a"
done
case "$1" in
  image)
    case "$*" in *@sha256:*)
      [ "${FAKE_DIGEST_LOCAL:-0}" = 1 ] || [ -f "$FAKE_LOG/pulled" ] || exit 1
      echo "${FAKE_PULLED_ID-efefefefefefefefefefefefefefefefefefefefefefefefefefefefefefefef}"; exit 0 ;;
    esac
    [ "${FAKE_LOCAL_RC:-0}" = 0 ] || exit "$FAKE_LOCAL_RC"
    echo "${FAKE_LOCAL_ID-cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd}"; exit 0 ;;
  pull) : > "$FAKE_LOG/pulled"; exit 0 ;;
  rmi) exit "${FAKE_RMI_RC:-0}" ;;
  save) : > "$3"; exit 0 ;;
esac
case "$*" in
  *oras*" resolve "*)
    [ "${FAKE_RESOLVE_RC:-0}" = 0 ] || exit "$FAKE_RESOLVE_RC"
    echo "${FAKE_DIGEST-sha256:abababababababababababababababababababababababababababababababab}" ;;
  *oras*" attach "*) exit "${FAKE_ATTACH_RC:-0}" ;;
  *oras*" discover "*)
    [ "${FAKE_DISCOVER_RC:-0}" = 0 ] || exit "$FAKE_DISCOVER_RC"
    printf '{"referrers": [%s]}' "${FAKE_REFERRERS:-}" ;;
  *oras*" manifest fetch "*"@${FAKE_CHILD:-none}")
    printf '{"config": {"digest": "%s"}}' "${FAKE_CONFIG-sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd}" ;;
  *oras*" manifest fetch "*)
    [ "${FAKE_MANIFEST_RC:-0}" = 0 ] || { echo "manifest unreachable" >&2; exit "$FAKE_MANIFEST_RC"; }
    [ -n "${FAKE_MANIFEST_JSON:-}" ] && { printf '%s' "$FAKE_MANIFEST_JSON"; exit 0; }
    printf '{"config": {"digest": "%s"}}' "${FAKE_CONFIG-sha256:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd}" ;;
  *syft*)
    if [ -n "${FAKE_SYFT_OUT+x}" ]; then printf '%s' "$FAKE_SYFT_OUT"
    else printf '%s' '{"spdxVersion": "SPDX-2.3", "packages": []}'; fi
    exit "${FAKE_SYFT_RC:-0}" ;;
esac
"""


@pytest.fixture
def env(tmp_path: pathlib.Path) -> dict:
    """An environment with the fake podman first on PATH and a private HOME."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    podman = bin_dir / "podman"
    podman.write_text(_FAKE_PODMAN)
    podman.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    keep = ("LANG", "LC_ALL", "TMPDIR")
    base = {k: v for k, v in os.environ.items() if k in keep}
    base.update(
        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        HOME=str(home),
        XDG_RUNTIME_DIR=str(tmp_path / "run"),
        FAKE_LOG=str(bin_dir),
        DOCKER="podman",
        SYFT_IMAGE="syft-img",
        ORAS_IMAGE="oras-img",
        SCAN_CACHE=str(tmp_path / "cache"),
    )
    return base


def _run(env: dict, ref: str = REF, **extra: str) -> subprocess.CompletedProcess:
    """Run publish-sbom.sh on <ref> with <env> plus the <extra> variables; never raises."""
    return subprocess.run(
        ["sh", str(SCRIPT), ref],
        env={**env, **extra},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _calls(env: dict) -> list[str]:
    """Every fake podman call so far, one argv string each, in order."""
    log = pathlib.Path(env["FAKE_LOG"]) / "podman.calls"
    return log.read_text().splitlines() if log.exists() else []


def _saved(env: dict) -> str:
    """The ref of the one `save` call: the image that was scanned."""
    (save,) = [c for c in _calls(env) if c.startswith("save ")]
    return save.rsplit(" ", 1)[1]


def _oras(env: dict, sub: str) -> list[str]:
    """The oras container calls whose subcommand starts with <sub>."""
    return [c for c in _calls(env) if f" oras-img {sub} " in c]


def _syft(env: dict) -> list[str]:
    """The syft container calls."""
    return [c for c in _calls(env) if " syft-img " in c]


def _copy(env: dict, name: str = "v1") -> pathlib.Path:
    """Where the local SBOM copy of REPO:<name> goes."""
    return (
        pathlib.Path(env["SCAN_CACHE"])
        / "sbom"
        / "quay.io_org_steps_train_foo_skypilot"
        / f"{name}.spdx.json"
    )


class TestPublish:
    def test_resolves_scans_keeps_a_copy_then_attaches_to_the_digest(self, env):
        proc = _run(env)
        assert proc.returncode == 0, proc.stderr
        kinds = []
        for c in _calls(env):
            if " oras-img resolve " in c:
                kinds.append("resolve")
            elif " oras-img manifest fetch " in c:
                kinds.append("manifest")
            elif c.startswith("image inspect"):
                kinds.append("inspect")
            elif c.startswith("save "):
                kinds.append("save")
            elif " syft-img " in c:
                kinds.append("syft")
            elif " oras-img attach " in c:
                kinds.append("attach")
        assert kinds == ["resolve", "manifest", "inspect", "save", "syft", "attach"]
        (discover,) = _oras(env, "discover")
        assert (
            "--artifact-type application/spdx+json --format json --depth 1" in discover
        )
        assert discover.endswith(f"{REPO}@{DIGEST}")
        assert not [c for c in _calls(env) if c.startswith("pull ")]
        assert _oras(env, "manifest")[0].endswith(f"fetch {REPO}@{DIGEST}")
        assert _oras(env, "resolve")[0].endswith(f"resolve {REF}")
        (attach,) = _oras(env, "attach")
        assert "--artifact-type application/spdx+json" in attach
        assert attach.endswith(f"{REPO}@{DIGEST} sbom.spdx.json:application/spdx+json")
        (syft,) = _syft(env)
        assert "scan docker-archive:/scan/image.tar -o spdx-json" in syft
        assert f"--source-name {REPO} --source-version v1" in syft
        assert "SYFT_CHECK_FOR_APP_UPDATE=false" in syft
        assert syft.startswith("run --rm --network=none ")
        assert json.loads(_copy(env).read_text())["spdxVersion"] == "SPDX-2.3"
        assert f"{REPO}@{DIGEST}" in proc.stdout

    def test_the_work_dir_is_removed(self, env):
        assert _run(env).returncode == 0
        assert not list(pathlib.Path(env["SCAN_CACHE"]).glob("sbom-work.*"))

    def test_the_script_pins_are_the_default(self, env):
        del env["SYFT_IMAGE"], env["ORAS_IMAGE"]
        _run(env)
        calls = "\n".join(_calls(env))
        assert "ghcr.io/anchore/syft:v1.57.2@sha256:" in calls
        assert "ghcr.io/oras-project/oras:v1.4.0@sha256:" in calls

    def test_an_image_not_local_is_pulled_by_digest(self, env):
        proc = _run(env, FAKE_LOCAL_RC="1")
        assert proc.returncode == 0, proc.stderr
        assert f"pull --platform linux/amd64 {REPO}@{DIGEST}" in _calls(env)
        assert _saved(env) == f"{REPO}@{DIGEST}"

    def test_a_local_image_rebuilt_since_the_push_is_not_scanned(self, env):
        # A step pins IMAGE_VERSION: after a Dockerfile edit and `make image`, the
        # local tag is a different image than the one the digest names.
        proc = _run(env, FAKE_LOCAL_ID="ef" * 32)
        assert proc.returncode == 0, proc.stderr
        assert f"pull --platform linux/amd64 {REPO}@{DIGEST}" in _calls(env)
        assert _saved(env) == f"{REPO}@{DIGEST}"
        assert "not the pushed image" in proc.stdout

    def test_a_containerd_store_id_is_the_pushed_digest(self, env):
        # docker's containerd image store reports the manifest digest as the ID.
        proc = _run(env, FAKE_LOCAL_ID=DIGEST, FAKE_CONFIG="")
        assert proc.returncode == 0, proc.stderr
        assert _saved(env) == REF
        assert not [c for c in _calls(env) if c.startswith("pull ")]

    def test_an_empty_local_id_never_matches(self, env):
        proc = _run(env, FAKE_LOCAL_ID="", FAKE_CONFIG="")
        assert proc.returncode == 0, proc.stderr
        assert _saved(env) == f"{REPO}@{DIGEST}"

    def test_a_docker_style_local_id_is_compared_too(self, env):
        proc = _run(env, FAKE_LOCAL_ID=CONFIG)
        assert proc.returncode == 0, proc.stderr
        assert _saved(env) == REF

    @pytest.mark.parametrize("config", ["", "not-json"])
    def test_an_unreadable_manifest_falls_back_to_the_pushed_digest(self, env, config):
        proc = _run(env, FAKE_CONFIG=config)
        assert proc.returncode == 0, proc.stderr
        assert _saved(env) == f"{REPO}@{DIGEST}"

    def test_oras_flags_follow_the_whole_subcommand(self, env):
        proc = _run(env, ORAS_FLAGS="--plain-http")
        assert proc.returncode == 0, proc.stderr
        assert " oras-img manifest fetch --plain-http " in _oras(env, "manifest")[0]
        assert " oras-img resolve --plain-http " in _oras(env, "resolve")[0]
        assert " oras-img attach --plain-http " in _oras(env, "attach")[0]
        assert _saved(env) == REF

    def test_a_cache_path_with_spaces_works(self, env, tmp_path):
        env["SCAN_CACHE"] = str(tmp_path / "a cache dir")
        proc = _run(env)
        assert proc.returncode == 0, proc.stderr
        (attach,) = _oras(env, "attach")
        assert f"-v {tmp_path}/a cache dir/sbom-work." in attach

    def test_a_port_in_the_host_is_not_a_tag(self, env):
        proc = _run(env, ref="localhost:5000/org/img:t1")
        assert proc.returncode == 0, proc.stderr
        (attach,) = _oras(env, "attach")
        assert f" localhost:5000/org/img@{DIGEST} " in attach
        assert "--source-name localhost:5000/org/img --source-version t1" in (
            _syft(env)[0]
        )

    def test_a_digest_ref_is_not_resolved(self, env):
        proc = _run(env, ref=f"{REPO}@{DIGEST}")
        assert proc.returncode == 0, proc.stderr
        assert _oras(env, "resolve") == []
        assert f" {REPO}@{DIGEST} " in _oras(env, "attach")[0]
        assert _copy(env, "ab" * 32).exists()

    def test_a_ref_without_tag_or_digest_is_refused(self, env):
        proc = _run(env, ref="quay.io/org/img")
        assert proc.returncode != 0
        assert _calls(env) == []


class TestNothingAttachedOnFailure:
    @pytest.mark.parametrize(
        "extra",
        [
            {"FAKE_RESOLVE_RC": "1"},
            {"FAKE_DIGEST": ""},
            {"FAKE_DIGEST": "sha256:short"},
            {"FAKE_SYFT_RC": "1"},
            {"FAKE_SYFT_OUT": "not an sbom"},
        ],
        ids=["resolve-fails", "no-digest", "bad-digest", "syft-fails", "no-spdx"],
    )
    def test_fails_without_attaching(self, env, extra):
        proc = _run(env, **extra)
        assert proc.returncode != 0
        assert _oras(env, "attach") == []
        assert "[sbom] ERROR" in proc.stderr

    def test_a_failed_scan_leaves_no_copy(self, env):
        _run(env, FAKE_SYFT_RC="1")
        assert not _copy(env).exists()

    def test_a_failed_attach_fails(self, env):
        proc = _run(env, FAKE_ATTACH_RC="1")
        assert proc.returncode != 0
        assert "could not attach" in proc.stderr


class TestCredentials:
    def test_the_password_goes_to_oras_on_stdin_only(self, env):
        proc = _run(env, REGISTRY_USER="robot", REGISTRY_PASSWORD=PASSWORD)
        assert proc.returncode == 0, proc.stderr
        # The subcommand stays whole ahead of the login flags, so the manifest is
        # read and the local image (it is the pushed one) is scanned, not pulled.
        assert _saved(env) == REF
        assert " oras-img manifest fetch -u robot --password-stdin " in (
            _oras(env, "manifest")[0] + " "
        )
        oras_calls = [
            c
            for sub in ("resolve", "discover", "manifest", "attach")
            for c in _oras(env, sub)
        ]
        assert len(oras_calls) == 4
        for c in oras_calls:
            assert " -i " in c and "-u robot --password-stdin" in c
        assert PASSWORD not in "\n".join(_calls(env))
        assert PASSWORD not in proc.stdout + proc.stderr
        stdin = (pathlib.Path(env["FAKE_LOG"]) / "podman.stdin").read_text()
        # resolve, discover, manifest fetch, attach: each one gets it on stdin.
        assert stdin.splitlines() == [PASSWORD] * 4

    def test_a_podman_login_is_passed_as_a_filtered_copy(self, env):
        auth = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        auth.parent.mkdir(parents=True)
        auth.write_text(
            json.dumps(
                {
                    "auths": {"quay.io": {"auth": "dTpw"}, "ghcr.io": {}},
                    "credsStore": "desktop",
                    "credHelpers": {"gcr.io": "gcloud"},
                }
            )
        )
        proc = _run(env)
        assert proc.returncode == 0, proc.stderr
        for c in _oras(env, "resolve") + _oras(env, "attach"):
            assert "--registry-config /work/auth/config.json" in c
            assert str(auth.parent) not in c
        passed = json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())
        assert passed == {"auths": {"quay.io": {"auth": "dTpw"}}}

    def _podman_auth(self, env, auths: dict) -> None:
        auth = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        auth.parent.mkdir(parents=True, exist_ok=True)
        auth.write_text(json.dumps({"auths": auths}))

    def _passed(self, env) -> dict:
        return json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())

    def test_a_namespace_scoped_login_is_passed_under_the_host(self, env):
        # `podman login quay.io/org` (as steps/README.md suggests) stores a namespace
        # key; oras matches credentials by host only.
        self._podman_auth(env, {"quay.io/org": {"auth": "bnM="}})
        assert _run(env).returncode == 0
        assert _saved(env) == REF
        assert (
            " oras-img manifest fetch --registry-config " in _oras(env, "manifest")[0]
        )
        assert self._passed(env) == {"auths": {"quay.io": {"auth": "bnM="}}}

    def test_the_most_specific_entry_wins(self, env):
        self._podman_auth(
            env,
            {
                "quay.io": {"auth": "aG9zdA=="},
                "quay.io/org": {"auth": "bnM="},
                "quay.io/org/steps/train/foo/skypilot": {"auth": "cmVwbw=="},
                "quay.io/other": {"auth": "b3RoZXI="},
            },
        )
        assert _run(env).returncode == 0
        assert self._passed(env) == {"auths": {"quay.io": {"auth": "cmVwbw=="}}}

    def test_only_the_images_credential_is_passed(self, env):
        self._podman_auth(
            env,
            {
                "https://quay.io": {"auth": "aG9zdA=="},
                "ghcr.io": {"auth": "Z2g="},
                "quay.io.evil.example": {"auth": "ZXZpbA=="},
                "quay.io/org2": {"auth": "b3JnMg=="},
            },
        )
        assert _run(env).returncode == 0
        assert self._passed(env) == {"auths": {"quay.io": {"auth": "aG9zdA=="}}}

    def test_a_file_without_the_images_registry_is_skipped(self, env):
        self._podman_auth(env, {"ghcr.io": {"auth": "Z2g="}})
        assert _run(env).returncode == 0
        for c in _oras(env, "resolve") + _oras(env, "attach"):
            assert "--registry-config" not in c

    def test_registry_auth_file_wins(self, env, tmp_path):
        own = tmp_path / "own.json"
        own.write_text(json.dumps({"auths": {"quay.io": {"auth": "b3du"}}}))
        default = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        default.parent.mkdir(parents=True)
        default.write_text(json.dumps({"auths": {"quay.io": {"auth": "ZGVm"}}}))
        assert _run(env, REGISTRY_AUTH_FILE=str(own)).returncode == 0
        passed = json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())
        assert passed["auths"]["quay.io"]["auth"] == "b3du"

    def test_a_helper_only_file_is_skipped_for_the_next(self, env):
        auth = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        auth.parent.mkdir(parents=True)
        auth.write_text(json.dumps({"credsStore": "x"}))
        docker_cfg = pathlib.Path(env["HOME"]) / ".docker" / "config.json"
        docker_cfg.parent.mkdir(parents=True)
        docker_cfg.write_text(json.dumps({"auths": {"quay.io": {"auth": "ZGs="}}}))
        proc = _run(env)
        assert proc.returncode == 0, proc.stderr
        assert "--registry-config /work/auth/config.json" in _oras(env, "attach")[0]
        passed = json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())
        assert passed == {"auths": {"quay.io": {"auth": "ZGs="}}}

    def test_a_helper_only_login_is_anonymous(self, env):
        docker_cfg = pathlib.Path(env["HOME"]) / ".docker" / "config.json"
        docker_cfg.parent.mkdir(parents=True)
        docker_cfg.write_text(json.dumps({"auths": {"quay.io": {}}, "credsStore": "x"}))
        proc = _run(env, DOCKER="podman")
        assert proc.returncode == 0, proc.stderr
        for c in _oras(env, "resolve") + _oras(env, "attach"):
            assert "--registry-config" not in c and "--password-stdin" not in c

    def test_no_login_is_anonymous(self, env):
        assert _run(env).returncode == 0
        for c in _oras(env, "resolve") + _oras(env, "attach"):
            assert "--registry-config" not in c and "--password-stdin" not in c


def test_shellcheck_clean():
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck not installed")
    # SC2086: $DOCKER and the *_FLAGS are word-split on purpose.
    subprocess.run(["shellcheck", "-s", "sh", "-e", "SC2086", str(SCRIPT)], check=True)


class TestReviewFindings:
    """Cases from the independent review of the first version."""

    def test_a_multi_platform_index_is_refused(self, env):
        index = json.dumps(
            {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "digest": CONFIG,
                        "platform": {"os": "linux", "architecture": "amd64"},
                    },
                    {
                        "digest": DIGEST,
                        "platform": {"os": "linux", "architecture": "arm64"},
                    },
                ],
            }
        )
        proc = _run(env, FAKE_MANIFEST_JSON=index)
        assert proc.returncode != 0
        assert "multi-platform index" in proc.stderr
        assert _oras(env, "attach") == []
        assert not [c for c in _calls(env) if c.startswith(("save ", "pull "))]

    def test_an_unreadable_manifest_says_why_and_pulls(self, env):
        proc = _run(env, FAKE_MANIFEST_RC="1")
        assert proc.returncode == 0, proc.stderr
        assert "could not read the manifest" in proc.stderr
        assert "manifest unreachable" in proc.stderr
        assert _saved(env) == f"{REPO}@{DIGEST}"

    @pytest.mark.parametrize(
        "ref",
        [
            f"{REPO}@sha256:" + "AB" * 32,
            f"{REPO}@sha256:" + "../" + "a" * 61,
            f"{REPO}@sha256:" + "a" * 63,
        ],
        ids=["uppercase", "path", "short"],
    )
    def test_a_bad_pinned_digest_is_refused(self, env, ref):
        proc = _run(env, ref=ref)
        assert proc.returncode != 0
        assert _calls(env) == []

    @pytest.mark.parametrize(
        "content",
        ["[1, 2]", '{"auths": ["quay.io"]}', '{"auths": {"quay.io": "x"}}', "not json"],
        ids=["list", "auths-list", "entry-string", "garbage"],
    )
    def test_an_odd_auth_file_is_skipped_not_fatal(self, env, content):
        auth = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        auth.parent.mkdir(parents=True)
        auth.write_text(content)
        docker_cfg = pathlib.Path(env["HOME"]) / ".docker" / "config.json"
        docker_cfg.parent.mkdir(parents=True)
        docker_cfg.write_text(json.dumps({"auths": {"quay.io": {"auth": "ZGs="}}}))
        proc = _run(env)
        assert proc.returncode == 0, proc.stderr
        passed = json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())
        assert passed == {"auths": {"quay.io": {"auth": "ZGs="}}}

    def test_a_home_with_spaces_finds_its_auth_file(self, env, tmp_path):
        home = tmp_path / "my home"
        (home / ".config" / "containers").mkdir(parents=True)
        (home / ".config" / "containers" / "auth.json").write_text(
            json.dumps({"auths": {"quay.io": {"auth": "c3A="}}})
        )
        proc = _run(env, HOME=str(home), XDG_RUNTIME_DIR=str(tmp_path / "none"))
        assert proc.returncode == 0, proc.stderr
        assert "--registry-config /work/auth/config.json" in _oras(env, "attach")[0]

    def test_docker_reads_docker_config_before_podmans(self, env):
        podman = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        podman.parent.mkdir(parents=True)
        podman.write_text(json.dumps({"auths": {"quay.io": {"auth": "cG9k"}}}))
        cfg = pathlib.Path(env["HOME"]) / "dcfg"
        cfg.mkdir()
        (cfg / "config.json").write_text(
            json.dumps({"auths": {"quay.io": {"auth": "ZG9j"}}})
        )
        docker = pathlib.Path(env["FAKE_LOG"]) / "docker"
        docker.write_text((pathlib.Path(env["FAKE_LOG"]) / "podman").read_text())
        docker.chmod(0o755)
        proc = _run(env, DOCKER="docker", DOCKER_CONFIG=str(cfg))
        assert proc.returncode == 0, proc.stderr
        passed = json.loads((pathlib.Path(env["FAKE_LOG"]) / "auth.json").read_text())
        assert passed == {"auths": {"quay.io": {"auth": "ZG9j"}}}

    @pytest.mark.parametrize(
        "extra",
        [{"FAKE_SYFT_RC": "1"}, {"FAKE_ATTACH_RC": "1"}],
        ids=["syft-fails", "attach-fails"],
    )
    def test_a_failure_leaves_no_work_dir_or_auth_copy(self, env, extra):
        auth = pathlib.Path(env["XDG_RUNTIME_DIR"]) / "containers" / "auth.json"
        auth.parent.mkdir(parents=True)
        auth.write_text(json.dumps({"auths": {"quay.io": {"auth": "eA=="}}}))
        assert _run(env, **extra).returncode != 0
        assert not list(pathlib.Path(env["SCAN_CACHE"]).glob("sbom-work.*"))


class TestIdempotentRetry:
    """A digest that already has an SPDX SBOM gets no second one (/code-review)."""

    def test_an_existing_sbom_is_left_alone(self, env):
        sbom = '{"digest": "sha256:%s", "artifactType": "application/spdx+json"}' % (
            "12" * 32
        )
        proc = _run(env, FAKE_REFERRERS=sbom)
        assert proc.returncode == 0, proc.stderr
        assert "already has an SBOM attached" in proc.stdout
        assert _oras(env, "attach") == [] and _syft(env) == []
        assert not [c for c in _calls(env) if c.startswith(("save ", "pull "))]

    def test_other_referrer_types_do_not_count(self, env):
        sig = (
            '{"digest": "sha256:%s", "artifactType": "application/vnd.dev.cosign"}'
            % ("34" * 32)
        )
        proc = _run(env, FAKE_REFERRERS=sig)
        assert proc.returncode == 0, proc.stderr
        assert len(_oras(env, "attach")) == 1

    def test_a_failed_check_attaches_nothing(self, env):
        proc = _run(env, FAKE_DISCOVER_RC="1")
        assert proc.returncode != 0
        assert "could not list the SBOMs already attached" in proc.stderr
        assert _oras(env, "attach") == []

    def test_the_fallback_pull_names_the_platform(self, env):
        proc = _run(env, FAKE_LOCAL_RC="1", PLATFORM="linux/arm64")
        assert proc.returncode == 0, proc.stderr
        assert f"pull --platform linux/arm64 {REPO}@{DIGEST}" in _calls(env)

    def test_the_platform_defaults_to_linux_amd64(self, env):
        assert _run(env, FAKE_LOCAL_RC="1").returncode == 0
        assert f"pull --platform linux/amd64 {REPO}@{DIGEST}" in _calls(env)


CHILD = "sha256:" + "a1" * 32
ATTESTATION = "sha256:" + "a2" * 32


def _index(*images: dict, attestations: int = 1) -> str:
    """An OCI index of <images> plus <attestations> docker provenance manifests."""
    att = {
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "digest": ATTESTATION,
        "annotations": {
            "vnd.docker.reference.digest": CHILD,
            "vnd.docker.reference.type": "attestation-manifest",
        },
        "platform": {"architecture": "unknown", "os": "unknown"},
    }
    return json.dumps(
        {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": list(images) + [att] * attestations,
        }
    )


AMD64 = {"digest": CHILD, "platform": {"os": "linux", "architecture": "amd64"}}


class TestProvenanceIndex:
    """docker build on Docker's containerd image store pushes an index of the image and
    its provenance attestation (PR #949 review): that is one image, not multi-platform.
    """

    def test_an_image_with_attestations_gets_its_sbom(self, env):
        # The containerd store's local ID is the index digest: the local image is used.
        proc = _run(
            env,
            FAKE_MANIFEST_JSON=_index(AMD64),
            FAKE_CHILD=CHILD,
            FAKE_LOCAL_ID=DIGEST,
        )
        assert proc.returncode == 0, proc.stderr
        assert "index of one linux/amd64 image" in proc.stdout
        assert _saved(env) == REF
        (attach,) = _oras(env, "attach")
        assert f" {REPO}@{DIGEST} " in attach  # the index digest: what the tag names

    def test_the_images_config_is_compared_with_the_local_one(self, env):
        # podman pulling that index: its local ID is the image's config digest.
        proc = _run(env, FAKE_MANIFEST_JSON=_index(AMD64), FAKE_CHILD=CHILD)
        assert proc.returncode == 0, proc.stderr
        assert any(c.endswith(f" {REPO}@{CHILD}") for c in _oras(env, "manifest"))
        assert _saved(env) == REF

    def test_an_image_of_another_platform_is_refused(self, env):
        arm = {"digest": CHILD, "platform": {"os": "linux", "architecture": "arm64"}}
        proc = _run(env, FAKE_MANIFEST_JSON=_index(arm), FAKE_CHILD=CHILD)
        assert proc.returncode != 0
        assert "holds a linux/arm64 image, not linux/amd64" in proc.stderr
        assert _oras(env, "attach") == []

    def test_two_images_and_attestations_are_still_multi_platform(self, env):
        arm = {"digest": CONFIG, "platform": {"os": "linux", "architecture": "arm64"}}
        proc = _run(env, FAKE_MANIFEST_JSON=_index(AMD64, arm, attestations=2))
        assert proc.returncode != 0
        assert "multi-platform index" in proc.stderr
        assert _oras(env, "attach") == []

    def test_an_index_of_only_attestations_is_refused(self, env):
        proc = _run(env, FAKE_MANIFEST_JSON=_index())
        assert proc.returncode != 0
        assert "multi-platform index" in proc.stderr


class TestPulledImageRemoved:
    """The image the script pulls is removed after the save (PR #949 review), but never
    one that was already in local storage."""

    def _rmi(self, env) -> list[str]:
        """The `rmi` calls."""
        return [c for c in _calls(env) if c.startswith("rmi ")]

    def test_a_pulled_image_is_removed_after_the_save(self, env):
        proc = _run(env, FAKE_LOCAL_RC="1")
        assert proc.returncode == 0, proc.stderr
        assert self._rmi(env) == [f"rmi {REPO}@{DIGEST}"]
        calls = _calls(env)
        save = next(i for i, c in enumerate(calls) if c.startswith("save "))
        assert calls.index(f"rmi {REPO}@{DIGEST}") > save
        assert "removed the pulled" in proc.stdout

    def test_an_image_the_digest_named_before_the_pull_stays(self, env):
        # docker records <repo>@<digest> on push: that is the user's image.
        proc = _run(env, FAKE_LOCAL_ID="ef" * 32, FAKE_DIGEST_LOCAL="1")
        assert proc.returncode == 0, proc.stderr
        assert _saved(env) == f"{REPO}@{DIGEST}"
        assert self._rmi(env) == []

    def test_the_image_the_local_tag_names_stays(self, env):
        # The manifest could not be read, so the local image (the pushed one after all)
        # was not recognised: `docker rmi <repo>@<digest>` would delete it, tag and all.
        proc = _run(env, FAKE_MANIFEST_RC="1", FAKE_PULLED_ID=CONFIG)
        assert proc.returncode == 0, proc.stderr
        assert any(c.startswith("pull ") for c in _calls(env))
        assert self._rmi(env) == []

    def test_a_failed_removal_only_warns(self, env):
        proc = _run(env, FAKE_LOCAL_RC="1", FAKE_RMI_RC="1")
        assert proc.returncode == 0, proc.stderr
        assert "remove it by hand" in proc.stdout
        assert len(_oras(env, "attach")) == 1

    def test_a_local_image_is_never_pulled_nor_removed(self, env):
        assert _run(env).returncode == 0
        assert not [c for c in _calls(env) if c.startswith(("pull ", "rmi "))]

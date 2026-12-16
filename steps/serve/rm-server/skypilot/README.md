# rm-server (developer notes)

User documentation is [USAGE.md](USAGE.md), published as the step's README.md.

## Layout

| Path | What |
|---|---|
| `step-template.yaml` | The SERVICE step: config, I/O, the launcher's `run`, the monitor. |
| `macros/validate.j2` | Render-time config checks (`raise_error`), pulled in by `gb-include`. |
| `src/service.sh` | The SERVICE lifecycle: start, health gate, publish the URL, hold. Shipped with `file_mounts: {src: src}`. |
| `src/rm_server.sh` | The server command `service.sh` runs: writes a fresh token to a 0600 `rm-server.token` in `token_dir`, prints its path as the `rm_token_file` marker, runs the image's `rm_server.py --token-file`, and removes the file when the server ends. |
| `test/` | Render, lifecycle and fixture tests; the SLURM build test. |
| `test-data/slurm-templated/` | The build test's fixture: serve, consume, tear down. |

## No image of its own

The server, `rm_server.py`, lives in `steps/train/openinstruct-rl/skypilot/src/` and
is baked into that step's image at `/opt/openinstruct-rl/`, with its tests there.
This step runs that image by its pinned tag, so there is no Dockerfile here and
common.mk's image targets are no-ops. When the openinstruct-rl `IMAGE_VERSION` is
bumped, bump `image_id` here to match: `test_the_image_is_the_openinstruct_rl_image`
fails until you do.

## service.sh

`src/service.sh` is generic: name, URL output, port and health path come in as
arguments, and the server command follows `--` with `@ADDR@` / `@PORT@` placeholders.
The code-server step ships an identical copy (a test there holds the two equal);
change both together.

Why it is shaped the way it is:

- **The URL is published only after `/health` answers.** The consumer cannot
  dispatch before the binding resolves, so readiness needs no polling on its side.
- **Every way out of the hold is non-zero.** A teardown is recorded as intended by
  gbserver before it downs the cluster, and the monitor ends the target SUCCESS
  whatever the script's status. Anything else (cap, stop file, signal, crash) must
  fail, or a retried consumer would bind a dead URL.
- **The traps go up before the server starts**, so a cancel during a long model
  load stops the server too.
- **Every stop goes through `stop_server`.** The server starts in its own process
  group (`set -m`); a signal, the health timeout, the lifetime cap and the stop
  file all send that group TERM, wait up to `SERVICE_KILL_GRACE` seconds (30) for
  it to exit (a server cleans up on TERM), then KILL it. Signalling the group, not
  the pid, reaches the server's children too, so nothing it started outlives the
  job or keeps its GPU.
- **The flag files live in a private `mktemp -d` directory**, removed on exit,
  not at predictable names in a shared `/tmp`.
- **Loopback addresses are never published.** `/etc/hosts` and `getent` lines
  for `127.*` or `::1` (Debian and Ubuntu map the hostname to `127.0.1.1`) are
  skipped. `SERVICE_HOSTS_FILE` points the lookup at another file (the tests).
- **The cluster-name and URL markers are on separate lines**: the monitor narrows a
  line to the first marker it matches.
- **Watchers sleep through `nap`**, a background sleep plus `wait`, so killing a
  watcher kills its sleep and nothing holds the job's stdout open.

## Tests

| Test | What it holds |
|---|---|
| `test_skypilot_serve_rm_server_render.py` | Contract (SERVICE, I/O, image = the openinstruct-rl tag), the run block's argv to `service.sh`, the run-time guards, the validation refusals. |
| `test_rm_server_service_sh.py` | `service.sh` against a real `http.server`: markers and their order, death before health, health timeout, death while held, lifetime cap, stop file (and a stale one), TERM/INT before and after health, KILL after the grace for a server that ignores TERM, no temporary files left, loopback hosts entries skipped, argument refusals. |
| `test_rm_server_sh.py` | `rm_server.sh` with a fake interpreter: the 0600 token file, its marker (the token never printed), the server's argv, signals and exit codes, removal of the file, `token_dir` refusals. |
| `test_rm_server_fixture.py` | The cluster fixture renders through validation, wires serve -> probe -> teardown, and its probe (refused without the token, scored with it) works against a stand-in RM. |
| `slurm-templated/test_skypilot_slurm_templated_serve_rm_server.py` | The build test (`extended`, `templated_cluster`): `make test TESTS=test/slurm-templated`. |

Run the fast ones with:

```bash
.venv/bin/python -m pytest -m "not extended" steps/serve/rm-server/skypilot/test
```

## Publishing

```bash
make -C steps/serve/rm-server/skypilot publish-step
make -C steps/serve/rm-server/skypilot check-published
```

The build test needs the openinstruct-rl image published at the `image_id` tag first.

---
name: run-gbserver
description: Ensure the Granite.build standalone gbserver backend is running so the gbmcp build tools work. Use when a build tool reports the backend is unreachable, or when asked to start / set up gbserver.
allowed-tools: mcp__gbmcp__gbserver_status mcp__gbmcp__gbserver_start mcp__gbmcp__gbserver_stop mcp__gbmcp__build_start mcp__gbmcp__build_status mcp__gbmcp__build_log mcp__gbmcp__build_list mcp__gbmcp__build_describe mcp__gbmcp__build_job_log
---

# Ensure the gbserver backend is up

The `mcp__gbmcp__*` tools run as a local stdio process that Claude Code launches, so they're always available. But the build tools (`build_start`, …) call a **separate gbserver backend** over REST — that process is what needs to be running. Manage it entirely through tools:

- **Check:** `gbserver_status()` → `ready: true` means the backend is up; go run builds. Its `url` is where the server (and dashboard) is.
- **Start:** if not ready, `gbserver_start()` — launches `gbserver standalone` in the background and blocks until reachable (idempotent; safe to call anytime). Returns `ready: true` and the `url`, or an `error` / `log_tail` if it couldn't start.
- **Stop:** `gbserver_stop()` — only when the user asks (see Lifecycle below).

The loop: `gbserver_status` → `gbserver_start` if needed → drive builds. No server to start by hand, and no endpoint to register.

These tools manage the same background server as the `gb server start|stop|restart|status|logs` CLI (tracked in `~/.granite.build/server`, or `$GB_SERVER_DIR`). A server the user started with `gb server start` is the one `gbserver_status` reports, and one you start is the one `gb server status` shows. Its port is picked by the OS at start (restarts reuse it while free), and the build tools follow it, so **always take the URL from `gbserver_status` / `gbserver_start`; never assume 8080.**

## Lifecycle — a long-lived dev service; leave it running

`gbserver standalone` is more than a build backend — the **same process serves the web dashboard** (`http://127.0.0.1:<port>`, the port from `gbserver_status`) and the REST/analytics API. Treat it like a dev server, not a per-build worker:

- **Leave it running after a build finishes.** The user likely wants to view the build and its result in the dashboard, and the next build reuses the warm server. After starting it, tell the user the dashboard URL (the `url` from `gbserver_start`) so they can browse builds between runs.
- **When you wrap up, hand the stop decision to the user.** Tell them gbserver is **still running** and give the dashboard URL (from `gbserver_status`), and ask them to **let you know when they'd like it stopped** (`gbserver_stop`, or `gb server stop` in their terminal). Don't phrase it as "should I stop it now?" (that frames stopping as expected), and never `gbserver_stop` unprompted — leave it up until they ask.
- It's a detached background server, so it persists across sessions until stopped or a reboot (fine for a dev service). If the user wants a clean slate, `gbserver_stop`.

## Port conflicts and untracked servers

- **Port picked automatically:** with no `GBSERVER_PORT`, `gbserver_start` gets a free port from the OS and returns its `url`; nothing to do. Busy ports are never a problem then: only availability counts, since a busy one may be another user's server.
- **`gbserver_status` note says a gbserver "isn't tracked here":** something answers on port 8080 that isn't this user's tracked server — hand-run, or another user's. Don't use it: call `gbserver_start`, which starts the user's own. `gbserver_stop` never stops it.
- **With `GBSERVER_PORT` set** (pinned), the tools use whatever answers on that port, tracked or not (under Agent Chat it's the chat's own server); if the port is busy with something else, `gbserver_start` fails with "in use".
- **`note` / `error` says `GBSERVER_PORT` "pins this MCP server":** the session was launched with `GBSERVER_PORT` set, so the tools target that port only. Either use that port, or the user must **exit and relaunch** without it (or with a free one), e.g. `GBSERVER_PORT=<free> claude`. Don't suggest `! … claude`: the `!` prefix runs *inside* the session, so it can't relaunch it.

## One-time install (prerequisite)

`gbserver_start` launches the `gbserver` that ships alongside gbmcp, so gbmcp must already be installed — one of:
- **pip:** `pip install 'granite.build[standalone]'` (Python ≥3.11; the default 3.9 fails on `sqlite_database`).
- **Repo checkout:** `make venv PYTHON=python3.13` — builds gbserver + gbmcp from the current source.

If `gbserver_start` returns an error that gbserver couldn't be found or exited at once, this install hasn't happened — tell the user to run one of the above. (`GBSERVER_PORT` pins the port.)

## Debugging

- A build's real stdout: `build_job_log(build_id)` — the on-disk `job.log` tail; prefer it over `build_log` / `build_status` (status events only).
- gbserver failed to start: read `gbserver_start`'s `log_tail`, or the server log at `log_file` from `gbserver_status` (`~/.granite.build/server/logs/gbserver.log`; the user can run `gb server logs -f`). For setup / troubleshooting docs, use the `gb-docs` skill.

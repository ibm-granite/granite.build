# Getting started

Walks you through running your first build on the standalone server. The
top-level [`README.md`](../README.md) has a faster overview; this guide
fills in the *why* and points to the right reference docs.

> **Audience:** users authoring `build.yaml` files. If you're deploying gbserver
> for a team, start with the [running-gbserver docs](README.md#im-running-gbserver) instead.

## Prerequisites

- Python 3.11+ (3.12 or 3.13 recommended)
- Docker or Podman with a running daemon (only if you want to use the Docker environment)

## Install

```bash
git clone git@github.com:ibm-granite/granite.build.git
cd granite.build

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[standalone,thirdparty]"
```

This installs both the server (`gbserver`) and the CLI client (`gb`).

The repo is private; clone over SSH (the HTTPS URL above will fail unless you
have HTTPS credentials configured for github.com).

## Run the server

```bash
gb server start
```

The server runs in the background and keeps running until you stop it. It
prints its URL (also the web dashboard's); `gb` commands find it on whatever port
it got. It uses SQLite for metadata and runs builds in threads, so no Kubernetes
or PostgreSQL is required. Manage it with `gb server status`, `gb server logs -f`
and `gb server stop`; see [`gb server`](cli/gb-cli-reference.md#server--run-a-local-standalone-gbserver-in-the-background).

The server serves the in-repo
[`configurations/spaces/local/`](../configurations/spaces/local/) space, whose
`space.yaml` chains (via `base_uris`) into the shared *environments*, *steps*,
and *asset stores* under [`configurations/assets/`](../configurations/assets/).
Read it to see how a space is laid out, or see
[Spaces and `space.yaml`](spaces/README.md) for the full schema.
The build you submit below lives in
[`samples/standalone/standalone-quickstart/`](../samples/standalone/standalone-quickstart/).

> **Auth note (skip for localhost):** `gbserver` allows unauthenticated access
> from `127.0.0.1` / `::1` when `GBSERVER_API_KEY` is unset, so this localhost
> walkthrough just works. If you're running `gbserver` on a remote box, or
> the client and server are on different hosts, set a shared secret where you
> start the server and where you submit the build:
>
> ```bash
> export GBSERVER_API_KEY="my-secret-key"   # same value on both sides
> ```

## Submit a build

```bash
gb build start -f samples/standalone/standalone-quickstart/build.yaml
```

The command prints a build ID. Use it to inspect progress:

```bash
gb build status <build-id>
gb build log <build-id>
gb build list
```

The quickstart `build.yaml` runs a single step in a local bash process. Edit
the `environment_uri` line to switch backends — the file has `bash`, `docker`,
`runpod`, and `skypilot` options pre-commented.

## What just happened

```
build.yaml ──→ gb build start ──→ gbserver REST API
                                       │
                                  BuildWatcher (polls for pending builds)
                                       │
                                  BuildRunner (walks the target graph)
                                       │
                                  Environment (bash | docker | k8s | runpod | skypilot)
                                       │
                                       └─→ runs your step, captures artifacts
```

For the longer version of this story, see
[`architecture/arch-diagram.md`](architecture/arch-diagram.md).

## Where to next

- Build something real → [`builds/build-yaml-specification.md`](builds/build-yaml-specification.md) for the full schema
- Use a different backend → [`environments/README.md`](environments/README.md)
- Push artifacts to HuggingFace → [`builds/hf-push.md`](builds/hf-push.md)
- Validate a build with assertions → [`cli/gbtest-cli-reference.md`](cli/gbtest-cli-reference.md)
- Hit a problem → [`help/troubleshooting.md`](help/troubleshooting.md)

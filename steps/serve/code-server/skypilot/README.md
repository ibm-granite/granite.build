# code-server (developer notes)

User documentation is [USAGE.md](USAGE.md), published as the step's README.md.

## Layout

| Path | What |
|---|---|
| `step-template.yaml` | The SERVICE step: config, the launcher's `run`, the monitor. No inputs. |
| `macros/validate.j2` | Render-time config checks (`raise_error`), pulled in by `gb-include`. |
| `src/service.sh` | The SERVICE lifecycle, byte-equal to the rm-server step's copy. |
| `src/code_server.sh` | Starts upstream's uvicorn app in a scratch dir, with an emptied environment and an address-space cap. |
| `test/` | Render, wrapper and fixture tests; the BlueVela build test. |
| `test-data/slurm-templated/` | The build test's fixture: serve, consume, tear down. |

## No image of its own

The server is upstream Open-Instruct's `open_instruct/code_utils/api.py`, in the
openinstruct-rl image at `$OPEN_INSTRUCT_HOME` (`/opt/open-instruct`). This step runs
that image by its pinned tag, so there is no Dockerfile here and common.mk's image
targets are no-ops. When the openinstruct-rl `IMAGE_VERSION` is bumped, bump
`image_id` here (and in the rm-server step) to match:
`test_the_image_is_the_openinstruct_rl_image` fails until you do.

## service.sh

A copy of `steps/serve/rm-server/skypilot/src/service.sh`;
`test_service_sh_is_the_rm_server_copy` holds them byte-equal. Edit the rm-server
copy, copy it here, and run both steps' tests: the lifecycle tests live in the
rm-server step (`test_rm_server_service_sh.py`). The rm-server README explains its
design.

## code_server.sh

- **Scratch cwd.** Upstream's `code_utils` writes its test cache under the server's
  cwd (`cache_wd = os.getcwd() + "/cache"`), so the server must not start in the
  image's checkout or on shared storage. A scratch dir it made is removed when the
  server ends; a `--scratch` dir passed in is kept.
- **`env -i`.** Only `PATH`, `HOME`, `TMPDIR`, `LANG` and two Python settings reach
  the server, so the job's tokens are not visible to model-written programs (the
  blocklist is a substring match: `__import__("o" + "s")` gets through, and a test
  checks the environment through exactly that).
- **`--app-dir`.** The import of `open_instruct` must not depend on the cwd, which is
  the scratch dir.
- **`ulimit -v`** caps every process the server forks; `reliability_guard` is called
  without a memory limit upstream.
- **uvicorn is a child, not exec'd**, so the scratch dir can be removed after it. A
  TERM or INT is passed on as TERM: a background child of a non-interactive shell
  starts with SIGINT ignored.

## Tests

| Test | What it holds |
|---|---|
| `test_skypilot_serve_code_server_render.py` | Contract (SERVICE, outputs, image = the openinstruct-rl tag, `service.sh` = the rm-server copy), the run block's argv, the image guard, the validation refusals (including a GPU request). |
| `test_code_server_sh.py` | The wrapper against a fake interpreter: the uvicorn argv, `workers 0` = nproc, the emptied environment, scratch dir creation and removal, the address-space cap, exit status and signals, argument refusals. Plus the real server end to end. |
| `test_code_server_fixture.py` | The cluster fixture renders through validation, wires serve -> probe -> teardown, and its probe passes against a stub and against the real server. |
| `slurm-templated/test_skypilot_slurm_templated_serve_code_server.py` | The build test (`extended`, `ibm`): `make test TESTS=test/slurm-templated`. |

The real-server cases need an Open-Instruct checkout at the openinstruct-rl pin and
fastapi + uvicorn in the test interpreter; they skip otherwise:

```bash
git -C /path/to/open-instruct checkout 26de99604002d6a7b25a2c5f2ee880e388a21dca
OPEN_INSTRUCT_CHECKOUT=/path/to/open-instruct \
  .venv/bin/python -m pytest -m "not extended" steps/serve/code-server/skypilot/test
```

## Publishing

```bash
make -C steps/serve/code-server/skypilot publish-step
make -C steps/serve/code-server/skypilot check-published
```

The build test needs the openinstruct-rl image published at the `image_id` tag first.

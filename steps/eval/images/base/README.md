# The shared base images

Two images, built from `gpu/Dockerfile` and `cpu/Dockerfile` in this directory,
carry the stack every granite-evals family image installs anyway, so a family
rebuild stops reinstalling it (~9 GB on GPU). The family Dockerfiles build
`FROM` them (through their `EVAL_BASE` build arg, which the Makefile fills from
`digests.mk`) and may only **add** on top: replacing or deleting a file the
base ships leaves overlay whiteouts, which SLURM's unprivileged image import
cannot apply (the family Dockerfiles say why).

## Why the GPU base carries two environments

vLLM >= 0.32 cannot share a virtualenv with the eval harnesses: it requires
`mcp>=2.2.0` and `filelock>=3.20.3`, while nemo-skills 0.7.0 (the bird, ifbench
and nemoskills families) requires `mcp<2.0` and bfcl-eval pins
`filelock==3.20.0`. Upstream NeMo-Skills runs vLLM in its own environment for
the same reason, and granite-evals already starts it as a separate process
(`src/core/granite_evals/serving.py`, `vllm serve ...`).

So the GPU base carries **two** venvs, built in one `RUN` from one shared uv
cache:

- **The harness venv**, `/opt/granite-evals/.venv`: the core's dependencies
  plus its `torch-stack` extra, resolved from `src/core`'s lock
  (`uv sync --locked --extra torch-stack`, no project code — each family image
  adds its own). The harness venv never contains vLLM: the core has no vLLM
  extra any more. The `torch-stack` extra pins torch, transformers and
  tokenizers at exactly the vLLM venv's versions, so the stack both venvs
  install is hardlinked between them, not stored twice.
- **The vLLM venv**, `/opt/vllm/.venv`: vLLM and the torch stack it forces,
  resolved from `vllm/{pyproject.toml,uv.lock}` in this directory — vllm,
  torch, transformers and tokenizers pinned exactly, at the distill GPU
  image's versions (`steps/train/distill/images/gpu`), on purpose.
  `test/unit/asset/test_eval_base_shared_set.py` fails if the two drift.

The vLLM venv's `bin` is deliberately **not** on `PATH` — the harness venv must
never import vLLM. Instead the image sets
`ENV GRANITE_EVALS_VLLM=/opt/vllm/.venv/bin/vllm`, the absolute path
`serving.py` starts it through (`os.environ.get("GRANITE_EVALS_VLLM")`).
The step templates also export it, right after the `PATH` re-export in their
run scripts: the same enroot layer flattening that can lose the image's
`ENV PATH` can lose this one too, and `serving.py` would then fall back to a
bare `vllm`, which the harness venv does not have.

The vLLM env's lock resolves dnspython 2.9.2 — the lowest release fixing the
advisory that #771 floored (`dnspython>=2.9.2`, then in every GPU image and
bfcl) — but that floor is gone with this change: the core lock resolves no
dnspython at all any more (it came in only through vLLM's serve extra), so
there is nothing left to floor there. The floor belongs in
`vllm/pyproject.toml`, so a later re-lock of the vLLM env cannot move
dnspython back below its fix; that file's sha256 is baked into the published
base images as the lock-hash label, so the floor is added with the next base
rebuild, not now. Until then, `test/unit/asset/test_eval_base_shared_set.py`
fails if the vLLM env's lock resolves dnspython below 2.9.2 (or drops it), so
a re-lock cannot move it back below the fix unnoticed.

### Why one RUN and one cache

Both venvs are built in a single `RUN` with `UV_CACHE_DIR=/tmp/uv-cache` and
`UV_LINK_MODE=hardlink`, and the cache is removed at the end of that same
`RUN`. A package both venvs install at the same version is hardlinked into
each venv from the same cache entry: same wheel, same cache, one inode.
Hardlinks inside one layer are stored once — the layer tar writes the file's
content for the first link and link entries for the rest. The torch stack is
installed in BOTH venvs (the harness venv's `torch-stack` extra pins the vLLM
lock's versions), so its multi-GB is paid for once.
That is also why it must be one `RUN` (a second layer would store its own
copy) and why the cache is removed in the same one: a later layer's removal
would leave the cached copies in this one.

## The CPU base

`cpu/Dockerfile` carries the harness venv alone — the core's dependencies,
nothing else: the CPU family images only grade, so there is no vLLM venv and
no compiler.

## What the families add

A family image syncs its extra into the harness venv on top of the base's set,
with `--inexact` so nothing the base installed is removed. The lock resolves
the base's set identically in every family fork, so the sync only adds
packages: `test/unit/asset/test_eval_base_shared_set.py` re-derives that from
the locks — with environment markers evaluated for the platform the images
actually run on (linux/amd64, CPython 3.12), so a family replacing a package
on that platform cannot hide behind another platform's marker branch — and
fails on any replacement.

What the bases deliberately do **not** carry: benchmark modules, family
extras, a family's own system packages (mcpmark's browser libraries, PostgreSQL
and Node.js), `GRANITE_EVALS_SANDBOX`, `HF_HOME`, or a `granite-evals` entry
point — all of that stays per family.

## The lock-hash label (and the vLLM version label)

Both Dockerfiles take a build arg `EVAL_LOCK_SHA256` — a sha256 over the lock
files the image resolves from, concatenated in order — and write it as
`LABEL org.granitebuild.eval-lock-sha256=<sha256>`. The Makefile computes and
passes it, refuses to build with an empty one, and the Dockerfiles fail the
build on an empty arg (`RUN test -n "$EVAL_LOCK_SHA256"`). The two labels
cover **different file sets**:

- `cpu`: `src/core/pyproject.toml`, `src/core/uv.lock` — the harness venv's
  pair.
- `gpu`: those two **plus** `images/base/vllm/pyproject.toml` and
  `images/base/vllm/uv.lock` — the harness venv's pair and the vLLM env's.

A family build will refuse a base whose label differs from its own tree's
files, so a base resolved from a different lock cannot be mistaken for the
current one's. The GPU base also writes `LABEL
org.granitebuild.vllm-version=<v>`: the vLLM env's vllm pin, which the test
above keeps equal to the lock's.

## Build, gate, publish

The same macros and safety as the family images (see the
[Makefile](../../Makefile)): the gate is `scan-deps` — which scans **both**
locks, `src/core/uv.lock` and `images/base/vllm/uv.lock` — plus trivy on the
saved image, with `scan-ignore` as the documented exception list, and a push
happens only after the scan and only of a tag the registry reports absent
(`SKIP_SCAN=true` skips the scan on purpose). The bases write no
`granite-freeze.txt`: both venvs are synced from those two locks, which the
gate reads directly.

```shell
make -C steps/eval image-base-gpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>
make -C steps/eval image-base-cpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>
make -C steps/eval images-base     REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>   # both

make -C steps/eval scan-image-base-gpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>
make -C steps/eval scan-image-base-cpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>

make -C steps/eval publish-image-base-gpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>  # scan, then push
make -C steps/eval publish-image-base-cpu  REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>
make -C steps/eval publish-images-base     REGISTRY=quay.io/myorg IMAGE_VERSION=<short-sha>  # both, all or nothing
```

`IMAGE_VERSION` defaults to the git short SHA. The image references are
`${REGISTRY}/steps/eval/images/base/gpu:${IMAGE_VERSION}` and `.../cpu:...`.
The bases are **not** part of `images`, `scan-images` or `publish-images`: they
are built on their own, because they change only when the locks or the system
layer do, not when a family's benchmark modules do.

## How a family build finds its base

`images/base/digests.mk` holds `EVAL_BASE_GPU` and `EVAL_BASE_CPU`, the
published bases' references **by digest** (`<repo>@sha256:<digest>`): the
family image targets resolve their `EVAL_BASE` build arg from it. Both are
published and filled in; an empty value would make every family image target
refuse to build, saying so. A family build also refuses a base whose
`org.granitebuild.eval-lock-sha256` label does not equal this tree's hash.
`EVAL_BASE_GPU` / `EVAL_BASE_CPU` may be overridden on the command line
(`make image-bird EVAL_BASE_GPU=<ref>`) to build a family against a local or
trial base; the label check still applies.

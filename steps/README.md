# Step Implementation Framework

This is the root of a directory that contains content to generate step
implementations (`step.yaml` plus assets) suitable for inclusion in a
Granite.build space.

Subdirectories contain step implementations (`byoc`, `dpk`, etc.), each with
per-compute-environment subdirectories (`skypilot`, `lsf`, `k8s`, ...). Related steps
can be grouped under a category directory (see [Nested steps](#nested-steps)). For
example, `steps/aux/byoc/skypilot` holds the SkyPilot implementation of the `byoc`
step in the `aux` category, and `steps/eval/eval-example/skypilot` holds the SkyPilot
implementation of the `eval-example` step in the `eval` category.

> **Audience:** step *developers* authoring and publishing step implementations.
> If you are instead *using* steps in a `build.yaml` (referencing, configuring, or
> picking a built-in step), see the user-facing guide:
> [docs/steps/README.md](../docs/steps/README.md).

## Two step types

Which type a step is is **auto-detected from the presence of a `Dockerfile`**
next to the Makefile — there is no flag to set.

1. **Custom-image step** (has a `Dockerfile`, exemplar: **`eval-example`** at
   `steps/eval/eval-example/skypilot`, kept unpublished as a template) — the
   step's code/deps are baked into an image built from `Dockerfile`, published to a
   registry, and referenced from the generated `step.yaml` via `image_id`.
2. **Public-image step** (no `Dockerfile`, exemplar: **`byoc`**) — the
   step runs in a public container image and brings its code at runtime. `byoc`
   clones a public git repo in the launcher's `setup` phase and runs a
   user-defined `command`; it builds no custom image.

## Source of truth: `steps/` vs. `configurations/`

Think of the two trees as **source vs. release**: `steps/` is a source-like
**development tree** where a step is authored and iterated (a `step-template.yaml` +
`Makefile`, plus an optional `Dockerfile`/`src/`/`test/`, with `make test` for the
fast authoring loop), and `configurations/` is the **fully vetted set of steps** a
Granite.build space actually consumes — analogous to a code release. `make
publish-step` is the promotion step between them: it **generates** a step's released
form under `configurations/assets/.../steps/<name>/` (together with its build-test
trees under `test/steps/` and `test-data/steps/`). That `configurations/` copy is a
*release artifact*, not something to edit by hand.

**Going-forward rule — all new steps live in `steps/`.** Every new step, whether
custom-image or public-image, is authored under `steps/`; writing a `step.yaml`
directly under `configurations/assets/.../steps/*` with no `steps/` source is
**legacy** and should not be done for new work. The rule does not key off step type:
`byoc` is a public-image step and still lives in `steps/`, because the framework
(templated rendering, the publish pipeline, and the synced Mode-1/Mode-2 test trees —
see [Two test modes](#two-test-modes)) applies to it just as much as to a
custom-image step like `eval-example`.

**The two tiers today.** The repo currently contains both:

* **Sourced steps** — authored under `steps/`, with a *generated* `configurations/`
  counterpart (today: `byoc`, `dpk`, the `distill/*` steps, and the nine `eval/*`
  granite-evals family steps). The `eval-example`
  exemplar is sourced too but deliberately unpublished (`STEP_PUBLISHABLE := false`),
  so it has no `configurations/` counterpart.
* **Hand-authored asset steps** — ~30+ step definitions that exist **only** under
  `configurations/assets/.../steps/*` with no `steps/` source (e.g. `digit`, `sage`,
  the `sage-eval-*` / `openinstruct-*` families, the aws-env-only `bfcl-eval` asset,
  `hello`). These predate
  the framework — effectively a release with no corresponding source in the tree.

This split is **transitional, not a design goal.** The target end-state is that every
step has a `steps/` source and the `configurations/` step assets are entirely
generated; the hand-authored asset steps are legacy debt to be migrated under `steps/`
over time (opportunistically as each is next substantially changed, and eventually all
of them).

**Recommended default for a new author:** author the step in `steps/`. And if you set
out to change a hand-authored step under `configurations/assets/.../steps/*`, prefer
migrating it into `steps/` first (add a `step-template.yaml` + `Makefile`, move any
code into `src/`, then let `make publish-step` regenerate the asset) rather than
editing the released asset in place. To start a new step, see
[Creating a new step with Claude Code](#creating-a-new-step-with-claude-code).

### What promotion does — and what the framework is *for*

Promotion is deliberately narrow. `make publish-step` (and the `make space` render it
builds on) does five things and no more:

1. **Renders the template.** `step-template.yaml` → `step.yaml`: each
   `{#- gb-include <path> -#}` line is replaced by the file it names (see
   [Sharing Jinja between templates](#sharing-jinja-between-templates-gb-include)),
   then the literal `${IMAGE_REF}` is substituted (empty for public-image steps); all
   runtime Jinja `{{ … }}` and shell `${VAR}` pass through verbatim.
2. **Copies `src/` and the step's `.gbignore`** into the released step.
3. **Publishes `USAGE.md` as `README.md`** beside the released `step.yaml`, so the
   step ships user docs (the authoring `README.md` is dev-oriented and is *not*
   published).
4. **Copies the per-cluster build tests** into `test/steps/<name>/<env>/<cluster>/`
   and their fixtures into `test-data/steps/…`, **rewriting each `buildtest.yaml`'s
   `space_uri`** so the *same* test file resolves in both modes (see
   [Two test modes](#two-test-modes)).
5. **Freezes the image tag** for custom-image steps — the per-commit `IMAGE_REF`
   (default tag = git short SHA) that you can't reasonably hand-maintain.

It is **not** a one-to-many generator and **not** parameterized templating: one source
directory produces exactly one released step per environment, so for a public-image
step like `byoc` the promotion is a byte-for-byte copy. Per-environment variation is
expressed by **authoring** a separate source dir per environment
(`steps/<name>/skypilot`, `.../lsf`, …) and by putting multiple
`environment_configs`/launchers in a single template (e.g. both `Skypilot` and
`Docker` entries) — it is authored, not fanned out from one definition. There is no roadmap to
generate multiple asset variants from a shared source.

So the value is **not** "less YAML to maintain." It is:

* **Release discipline / provenance.** `configurations/` is a vetted release; you
  promote into it from a reviewed, tested source rather than hand-editing the release.
  Even when the copy is literal, the definition gains a development home where it is
  changed and tested before it ships.
* **Tests travel with the step, and the three trees stay in sync.** The step's build
  tests live beside it and run via `make test` (Mode 1) before promotion, then land in
  `test/steps/` (Mode 2) — assets, tests, and fixtures are published together and
  can't silently drift (`make check-published` re-renders and diffs them).
* **Image-ref rendering** (custom-image only) — the one genuinely non-copy piece, and
  the strongest single reason for the mechanism.

**"Why not just edit `configurations/` directly?"** Because that edits the release in
place, bypassing the source, its tests, and the sync — the same reason you don't patch
a build artifact instead of its source. Change the step in `steps/` and re-run
`make publish-step`.

## Creating a new step with Claude Code

The repo ships a Claude Code skill,
[`create-framework-step`](../.claude/skills/create-framework-step/SKILL.md), that
generates the skeleton of a new step in this framework. In Claude Code, run
`/create-framework-step`, or just ask to create a new framework step.

It asks two rounds of questions, skipping any your request already answers:

1. **What the step is:** its name, its category, and comma-separated lists of input
   and output names. The category (for example `eval`, `train`, `data`, `aux`, or
   one you type) becomes the directory under `steps/`: the step lands at
   `steps/<category>/<name>/<env>/` and is referenced as
   `space://steps/<category>/<name>` (see [Nested steps](#nested-steps)).
2. **Where it runs:** the environment (`skypilot`, `docker` or `bash`), a public or
   custom image (see [Two step types](#two-step-types)), and which clusters get
   build tests.

It then writes the whole skeleton:

* **`Makefile`**: `STEP_NAME`, the include of `common.mk`, `test-setup` targets for the
  local clusters chosen, and `REGISTRY` for a custom image.
* **`step-template.yaml`**: each input and output with `type: dataset` by default, an
  empty step-specific config block for you to fill in, and a launcher whose `run:`
  passes every input and output to `src/run.sh`.
* **`src/setup.sh` and `src/run.sh`**: comment-only stubs that say what each script is
  for and how `step-template.yaml` calls it. The skill implements nothing.
* **`Dockerfile`**, for a custom image: a buildable Debian-slim skeleton with a
  non-root user.
* **One build test per chosen cluster**, in `test/<cluster>/`, with fixtures in
  `test-data/<cluster>/`. A test whose `space_uri` is an IBM `github.ibm.com` space is
  marked `ibm` (see [Two test modes](#two-test-modes)). Fixture outputs are `hf://`
  datasets that `HfPushCleanupMixin` names per run and deletes afterwards.
* **`USAGE.md` and `README.md`** outlines.

Everything still to decide is marked `FIXME`, so `grep -rn FIXME steps/<category>/<name>`
lists it. The skill runs nothing (no `make`, tests or builds) and commits nothing. It
finishes with your next steps, in order:

1. Check the input and output types.
2. Describe the configuration you want; you can tell Claude, and it fills it in.
3. Set the image.
4. Implement `src/setup.sh` and `src/run.sh`.
5. Choose test data.
6. Write the docs.
7. Run `make space` and `make test`.
8. `make publish-step` once no `FIXME` remains.

The build tests can't pass until `run.sh` prints the artifact marker (see
[Emitting data from a step](#emitting-data-from-a-step-stdout-markers)).

**Existing steps.** Every step sits under a category (`steps/data/dpk`, the
`steps/eval/<family>` granite-evals steps, `steps/eval/eval-example`, `steps/aux/byoc`,
the `steps/train/distill/*` steps). A single-level `steps/<name>/<env>/` step is still supported,
but none ship today.

## Layout of a step/environment directory

Each step/environment directory (e.g. `steps/aux/byoc/skypilot`) mixes files you
author with a directory `make` generates. They fall into three groups.

### Required

The minimum a step/environment directory needs for `make` to render it:

* **`step-template.yaml`** — the template for the generated `step.yaml`, into which
  an optional image reference and other substitutions are made.
* **`Makefile`** — a thin file that sets a couple of variables (notably `STEP_NAME`)
  and includes the shared [`common.mk`](common.mk). It exposes the conventional
  targets below.
* **`USAGE.md`** — the **user-facing** doc: how to reference, configure (the
  `config` contract), and wire the step's inputs/outputs in a `build.yaml`, with a
  worked example. `make publish-step` copies it to `README.md` **beside the published
  `step.yaml`** (see the publish sections below), so the released step in
  `configurations/` ships user docs. Because that copy lands several levels deep in a
  different subtree, `USAGE.md` must be **self-contained**: only co-located links that
  survive the copy (e.g. `src/<file>`, which is published next to `step.yaml`) and
  in-file `#anchors`; reference framework/repo docs by plain-text path, not a relative
  link that would rot at the published depth.

### Optional

Present or absent depending on what the step needs:

* **`Dockerfile`** — provided only when the step requires a custom image
  to execute; its presence is what marks the step as a custom-image step (see the
  two step types below).
* **`src/`** — a directory of code referenced by the step. For image
  steps it is baked into the image; for public-image steps it can be made
  available to the running step (e.g. via SkyPilot `file_mounts`).
* **`.gbignore`** — the files gbserver ships verbatim instead of Jinja-rendering them,
  as an additive list of globs (no `!` negation). Every step needs one, next to its
  Makefile: `make space` (and so `make test`) and `make publish-step` both copy it
  beside the rendered `step.yaml`, so the step renders the same way when tested and
  when published, and both refuse a step that has none. The usual list is `**/*.md`
  (docs can show `{{ … }}` examples) and `src/**` (scripts are never templated); the
  `create-framework-step` skill writes that for new steps. Edit it when a step needs a
  different list.
* **`test/`** — the step's own tests, run with `make test` (`src/` is
  put on `PYTHONPATH`; pytest recurses the whole tree). These are developed and
  run **independently** of the repository's central suite (they are not in its
  `testpaths`). Cluster-specific build tests live in a **per-cluster subdir**
  (`test/<cluster>/`, e.g. `test/slurm/`, `test/docker/`) so each cluster's test
  is self-contained; cluster-agnostic unit tests for `src/` can stay at `test/`'s
  root (see `eval/eval-example/skypilot/test/test_eval.py`). It sits beside `src/` but is
  **not** bundled into the deployable step.
* **`test-data/`** — fixtures for the tests in `test/`, mirrored into
  the **same per-cluster subdir** (`test-data/<cluster>/`, e.g. a build test's
  `build.yaml`/`buildtest.yaml` in `test-data/slurm/` or `test-data/docker/`).
  Kept beside the step rather than in the repo's parallel `test/` ↔ `test-data/`
  tree, so the step is self-contained.
* **`README.md`** — the **development-oriented** doc: how the step is
  generated/built/published, its test modes, drift, and framework framing, plus a
  prominent pointer to `USAGE.md` (see [`aux/byoc/skypilot`](aux/byoc/skypilot/README.md) and
  [`eval/eval-example/skypilot`](eval/eval-example/skypilot/README.md) for the two step-type examples). Unlike
  `USAGE.md`, this authoring README is **not** published — `publish-step` ships
  `USAGE.md` as the released step's `README.md` instead. Conventional for every step,
  though not needed to build or render one.

### Generated

Produced by `make`, not authored by hand:

* **`space/`** — produced by `make space`; a self-contained Granite.build
  **Space** — a `space.yaml` (whose `base_uris` chain to `configurations/assets`)
  plus `steps/<path>/step.yaml` and any bundled `src/`. The dir name defaults
  to `space` (overridable via `SPACE_DIR`). This directory is git-ignored.

`make publish-step` generates further trees, but **outside** this directory (the
committed step under `configurations/assets/`, its build tests under `test/steps/`,
and fixtures under `test-data/steps/`) — see the publish sections below.

### Nested steps

A step directory need not sit exactly one level under `steps/`. You can group
related steps in sub-directories — e.g. `steps/train/distill/foo/skypilot/` — and the
nesting is **preserved end-to-end**. The step's identity is its path relative to
the enclosing `steps/` ancestor, minus the trailing `<env>` segment (the
auto-derived `STEP_PATH`): `steps/train/distill/foo/skypilot` → `STEP_PATH = train/distill/foo`.
A flat step `steps/foo/skypilot` has `STEP_PATH = foo`, identical to `STEP_NAME`, so
flat steps publish byte-for-byte as before.

To author a nested step, the only thing that changes is the Makefile's `include`
depth — it must point at `steps/common.mk` from wherever the step dir lives:

```make
STEP_NAME := foo                 # slash-free leaf
include ../../../common.mk       # one ../ deeper than a flat step's ../../common.mk
```

`STEP_PATH` is derived structurally from the directory and that include depth — you
never retype the nesting, and nothing else in the Makefile changes. The nested step
then:

* publishes to `configurations/assets/environments/<env>/steps/distill/foo/`;
* copies its tests to `test/steps/distill/foo/<env>/<cluster>/` (fixtures mirrored
  under `test-data/steps/distill/foo/<env>/<cluster>/`);
* is referenced by the multi-segment URI `space://steps/distill/foo`.

The same layout groups steps by category: `steps/eval/eval-example/skypilot` is the
`eval-example` step in the `eval` category (`STEP_PATH = eval/eval-example`, URI
`space://steps/eval/eval-example`).

Nesting can go a level deeper to group a collection inside a category:
`steps/train/distill/logit-distill/skypilot` is the `logit-distill` step of the
distillation collection in the `train` category (`STEP_PATH = train/distill/logit-distill`,
URI `space://steps/train/distill/logit-distill`), and its Makefile includes
`../../../../common.mk`. The leaf (`logit-distill`) is still the step's type identity, so
choose a leaf that reads on its own: it is what cluster job names and the environment's
per-step `config.steps.<leaf>` overrides see.

The resolver binds that URI by **longest matching prefix**: the step name is the
longest `steps/`-relative prefix of the URI whose directory holds a `step.yaml`, and
the remainder is a contained sub-asset. So `space://steps/distill/foo` binds to the
nested step even when an outer `steps/distill/step.yaml` also exists, and existing
single-segment URIs (and sub-asset URIs like `space://steps/digit/helm-charts`,
where no `step.yaml` sits at the longer prefix) resolve exactly as before.

## Makefile target conventions

Defined once in [`common.mk`](common.mk) and shared by every step:

* **`image`** — build the image from `./Dockerfile` for `$(PLATFORM)` (default
  `linux/amd64`, so it cross-builds on an Apple Silicon host for the x86 clusters
  SkyPilot provisions). Image steps only; no-op otherwise.
* **`publish-image`** — push the image to `$(REGISTRY)` (no-op for non-custom-image
  steps). Requires authentication — see [Registry credentials](#registry-credentials).
  It **refuses to overwrite a tag** that already exists on the registry, and refuses
  when it cannot tell (network, auth): a tag must keep pointing at one image, and
  SLURM's image cache keys its `.sqsh` by tag, so a re-pushed tag would never reach
  it. Bump `IMAGE_VERSION`, or pass `PUBLISH_OVERWRITE=true` to replace a tag on
  purpose. On quay.io it also makes sure the step's repository is public before the
  first push; see [A custom image-based step's image repository](#a-custom-image-based-steps-image-repository).
* **`space`** — render a self-contained Space into `$(SPACE_DIR)/`: a generated
  `space.yaml` plus `steps/<path>/step.yaml` (from `step-template.yaml`) and
  bundled `src/`. Cheap and offline; it does *not* rebuild/push.
* **`publish-step`** — promote the step into the repo's committed assets tree
  (`configurations/assets/environments/<env>/steps/<path>/`, rendered exactly as
  `space` renders `step.yaml` + bundled `src/`, plus `USAGE.md` copied there as
  `README.md`) **and** copy the step's per-cluster
  build tests into the top-level `test/steps/<path>/<env>/<cluster>/` tree, with
  their fixtures in the parallel `test-data/steps/<path>/<env>/<cluster>/` tree
  (mirroring the repo's `test/` ↔ `test-data/` convention) and each copied
  `buildtest.yaml`'s `space_uri` repointed at the published step. `<path>` is
  `STEP_PATH` — the step's `steps/`-relative dir (just `<step-name>` for a flat step;
  see [Nested steps](#nested-steps)). See
  [Two test modes](#two-test-modes). Deliberately **not** part of `all` — it writes
  tracked files you then commit. For a **custom-image step** it first verifies the
  step's image is actually published to its registry (a published `step.yaml`/test that
  references an unpushed image is broken — the Mode-2 skypilot test's remote node can't
  pull it), so run `make image publish-image` **before** `make publish-step`. The check
  queries the registry manifest only, no pull (`steps/scripts/registry-tag-status.sh`: `skopeo`
  when installed, else the registry's v2 API with `curl`), and needs no credentials for
  a public image. It refuses an image it cannot confirm. `skopeo` is optional and
  nothing installs it; `curl` is enough. Bypass it with
  `make publish-step PUBLISH_REQUIRE_IMAGE=false` (offline/local publishing).
  Non-custom-image (public-image) steps have no `IMAGE_REF`, so the check is skipped.
  A step whose Makefile sets `override STEP_PUBLISHABLE := false` (an exemplar kept
  only as a template, e.g. [`eval/eval-example/skypilot`](eval/eval-example/skypilot/README.md))
  refuses `publish-step` outright, before writing anything. The guard fails closed:
  only the exact value `true` (the default) publishes; any other value blocks.
* **`check-published`** — verify the committed generated artifacts still match a
  fresh render of the current source (see
  [Generated artifacts and drift](#generated-artifacts-and-drift)). Re-renders
  `publish-step` into a temp dir and `diff`s it against the three committed trees,
  exiting non-zero on drift. It re-renders image steps with the **already-committed**
  image reference (extracted from the published `step.yaml`), so it is immune to the
  per-commit `IMAGE_VERSION` churn and flags only genuine content drift. Succeeds when in
  sync, or when none of the three published locations exists. Otherwise it fails, and
  its message says why: `DRIFT` (re-run `make publish-step`); `STALE` (a step that is
  not publishable, `STEP_PUBLISHABLE` not `true`, still has a committed copy in any of
  the three locations, listed with the paths to `git rm -r`); or `ERROR` (the re-render
  itself failed; its output is printed and nothing is compared). Go by the message, not
  the exit status: make exits 2 whenever a recipe fails, whatever the cause.
* **`all`** — the full pipeline: `image` + `publish-image` + `space` for image steps,
  or just `space` for public-image steps.
* **`test`** — render the Space (depends on `space`) **and build the image
  locally** (depends on `image`; a no-op with no publish for non-custom-image steps),
  then run the step's tests in `test/` with `pytest` (`src/` is put on
  `PYTHONPATH`; pytest recurses per-cluster subdirs). Depending on `space` lets a
  build test just reference the rendered `$(SPACE_DIR)/`; depending on `image`
  means a local-Docker build test finds the freshly built image in the local
  store (the `docker` environment's `pull_policy` is `if-not-present`, so **no
  registry publish** is needed). No-op when `test/` is absent or empty. The tests
  import `gbserver`/`libgbtest`, so they run under the **repo-root virtualenv**
  (`$(VENV_DIR)`, default `.venv` at the repo root): `make test` activates it
  automatically and fails fast with a pointer to `make venv` if it is missing.
  Override `VENV_DIR` if your virtualenv lives elsewhere.
  Runs every test in `test/` by default. To run only some, set `TESTS` to pytest paths
  or node ids (relative to the step env dir) and/or pass pytest options in
  `PYTEST_ARGS`:

  ```sh
  make test TESTS=test/slurm                           # one cluster's build tests
  make test TESTS="test/slurm test/aws"                # several
  make test TESTS=test/slurm/test_skypilot_byoc.py::TestSkypilotSlurmByoc::test_runner
  make test PYTEST_ARGS='-k "not cancellation" -x'
  ```

  Runs pytest with `$(PYTEST_CAPTURE)`, default `-s`, matching the repo-root
  Makefile. **Do not drop `-s` for a SkyPilot build test.** Under pytest's capture the
  SkyPilot SDK's `click.secho(cluster_name)` flushes a stdout fd that has been replaced,
  and a *second* `sky launch` in the same pytest process then fails during provisioning
  with `OSError: [Errno 9] Bad file descriptor`. A single-launch test survives by luck, so
  the failure appears only in multi-target fixtures and looks intermittent.
  Step tests get the repo's [`test/conftest.py`](../test/conftest.py) through
  [`steps/conftest.py`](conftest.py), which registers it as a plugin. So
  `GBTEST_SPS_IBMCLOUD_API_KEY` loads `IBM_CLOUD_API_KEY`, `HF_TOKEN` and the other test
  secrets from SPS, exactly as for the repo suites (needs `make ibm-venv`), and the same
  env-restore and mock fixtures apply. Unlike the repo suites, `ibm`-marked step tests
  are not required to have IBM credentials: a test that needs one checks for it itself.
  Their published copies under `test/steps/` are: they run under `test/conftest.py`'s
  own check, which needs `IBM_CLOUD_API_KEY` and a GitHub token for `ibm` tests.
  `make ibm-extended-tests`, the suite that selects them, gets both from
  `GBTEST_SPS_IBMCLOUD_API_KEY`.
  `make test` also defaults `GB_ENVIRONMENT=STANDALONE` (unset, gbserver defaults to
  PROD and the build-test base refuses to run) and `GBTEST_STANDALONE_ENVIRONMENT=STAGING`
  (sends an `hf://` push to the staging resource group), each only if you haven't set
  it. A `GB_ENVIRONMENT=STAGING` left in your shell sends the test to the hosted staging
  database instead, so unset it for step tests.
  With `TESTS` at its default, the run also includes the step's
  [YAML-only fixtures](#wrapped-and-yaml-only-fixtures) (a `test-data/<name>/` with no
  `test/<name>/test_*.py`), one test per fixture; select one with
  `PYTEST_ARGS='-k <name>'`.
* **`buildtests`** — run each [YAML-only fixture](#wrapped-and-yaml-only-fixtures) in
  `test-data/` as its own make target, `buildtests-<name>`, through pytest and the
  YAML-only runner. `make buildtests` stops at the first failing fixture; `make -k
  buildtests` runs them all; either way it exits non-zero if any failed, and a run in
  which every test **skipped** (an unmet `requires`) fails too, unless
  `BUILDTEST_ALLOW_SKIPS=true`. `make buildtests-list` shows which fixtures are
  YAML-only and which a wrapper owns. Extra pytest args go in `BUILDTEST_ARGS` (e.g.
  `--junitxml=report.xml`, `--keep-build-dir=/tmp/builds`). Don't use `-j` for SkyPilot
  fixtures: parallel launches on one cluster race. These targets come from
  [`downstream.mk`](downstream.mk), which `common.mk` includes and which another
  repository can include on its own (see
  [Running a step's build tests from another repository](#running-a-steps-build-tests-from-another-repository)).
* **`test-setup`** — optional per-step hook that stands up the infrastructure a
  step's tests need (e.g. a local Docker SLURM cluster). It is a **separate
  target, deliberately not a prerequisite of `test`**, so the (often slow) infra
  bring-up runs only when you ask: run `make test-setup` **once**, then iterate
  with `make test`. `common.mk` supplies a no-op default; a step opts in by
  setting `HAS_TEST_SETUP := true` **before** the `include` and defining its own
  `test-setup` target after it — typically delegating to the repo-root Makefile,
  e.g. `test-setup: ; $(MAKE) -C $(REPO_ROOT) slurm-setup` (the
  `HAS_TEST_SETUP` flag makes `common.mk` skip its default, avoiding an
  "overriding recipe" warning). `REPO_ROOT` is provided by `common.mk`.
* **`clean`** — remove the generated `$(SPACE_DIR)/`.
* **`help`** — list the targets with a one-line description and point to this
  README for full documentation.

### Variables (override on the command line or via the environment)

| Variable          | Default                                   | Meaning                          |
|-------------------|-------------------------------------------|----------------------------------|
| `STEP_NAME`       | *(set by each step's Makefile)*           | logical step name; the **slash-free leaf** (used in messages and the publish guard) |
| `STEP_PATH`       | *(auto-derived)* the step's dir relative to the enclosing `steps/`, minus the `<env>` segment | the step's **identity path**; drives the publish/test/space locations and the `space://steps/<path>` URI. For a flat step (`steps/<name>/<env>`) it equals `STEP_NAME`; for a nested step (`steps/<a>/<b>/<env>`) it is `<a>/<b>`. Structural (from `CURDIR` + include depth) — authors never set it |
| `DOCKER`          | `podman`                                  | container tool                   |
| `DOCKERFILE`      | `Dockerfile`                              | its presence enables image build/push |
| `REGISTRY`        | *(required for image steps; set by the step's Makefile)* | image registry + namespace |
| `IMAGE_NAME`      | `steps/<STEP_PATH>/<STEP_ENV>`            | image repository, one per step, mirroring the step's directory (e.g. `steps/train/openinstruct-sft/skypilot`) |
| `IMAGE_VERSION`   | git short SHA, else `latest`              | version part of the tag; pin a release in the step's Makefile |
| `IMAGE_TAG`       | `$(IMAGE_VERSION)`                        | image tag; the version of the step's image, e.g. `oi-v0.3.0-9` |
| `IMAGE_REF`       | `$(REGISTRY)/$(IMAGE_NAME):$(IMAGE_TAG)`   | full image reference (derived)   |
| `PUBLISH_OVERWRITE` | `false`                                 | set exactly `true` to let `publish-image` replace an existing tag (or push without checking) |
| `TEST_PUBLISHED`  | `false`                                   | set exactly `true` to skip `make test`'s comparison of the local build with the published `IMAGE_REF`, and its registry query (see [Two test modes](#two-test-modes)) |
| `QUAY_API_TOKEN`  | *(unset; environment only)*               | quay.io OAuth token (*Create Repositories* scope); `publish-image` creates a new repository public with it |
| `SPACE_DIR`       | `space`                                   | generated Space directory name   |
| `SPACE_NAME`      | `public`                                  | `name:` in the generated `space.yaml`. Matches the shared `configurations/spaces/local`, because an `hf://` push derives its HF resource group from the space name (`gbspace-<space>`); a step-named space would look for a group that doesn't exist |
| `SPACE_BASE_URI`  | relative `file://` to `configurations/assets` (resolved against the space.yaml's dir) | base_uri chained by the generated Space |
| `DEFAULT_ENVIRONMENT` | *(empty)*                             | if set, written as `variables.DEFAULT_ENVIRONMENT` in `space.yaml` |
| `TEST_DIR`        | `test`                                    | dir of Python tests run by `make test` |
| `PYTHON`          | `python3`                                 | interpreter used to run tests    |
| `PYTEST_CAPTURE`  | `-s`                                      | output-capture flag for `make test`; `-s` is **required** for SkyPilot build tests (see the note under `test`) |
| `VENV_DIR`        | `.venv` at the repo root                  | virtualenv `make test` activates before running pytest |
| `HAS_TEST_SETUP`  | *(unset)*                                 | set to `true` (before the include) when the step defines its own `test-setup` target |
| `STEP_ENV`        | the Makefile's own dir name (e.g. `skypilot`) | step's environment segment, used by `publish-step` |
| `PUBLISH_STEP_DIR`| `configurations/assets/environments/$(STEP_ENV)/steps/$(STEP_PATH)` | where `publish-step` renders the step |
| `PUBLISH_TEST_DIR`| `test/steps/$(STEP_PATH)/$(STEP_ENV)`     | where `publish-step` copies the per-cluster build tests |
| `PUBLISH_TESTDATA_DIR` | `test-data/steps/$(STEP_PATH)/$(STEP_ENV)` | where `publish-step` copies the tests' fixtures |
| `MODE2_SPACE_URI` | relative `file://`-less path to `configurations/spaces/local`, **depth-derived from `STEP_PATH`** (`N+4` levels up for an `N`-segment path — 5×`../` for a flat step, 6× for a one-level-nested one) | `space_uri` written into copied `buildtest.yaml`s |

Example: `make all REGISTRY=quay.io/myorg IMAGE_VERSION=0.1.0`.

### Registry credentials

`make publish-image` must be authenticated to `$(REGISTRY)`. Two ways:

* **Interactive / local (default):** `podman login quay.io/my-org` (or
  `docker login`) once; the push reuses the stored token. Nothing else to
  configure.
* **CI / non-interactive:** export `REGISTRY_USER` and `REGISTRY_PASSWORD` (an
  account's or robot's CLI token) **in the environment** — do *not* pass them as
  `make` variables. `publish-image` logs in first, piping the token via
  `--password-stdin`, so the secret never appears in `ps`, make's output, or
  shell history:

  ```sh
  export REGISTRY_USER='my-org+ci'
  export REGISTRY_PASSWORD="$QUAY_TOKEN"   # from your CI secret store
  make publish-image REGISTRY=quay.io/my-org IMAGE_VERSION=0.1.0
  ```

With podman the login is scoped to `$(REGISTRY)` (e.g. `quay.io/my-org`), so it
leaves your other logins on that host alone; docker logs in to the whole host.

The registry checks (`publish-image`'s overwrite and new-repository checks,
`publish-step`'s image check) use `REGISTRY_USER`/`REGISTRY_PASSWORD` when set,
otherwise the login a `podman login` stored in `$REGISTRY_AUTH_FILE` or
`~/.config/containers/auth.json`. They need one when the repository is private, and on
quay.io for a step's first publish: quay answers an anonymous check of a repository
that does not exist yet with 401. A login kept in a credential helper instead of the
auth file is not read; export `REGISTRY_USER`/`REGISTRY_PASSWORD` then.

### A custom image-based step's image repository

Each custom image-based step has its own image repository,
`$(REGISTRY)/steps/<path>/<env>`, so the first publish of a new step needs one.
SkyPilot pulls step images anonymously, so the image repository must be
**public**, but one that a push creates is private. On quay.io, `publish-image`
checks whether the step's image repository exists before pushing:

* it exists: nothing to do;
* it does not, and `QUAY_API_TOKEN` is set in the environment: `publish-image`
  creates it **public** through quay's API (`POST /api/v1/repository`), then pushes;
* it does not, and no token is set: `publish-image` **stops** before pushing,
  rather than create a private one that could be forgotten. Set the token, or
  create the image repository as Public in the quay UI first, then publish.

`QUAY_API_TOKEN` is a quay OAuth access token with the *Create Repositories* scope,
acting as a user who may create repositories in the namespace. It is passed to
`curl` on stdin, never on its command line.

## Rendering: how the image reference is inserted

`make space` (and `make publish-step`) render the template with
[`scripts/render_step_template.py`](scripts/render_step_template.py) (standard-library
Python 3.9+, no install). It expands `gb-include` lines (next section), then
substitutes **only** the literal `${IMAGE_REF}` token:

```sh
python3 steps/scripts/render_step_template.py step-template.yaml \
  $(SPACE_DIR)/steps/<path>/step.yaml --image-ref='<full image ref>'
```

Because only the literal `${IMAGE_REF}` is replaced, everything else passes through
untouched — importantly, the **runtime Jinja** `{{ ... }}` (resolved later by the
build, e.g. `{{ config.eval_config.model_path }}`) and shell expansions like
`${HOME}` / `$(hostname)` inside `run:`/`setup:` blocks. The image ref is inserted as
is (a `#`, `&` or `\` in it is not special), and `step.yaml` is written only when the
render succeeds. This is factored into the `render-step-template` helper in
[`common.mk`](common.mk), shared by both targets.

* Image steps put `image_id: "docker:${IMAGE_REF}"` in the template; `${IMAGE_REF}`
  becomes the published image reference (`$(REGISTRY)/$(IMAGE_NAME):$(IMAGE_TAG)`)
  at render time.
* Public-image steps carry no `${IMAGE_REF}` token — they select their image via
  runtime Jinja from `config.*`, so rendering is effectively a copy plus bundling.

### Sharing Jinja between templates (`gb-include`)

gbserver fills each launcher string (`setup:`, `run:`, …) as its own template, with
no `{% import %}` or `{% include %}`, so a macro defined in `setup:` is not visible in
`run:`. To write a macro once, put it in a file and pull it into each block with a
marker line:

```yaml
          run: |
            set -euo pipefail
            {#- gb-include ../../shared/q.j2 -#}
            {#- gb-include ../../shared/trainer_args.j2 -#}
            {#- gb-include macros/validate.j2 -#}
```

The render replaces each marker line with a `{#- included from steps/<file> -#}`
comment and then the file's lines, all indented like the marker, so the published
`step.yaml` is self-contained, names where each block came from, and gbserver sees
ordinary inline macros. The rules:

* The marker is a whole line, `{#- gb-include <path> -#}`, indented with spaces;
  trailing whitespace and a CRLF ending are ignored. Any other `{#` comment naming
  `gb-include` (a typo, tab indentation, or a marker after other text on the line)
  fails the render, so a typo can't pass as a plain Jinja comment. (An unexpanded
  marker is just a comment, and the strict fill would then fail on the undefined
  macro.)
* `<path>` is relative to the file holding the marker and must resolve, after
  symlinks, to a file under `steps/`.
* Included files hold Jinja only (macros and comments) and can't include other files.
  Keep them out of `src/`, so they are never shipped or Jinja-rendered by gbserver:
  a step's own go in `macros/`, files shared by several steps in
  `steps/<category>/shared/`.
* Editing a shared file changes every step that includes it: re-run
  `make publish-step` in each and commit the regenerated `step.yaml`s.
  `test/unit/asset/test_published_steps_match_their_templates.py` (run in CI), which
  checks every published step, include or not, fails while one is out of date.
  Examples: `steps/train/shared/q.j2` holds the shell-quoting `q()` of
  openinstruct-sft, hf-peft-sft and fms-hf-tuning; `steps/train/shared/trainer_args.j2`
  holds the `args` checks and argv rendering of openinstruct-sft and hf-peft-sft, and
  uses `q()`, so a block includes `q.j2` before it.

## Referencing a generated step from a build.yaml

After `make space`, the step lives in the generated Space at
`steps/aux/byoc/skypilot/space/`. Point the build's Space at that directory (its
`space_uri`) and reference the step by the stable `space://steps/<step-path>` URI —
the generated `space.yaml`'s `base_uris` resolve everything else (environments,
monitors, other steps) from `configurations/assets`:

```yaml
steps:
  - step_uri: space://steps/aux/byoc
    config:
      byoc_config:
        image: "python:3.12-slim"
        repo: "https://github.com/org/repo"
        ref: "main"
        command: "python main.py"
```

Two worked examples, one per step type, each in a per-cluster subdir:

* **Public-image step on SkyPilot/slurm** — the `byoc` build test at
  [`aux/byoc/skypilot/test/slurm/test_skypilot_byoc.py`](aux/byoc/skypilot/test/slurm/test_skypilot_byoc.py),
  driven by its fixtures in the sibling
  [`aux/byoc/skypilot/test-data/slurm/`](aux/byoc/skypilot/test-data/slurm/). Run it with
  `make -C steps/aux/byoc/skypilot test`, which renders the Space (`make space`) first
  so the test's `space_uri` resolves. End-to-end execution needs a real SkyPilot
  cluster (see the local `make slurm-setup`).
* **Custom-image step on SkyPilot/aws** — the `eval-example` build test at
  [`eval/eval-example/skypilot/test/aws/test_skypilot_aws_eval.py`](eval/eval-example/skypilot/test/aws/test_skypilot_aws_eval.py),
  driven by its fixtures in
  [`eval/eval-example/skypilot/test-data/aws/`](eval/eval-example/skypilot/test-data/aws/). Run it with
  `make -C steps/eval/eval-example/skypilot test`, which renders the Space (`make space`) first
  so the test's `space_uri` resolves. End-to-end execution provisions a real EC2
  instance via SkyPilot, which **pulls the eval-example image from its registry** by the
  reference frozen into the step's `image_id` — so the image must be **published
  to a pullable registry first** (`make image publish-image REGISTRY=...`) and AWS
  credentials exported. (A custom-image step cannot run on the local Docker slurm
  cluster, which has no Pyxis — hence the cloud backend.) Because `eval-example` is
  not publishable, this test runs in Mode 1 only; there is no `test/steps/` copy.

Both submit their `build.yaml` through the buildtest framework; for ad-hoc runs,
submit a `build.yaml` via the `gbserver` MCP tools (see the `run-gbserver` and
`create-step` skills).

## Emitting data from a step (stdout markers)

A step's only channel back to the server is its **stdout**, which the builtin
monitors (`bash`, `docker`, `skypilot`) parse into build events. Two general
step-framework hooks are recognised — print either at the start of a line from the
step's `run:` block:

* **Register an output artifact** — bind a produced path (or `mem://` state) to a
  named build output:

  ```sh
  echo "GB_ARTIFACT_ID:<output-id> GB_ARTIFACT_PATH:<abs-path>"
  ```

* **Record step metadata** — push a runtime-generated key/value that is merged into
  the step's `StoredStepRun.metadata` and surfaced in build lineage (secret-*named*
  keys are redacted, and `userinfo@` credentials in any URL-shaped value are scrubbed,
  before emission). Use it for values only known on the remote node
  at runtime — the byoc step records the resolved git commit with it:

  ```sh
  COMMIT_SHA="$(git -C "$CODE_DIR" rev-parse HEAD 2>/dev/null || true)"
  [ -n "$COMMIT_SHA" ] && echo "GB_STEP_METADATA_KEY:commit_hash GB_STEP_METADATA_VALUE:$COMMIT_SHA"
  ```

  Metadata is kept separate from the step's declared `config` (the rendered
  `build.yaml` input) so step-produced data never mutates the configuration. The hook
  is monitor-level, so any step running under a builtin monitor gets it for free; a
  build test can assert the persisted values via `expected_steps` in its
  `buildtest.yaml` (see [Two test modes](#two-test-modes)).

### Metadata coverage and rollout

The *parse* side (the monitor markers above) is universal — every step under a
builtin monitor can emit either marker. The *emit* side, however, is **opt-in per
step**: a step records metadata only if its own `run:` block prints the marker.

- **Where it is authored.** The emit line lives in the step's **authored source**
  (`steps/<step>/<env>/step-template.yaml`). `make publish-step` renders that source
  into the released `configurations/assets/.../steps/<step>/step.yaml`, so the *same*
  line appears in both files. That pair is [source vs. release](#source-of-truth-steps-vs-configurations),
  **not** a duplicate hand-edit — only the `step-template.yaml` copy is edited; the
  asset copy is regenerated. Never hand-edit the emitted marker in the asset tree.
- **Current coverage.** Only [`aux/byoc/skypilot`](aux/byoc/skypilot/step-template.yaml)
  emits metadata today (a `commit_hash` recording the resolved git commit). Every
  other step emits nothing — the absence is expected, not a bug.
- **Asset-only steps cannot inherit it.** The ~30+ steps that exist *only* under
  `configurations/assets/.../steps/*` (no `steps/` source, so no `step-template.yaml`)
  have no template to carry the line. Adding metadata to one means either authoring
  its own emit line, or first migrating the step into `steps/` so it gains a source of
  truth. There is no central switch that turns metadata on for all steps at once.
- **Intended rollout.** Extend emission step-by-step as each step gains a value worth
  recording in lineage, preferring migration into `steps/` first. This mostly becomes
  moot once every step is sourced under `steps/`; until then, treat each step's emit
  line as its own small change.

## Two test modes

A step's build tests run in **two modes** against the **same test files** — the
`build.yaml`/`buildtest.yaml` and the test code are identical; only which Space
resolves the step differs (the `space_uri`):

* **Mode 1 — pre-publish (in the step dir).** `steps/<step>/<env>/test/<cluster>/`
  run by `make test`, resolving the step from the locally rendered
  `steps/<step>/<env>/space/` (the `test` target's `space` prerequisite renders it
  first). This is the fast authoring loop and needs nothing published. The
  fixtures' `space_uri: ../../space` points at that local Space.

  **Which image Mode 1 tests, for a custom-image step.** `make test` builds the image
  locally (`image`), but only a test on the local **Docker** environment uses that
  build (its `pull_policy` is `if-not-present`). A **SkyPilot** cluster test (aws,
  SLURM, k8s) has the remote node pull `docker:<IMAGE_REF>` from the registry, so it
  tests whatever is published under that tag. To test a change on a cluster, publish
  it first under a new or scratch tag: `make image publish-image
  IMAGE_VERSION=dev-<name>`, then `make test IMAGE_VERSION=dev-<name>`. A dev tag
  cannot be re-pushed either (the overwrite guard), so use a new one per attempt.
  `make test` **warns**, then runs the tests, when `IMAGE_REF` is already published as
  a **different** image than the one it just built (it compares the local image ID
  with the published image's config digest), or when it cannot compare them (not
  published yet, offline, a private repository), so a local edit doesn't pass
  silently against the old image. A rebuild rarely reproduces the published image
  bit for bit, so expect the warning when you test an image you did not publish. The
  comparison relies on podman image IDs and is skipped with another `DOCKER`. Pass
  `TEST_PUBLISHED=true` to skip it, and its registry query, entirely.
* **Mode 2 — post-publish (in `test/steps/`).** `make publish-step` copies the
  per-cluster build tests to `test/steps/<step>/<env>/<cluster>/` — the step dir's
  inner `test/` segment is **flattened away**, so the published tree parallels the
  step's own layout one level shallower — with their fixtures in the matching
  `test-data/steps/<step>/<env>/<cluster>/` (the repo's `test/` ↔ `test-data/`
  convention, so a test resolves its fixtures via
  [`get_test_data_dir_for`](../test/libgbtest/buildrunner/buildtest.py) in **both**
  modes with no code change). It rewrites each copied `buildtest.yaml`'s `space_uri`
  to the shared space [`configurations/spaces/local`](../configurations/spaces/local)
  (`../../../../../configurations/spaces/local`, five levels up from the fixture's
  dir), which resolves the **published** step from `configurations/assets`. These
  live under the repo's top-level `test/` tree, so they are **discoverable and
  runnable from VSCode's Test Explorer** and run in the **extended** suite, yet stay
  **out of the quick / PR selections**. They are not in `pyproject.toml`'s
  `testpaths` and are not listed by the `test-pr` target; and
  [`test/steps/conftest.py`](../test/steps/conftest.py) auto-applies the `extended`
  marker to the whole tree, so `quick-tests` (and any `not extended` selection)
  deselects them while `make extended-tests` runs them — no per-file
  `@extended_testing_only` needed on the copies. Run them **from VSCode**,
  via `make extended-tests`, or **explicitly** (`pytest test/steps/…`). Being
  real-infra tests (`skypilot_integration`, and `docker_required` per cluster), they
  still require the relevant infra — a Docker daemon / a reachable cluster — to
  actually execute rather than skip.

`make publish-step` creates the assets step and the `test/steps/` + `test-data/steps/`
copies **together**, so a committed `test/steps/<step>/<env>/` always has a matching
published step to resolve against. Only per-cluster build tests (`test/<cluster>/`
subdirs) are copied — `src/` and cluster-agnostic unit tests at `test/`'s root (e.g.
[`eval/eval-example/skypilot/test/test_eval.py`](eval/eval-example/skypilot/test/test_eval.py)) stay Mode-1
only.

### Wrapped and YAML-only fixtures

A fixture is a `test-data/<name>/` directory holding a `buildtest.yaml` (and usually its
`build.yaml`). `<name>` may be a nested path (`slurm/cpu`); a `buildtest.yaml` directly in
`test-data/`, or under a `site-env`, `__pycache__` or dot directory, is not a fixture.
`BUILDTEST_EXCLUDE` leaves fixtures out of `make buildtests` and `make test` alike.
Exactly one runner owns it:

* **Wrapped:** `test/<name>/` holds a `test_*.py`, a pytest class
  (`AbstractYamlBuildRunnerTest`) that runs the fixture. The wrapper owns it.
* **YAML-only:** no wrapper. The YAML-only runner
  ([`yaml_only_runner.py`](../test/libgbtest/buildrunner/yaml_only_runner.py)) finds it
  when pytest collects and yields one test per fixture, with id `<name>` (in Mode 2,
  the fixture's path under `test-data/steps/`). No `.py` file is written or generated:
  adding the `buildtest.yaml` is all it takes. It runs in Mode 1 (`make test`, and
  `make buildtests`), in Mode 2 (collected by
  [`test/steps/test_yaml_only_fixtures.py`](../test/steps/test_yaml_only_fixtures.py),
  so it shows in VSCode's Test Explorer and runs in `make extended-tests`), and from a
  downstream repository.

What a wrapper's decorators do, a YAML-only fixture says in its `buildtest.yaml` (fields:
[`gbtest-cli-reference.md`](../docs/cli/gbtest-cli-reference.md)):

| Wrapper | `buildtest.yaml` |
|---|---|
| `pytestmark = pytest.mark.skypilot_integration` | `markers: [skypilot_integration]` |
| `@extended_testing_only` | `extended_only: true` |
| `@pytest.mark.timeout(...)` on `test_runner` | derived from `timeout_minutes` (`* 60 + 300`) |
| a `skipif` on a key file or secret, `RUNNING_IN_CICD` | `requires: {secrets: [...], env: [...], not_in_cicd: true}` |
| `HfPushCleanupMixin` | `hf_push_cleanup: true` |

`requires` is checked when the test runs, for wrapped fixtures, YAML-only ones and
`gbtest` alike; `markers` and `extended_only` are applied by the YAML-only runner
(gbtest runs one spec explicitly and ignores them).

**Write a wrapper only for logic a `buildtest.yaml` can't express**, e.g. mergekit's
[`slurm-retry`](merge/mergekit/skypilot/test/slurm-retry/) test, which drives a retry and
checks it. Otherwise prefer a YAML-only fixture. Converting the existing thin wrappers
(a `_get_yaml_spec_dir` and a timeout, nothing else) is optional.

To run one fixture: `make buildtests-<name>`, `make test PYTEST_ARGS='-k <name>'`, the
pytest node id (`.../yaml_only_runner.py::TestYamlOnlyFixture::test_runner[<name>]`, or
`test/steps/test_yaml_only_fixtures.py::TestYamlOnlyFixture::test_runner[<path>]`), the
Test Explorer, or `gbtest test-data/<name>/buildtest.yaml` (which works for a wrapped
fixture too).

**Remote-space (IBM) build tests.** A cluster that only an IBM space defines (e.g.
BlueVela SLURM, `space://environments/skypilot/slurm/bluevela`) needs a fixture whose
`space_uri` is that remote git space, e.g.
`git+ssh://github.ibm.com/granite-dot-build/gb-test.git@gbspace-config`. Mark such a
test `pytestmark = pytest.mark.ibm`. `publish-step` copies a **remote** `space_uri`
(any `<scheme>://` URI other than `file://`, such as `git://`, `git+ssh://` or
`https://`, or the scp-like `user@host:path` form) through **unchanged**. It rewrites
only local ones: a bare path or a `file://` URI. In both modes, a remote-space test resolves
`space://steps/<name>` from the remote space, so it exercises the step that space
has, **not** your local source: publish the step to that space's assets before relying
on it.

### Custom test environments

To run a build test against an environment that isn't in the space, for example a
cluster-specific variant, put the `environment.yaml` right next to the fixture's
`build.yaml` and point the build at it with `environment_uri: file:.`:

```
test-data/<cluster>/
  build.yaml          # environment_uri: file:.
  buildtest.yaml      # space_uri: ../../space   (as for any cluster)
  environment.yaml
```

`file:.` always means the build's own directory (the copy of the folder holding
`build.yaml`), so the fixture's environment is found wherever the test runs from, in
both test modes: `make publish-step` copies the whole `test-data/<cluster>/` folder,
environment included. The step still comes from the generated space, so the test
exercises your local source.

The example is [`aux/byoc/skypilot/test-data/slurm-bluevela/`](aux/byoc/skypilot/test-data/slurm-bluevela/).
Its `build.yaml` runs on the shared BlueVela SLURM environment by default; the
`environment.yaml` beside it is a ready-made copy to edit when testing environment
changes, by switching to `environment_uri: file:.`. Notes:

* The fixture folder is what's loaded as the environment, so it must hold exactly one
  `environment.yaml`. To ship several, give each its own folder (`environments/<name>/`)
  and reference it with a relative path, `file:environments/<name>`: a relative path is
  looked up from the current directory first, then in the build's own directory.
* Start from the shared environment (`configurations/assets/environments/...`) and
  edit the copy; the shared one is unaffected. Say in its header comment where it came
  from.
* `file:` environment URIs work only on a standalone server, which `make test` uses.
* The same rule applies to a relative `file:` `step_uri`, so a fixture can also ship a
  small helper step (`file:steps/<name>`). Don't use it for the step under test: that
  should come from the generated space (`space://steps/<path>`), so the test exercises
  your rendered source.
* Write relative paths as `file:<path>`, not `file://<path>`: with two slashes the
  first segment is read as a host name.

> **Image steps: keep the published image tag and your local build in sync.** For a
> custom-image step, `make publish-step` freezes a concrete image reference into the
> committed `step.yaml` — with the default `IMAGE_VERSION` (git short SHA) that tag is
> the commit `publish-step` ran at, and it goes stale on the next commit. A Mode-2 test
> whose environment uses `pull_policy: if-not-present` (i.e. a local Docker
> environment test) then resolves **only** when a local image at that exact tag
> exists; otherwise the
> launcher tries to pull the (often placeholder) registry and fails. Before running
> such a committed Mode-2 test, rebuild **and** re-publish at the current commit
> (`make -C steps/<step>/<env> image publish-step`) so both sides agree — or pin a stable
> `IMAGE_VERSION` (e.g. `IMAGE_VERSION=local`) on both the build and the publish-step so the
> committed assets don't drift. Mode 1 (`make test`) is immune: it builds and renders
> at HEAD together. Public-image steps (e.g. byoc) have no such coupling.

## Running a step's build tests from another repository

A repository with its own cluster (one whose environment can't be committed here) can
run a step's build tests against it. It includes granite.build as a git submodule and
mirrors the step's directory. Each of its tests is a complete fixture of its own, a
[custom test environment](#custom-test-environments): a `build.yaml` copied from the
upstream fixture and then owned downstream (edit it to fit your cluster, and let it
diverge from the upstream one when your test needs to), its `environment.yaml`
(`environment_uri: file:.`), and a `buildtest.yaml`. The step under test still comes
from granite.build, through `space_uri`.

```
<downstream repo>/
  granite.build/                               # the submodule
  steps/aux/byoc/skypilot/Makefile
  steps/aux/byoc/skypilot/test-data/mycluster/
    build.yaml                                 # from upstream test-data/slurm-bluevela/; environment_uri: file:.
    buildtest.yaml
    environment.yaml                           # your environment
```

`steps/aux/byoc/skypilot/Makefile`:

```make
GB_ROOT := $(abspath ../../../../granite.build)
export GB_CHECKOUT := $(GB_ROOT)
include $(GB_ROOT)/steps/downstream.mk
```

`test-data/mycluster/buildtest.yaml`:

```yaml
# The published step under test, at the submodule's commit.
space_uri: ${GB_CHECKOUT}/configurations/spaces/local
requires:
  secrets: [MY_CLUSTER_SSH_KEY]   # the IdentityKey your environment.yaml names
targets: [byoc-run]
target_expectations:              # what this cluster runs (e.g. a separate hfpull step)
  - target_name: byoc-run
    step_count: 1
    input_artifact_count: 1
    output_artifact_count: 1
timeout_minutes: 30
tests: [runner]
simulate_step_failure: false
```

Then `make -C steps/aux/byoc/skypilot buildtests` (or `buildtests-mycluster`). How it fits
together:

* **`${VAR}` and `~`** are expanded in `space_uri` and `build_yaml`, so the paths follow
  wherever the submodule (or a local checkout, `GB_CHECKOUT=~/granite.build`) is. An
  unset variable is an error.
* **Which step is tested:** `configurations/spaces/local` resolves the **published** step
  at the submodule's commit. To test the step's source instead, run `make -C
  $(GB_ROOT)/steps/aux/byoc/skypilot space` first and point `space_uri` at its
  `space/`.
* **The copied `build.yaml` doesn't follow upstream.** When the step changes (a config
  key renamed, a new required input), the downstream test fails and its `build.yaml` is
  updated by hand. Compare it with the upstream fixture to see what changed.
* **Requirements and skips:** an unmet `requires` skips the test with a reason, and
  `make buildtests` fails a run in which every test skipped, so a CI job can't pass
  without building anything (`BUILDTEST_ALLOW_SKIPS=true` accepts it).
* **Variables and targets** are listed in [`downstream.mk`](downstream.mk)'s header.
  `common.mk`'s own targets (`space`, `publish-step`, `test`, ...) need a step's source
  tree and aren't available downstream.

## Generated artifacts and drift

`make publish-step` writes **three committed trees derived from the step's source** under
`steps/<step>/<env>/` (its `step-template.yaml`, `src/`, `USAGE.md`, and per-cluster
`test/`+`test-data/`):

1. the assets step — `configurations/assets/environments/<env>/steps/<name>/`
   (`step.yaml` + bundled `src/` + `README.md` copied from `USAGE.md`);
2. the Mode-2 tests — `test/steps/<name>/<env>/<cluster>/`;
3. their fixtures — `test-data/steps/<name>/<env>/<cluster>/`.

These are **generated, not hand-edited** — edit the source under `steps/<step>/<env>/`
and re-run `make publish-step`, then commit the regenerated trees. Nothing in the build
re-publishes automatically, so a source edit that isn't followed by `make publish-step`
leaves the committed copies stale.

Run **`make check-published`** to catch that drift: it re-renders `publish-step` into a
temp dir and diffs it against the three committed trees, exiting non-zero if they
differ. It re-renders image steps with the image reference **already committed** in
`step.yaml`, so a routine `IMAGE_VERSION` (git-SHA) bump alone is *not* flagged — only a
genuine template/`src/`/test change that was never re-published (contrast the
image-tag coupling note above). It is not wired into CI; run it locally after editing a
step's source, or add it to a pre-commit / CI check if you want the guarantee enforced.

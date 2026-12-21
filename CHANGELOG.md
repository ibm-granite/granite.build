# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`/licenses` in the published images (#948)**: every image published to
  `quay.io/granitebuild` (the step images, the eval bases and the autotunex CUDA base)
  carries `/licenses` with the project `LICENSE`, a `NOTICE` that collects the notice files
  its packages ship, a `THIRD_PARTY_LICENSES.md` generated at build time from a Syft scan
  (same pin as the attached SBOM) and an `EXTRA_NOTICES.md` for what the scan cannot see, and
  sets `LABEL org.opencontainers.image.licenses="Apache-2.0"`. Each Dockerfile's last step
  writes it (`steps/scripts/image-support/finalize-image.sh`, passed to the build as the
  `image-support` build context); see "Licenses in images" in `steps/README.md`. Images get
  it as they are rebuilt and republished.
- **`recipes/post-training/` (part of #943)**: four model-agnostic SLURM recipes. `sft`
  trains with `openinstruct-sft` and can evaluate step or epoch rungs while training
  continues; `sft-eval` evaluates a Hub model, a model directory or an earlier run's rungs;
  `rl` runs GRPO with `openinstruct-rl` against the `rm-server` and, for IFRL, the
  `code-server` SERVICE steps, and tears both down; `rl-eval` evaluates RL checkpoints. A
  build is the recipe's `parameters.yaml` plus `--param-file` layers (site, model, eval
  catalog, task, smoke), each key in exactly one layer. `OUTPUT_ROOT` is required and new
  per run. Each recipe ends in an `eval-results` target that fails unless every eval left a
  result. The eval catalog moves here from `recipes/granite4-350m/eval-catalog.yaml`.
- **`openinstruct-rl` step (#734)**, `space://steps/train/openinstruct-rl`: GRPO with upstream
  Open-Instruct `grpo_fast` at a pinned commit, in a sibling image of `openinstruct-sft`
  (`quay.io/granitebuild/steps/train/openinstruct-rl/skypilot:<version>`). Build-time patches
  add reward-model verifiers, a chat-template file, full flag names only, and both
  servers' bearer tokens. The run script converts native or fork-format data, registers
  HF-format rungs mid-run and finalizes the model. Build test on SLURM.
- **`rm-server` and `code-server` steps**, `space://steps/serve/{rm-server,code-server}`: SLURM
  SERVICE steps that publish their URL as a `mem://` value for consumers to bind, with a
  `max_lifetime_seconds` backstop. Both servers require a bearer token, which each writes to
  a 0600 file on shared storage and publishes as an output for the trainer to bind (the
  rm-server's file name is random, so two rm-servers of one build keep their own). On a
  timeout, the stop file, a signal or the server's own exit, the server's process group
  gets TERM, then KILL after `SERVICE_KILL_GRACE` seconds. Build tests on SLURM.

- **`olmes` eval family (#1010)**, `space://steps/eval/olmes`: a bridge to upstream OLMES at a
  pinned commit, in a hash-locked side venv and its own GPU image. It runs MultiPL-E (sh, cpp,
  java, js, rs), deepmind-math, gsm-symbolic, minerva-math and cruxeval. minerva-math runs here
  because lm-eval's `minerva_math` needs antlr4 4.11 and the shared lock pins 4.9.3; cruxeval
  runs here because lm-eval gates its code execution as unsafe. Recipes
  `recipes/evals/olmes/{multipl-e-*,deepmind-math,gsm-symbolic,minerva-math,cruxeval}`.
- **BigCodeBench in the nemoskills images (#1010)**: `benchmark: bigcodebench` grades in the
  nemoskills images, so no separate BigCodeBench server or URL binding is needed. The dataset
  is pinned by the step's top-level `dataset` / `dataset_revision`.
- **SALAD-Bench in the judged family (#1010)**: `salad` and `salad-refusal`, recipe
  `recipes/evals/judged/salad-bench`.
- **ifeval in the lmeval image (#1010)**: `langdetect` and `immutabledict` are installed only in
  the lmeval image, from a hash-locked `lmeval/ifeval-requirements.txt` (`--no-deps`), so the
  shared lock and the base images are unchanged. The image bakes nltk's `punkt_tab`, so
  ifeval runs offline.
- **`recipes/granite4-350m/eval-catalog.yaml` (#1010, part of #943)**: the 27 evals the
  post-training recipes run, each with its family step, benchmark id, options and a
  `ready` / `verify` status, plus the named sets `code-eval`, `general-eval`, `math-eval`,
  `safety-eval`, `multilingual-eval`, `bfcl` and `full-eval`. `olmes-gsm-symbolic`
  (CC-BY-NC-ND-4.0 data) is opt-in only, in `opt-in-noncommercial`, not in `math-eval` or
  `full-eval`.
- **Gated datasets and models in `steps/eval/README.md` (#1010)**: Hugging Face authorizes the
  account that owns `HF_TOKEN`, not the user the step runs as; fine-grained tokens need the
  gated-repositories read permission.

- **`recipes/evals/README.md` (#772)**: the eval recipes' group README, which
  `recipes/README.md` says each group has. It covers what the 71 recipes are (one per
  benchmark, 11 families, each running the family's `space://steps/eval/<family>` step
  on the templated `skypilot-slurm` environment), the setup (render the environment,
  start gbserver on a space defining `SKYPILOT_SLURM_ENVIRONMENT_URI`, add the space
  secrets the recipes read, listed by name), where the site values come from (the
  environment and its variables, with the `--param` overrides; no site file), the
  per-run parameters every recipe needs (`OUTPUT_ROOT`; multi-challenge's
  `SCORE_REMOTE_HOST` / `GENERATION_PATH` for its local-scoring builds), a running
  example with `LIMIT` for a quick functional check, and the full recipe table by
  family with each family's notes.

- **Native-LSF environment template and `command` step (#915)**: a template for the native
  `type: Lsf` environment, `configurations/templates/environments/lsf/`, joins the SkyPilot ones.
  `make templated-envs ENV_PARAMS_DIR=<dir>` renders it from `<dir>/lsf.yaml` (start from its
  `example-parameters.yaml`) into `space://home/environments/lsf`. It covers the workspace, SSH
  login nodes (the key by space secret name), retry, the env-wide `config.lsf.bsub` defaults
  (queue, jobs group, extra flags, functional ID, user mapping file),
  `config.workload.python_env.env_dirs`, and hf and s3 pulls into shared-storage caches, and
  renders `QUEUE` and `GPU_MODEL` as environment `variables:`. `Lsf` also gets the builtin
  `command` step (`space://steps/command`, a bsub job that fails the step on any non-zero exit;
  retry of transient LSF errors is on by default, and the job asks for 1 CPU), and
  the native-LSF build test moved back from the internal repo as
  `test/integration/standalone/buildrunner/lsf/test_1step.py` (moved there by #957), on that step
  and the template. It skips until the environment is rendered. The step-URI resolution unit test
  now also checks the templated-environment buildrunner integration fixtures. Work in progress: none of it has run on an LSF cluster yet
  (#916).

- **Environment variables (#905)**: an `environment.yaml` may define top-level `variables:`
  (string values, like a space's), and a build's step `config` references them as
  `{{ environment.variables.NAME }}`, for example
  `zone: "{{ environment.variables.CPU_PARTITION }}"` or
  `accelerators: "{{ environment.variables.GPU_TYPE }}:2"`. That lets a build file name site
  values without hard-coding them, so it runs on any environment that defines the same names.
  They are rendered with the rest of the step config, not in URIs or the environment's own
  `config:`. A reference to a name the environment doesn't define fails the target before launch,
  naming the variable and the environment. References in `{{ … }}` and in `{% … %}` tags (such as
  `{% if %}`) are checked; one guarded by a `| default(...)` fallback or an `is defined` test is
  not. The values of the variables a target's steps reference, in build.yaml or step.yaml, are
  part of its reuse hash, so changing one in the environment re-runs the target rather than
  reusing an earlier result. See
  [Environment variables](docs/environments/README.md#environment-variables).
- **The undefined-space-variable check accepts guarded references (#905)**: it shares the
  environment check's scanner, so a URI's `{{ space.variables.X | default('y') }}`, or a
  reference tested with `is defined`, is no longer reported when the space lacks `X`: the render
  uses the fallback. References in `{% … %}` tags are still reported, as before.
- **The `skypilot-slurm` template renders `variables:` (#905)**: `GPU_PARTITION`,
  `CPU_PARTITION` and `GPU_TYPE`, for build files to reference. `GPU_TYPE` is a new, required
  parameter: the GPU model the GPU partition schedules (matching `GPU_CONSTRAINT`, e.g. `A100`).
  **Upgrade:** add `GPU_TYPE` to your `skypilot-slurm.yaml` parameter file before re-running
  `make templated-envs`, which otherwise fails naming it.
- **SLURM build tests for the distill steps and hf-export (#945)**: in each of
  `steps/train/distill/{data-prep,logit-distill,student-sft,teacher-divergence,
  tokenizer-align}` and `steps/aux/hf-export`, a `skypilot/test/slurm-templated/`
  build test (with `skypilot/test-data/slurm-templated/` fixtures, published under
  `test/steps/` and `test-data/steps/`) is the tested path; the `lsf` subtype and
  its LSF build test were removed (SkyPilot-LSF support was removed in #942). The
  SkyPilot-LSF `sft-smoke` recipe (`recipes/granite4-350m/lsf/sft-smoke/`) was removed
  with it; `recipes/distill/distill` is its SLURM counterpart, running the same
  data-prep → tokenizer-align → student-sft chain. Marked `ibm` and extended-only; skips on CI and until the `skypilot-slurm`
  templated environment is rendered with `make templated-envs`. The fixtures mount the granite-4.0
  `granite_4_role_generation.jinja` template as a SkyPilot `file_mounts` source
  and name it in `align_config.chat_template`, so the retagged student carries
  a real `{% generation %}` template and `data-prep`'s corpus job can derive
  assistant masks from it. The template is the single copy in
  `steps/train/distill/tokenizer-align/skypilot/test-data/`, handed to the
  launcher at run time via a `__GBTEST_REPO_ROOT__` placeholder resolved by
  `test/libgbtest/buildrunner/buildtest.py` (`_run_build_test`) via
  `test/libgbtest/fixture_render.py`; no image is involved. The five fixtures
  that use a dataset (data-prep, teacher-divergence, student-sft, logit-distill
  and hf-export) pull `HuggingFaceTB/everyday-conversations-llama3.1-2k` (#836):
  its `messages` column is already in data-prep's format (string
  `role`/`content`), it is small (2.2 MB of Parquet) and it is Apache-2.0. The
  Hub dataset is a directory of Parquet files, but
  `data-prep`'s `--dataset` only reads a `.jsonl` file, so each fixture has a
  `dataset-jsonl` target that runs `space://steps/command` on the CPU partition
  (using the data-prep CPU image
  `quay.io/granitebuild/steps/train/distill/images/cpu:7c39c59a` and
  `/stage/.venv/bin/python` with pandas/pyarrow) to convert
  `data/train_sft-00000-of-00001.parquet` into a `.jsonl` file of
  `{"messages": [...]}`; the `corpus` target binds that file.
- **The SLURM build tests run on any site's templated environment (#905, part of #876)**: the
  SLURM step build tests, the `slurm_bluevela` integration fixtures and the autotunex smoke test
  no longer name BlueVela's partitions or GPU. A CPU-only target sets
  `zone: "{{ environment.variables.CPU_PARTITION }}"`, a GPU target sets no zone (the
  environment's GPU partition applies) and requests
  `accelerators: "{{ environment.variables.GPU_TYPE }}:<count>"`. A unit test keeps literal
  zones and accelerators out of them.
- **gbcli** — CLI client added to the monorepo under `src/gbcli/`, with entry points `gb`, `gbcli`, `llmbuild`, `llmb`, `lamb`
- Standalone mode — all-in-one server with SQLite storage and thread-based execution
- Docker environment — run build steps in containers with GPU support
- Bash environment — run build steps as local processes (macOS/Linux)
- Kubernetes environment — run build steps as K8s jobs
- RunPod environment (beta) — run build steps on RunPod GPU instances
- SkyPilot/AWS environment (beta) — run build steps on cloud instances via SkyPilot
- HuggingFace Hub integration — download models and datasets via `hf://` URIs
- REST API — FastAPI-based build management at `/api/v1`
- Pipeline orchestration — multi-step builds defined in `build.yaml`
- Built-in steps: `gbstep`, `hfpull`, `hfpush`, `cosrclone`
- **`openinstruct-sft` step (#229)**, `space://steps/train/openinstruct-sft`: SFT with upstream
  Open-Instruct `finetune.py` (v0.3.0, accelerate + DeepSpeed) on any SkyPilot endpoint, single
  node, with ClearML tracking (`auto` when `CLEARML_API_*` creds are present). Custom image
  `quay.io/granitebuild/steps/train/openinstruct-sft/skypilot:<version>`. Build tests on
  skypilot/aws and BlueVela SLURM. On SLURM the image is cached as a shared `.sqsh` by
  `slurm_image_cache`. The legacy hand-authored `space://steps/openinstruct-sft` assets (LSF, aws)
  and the granite4-350m recipes that use them are unchanged; moving those recipes over is a
  follow-up, #569 (they need pre-tokenized `--tokenized_data` input, which only the IBM
  fork's `finetune.py` has).
- **`hf-peft-sft` step (#585)**, `space://steps/train/hf-peft-sft`: LoRA, QLoRA and aLoRA
  supervised fine-tuning with Hugging Face PEFT 0.21.2 and TRL 1.17.1 `SFTTrainer` on any
  SkyPilot endpoint, single node, DDP or FSDP / DeepSpeed ZeRO-3 sharding, ClearML tracking
  (`auto` when `CLEARML_API_*` creds are present). Registers the PEFT adapter (not a merged
  model). Custom image `quay.io/granitebuild/steps/train/hf-peft-sft/skypilot:peft-v0.21.2-6`
  (torch 2.15.0 / CUDA 13.2) with a fully hashed dependency lock. Build tests on skypilot/aws
  (QLoRA, aLoRA) and BlueVela SLURM (LoRA/FSDP, QLoRA/DeepSpeed).
- **`mergekit` step (#238)**, `space://steps/merge/mergekit`, in a new `merge` category: one
  MergeKit (`mergekit-yaml`, v0.1.5, LGPL-3.0) merge on any SkyPilot endpoint, single node, on
  the CPU unless GPUs are requested. Public image: `setup` installs `mergekit==<mergekit_version>`
  with uv, as data-designer does, or `mk_image` provides it. `merge_config` is MergeKit's
  own recipe, passed through unchanged except that a model reference naming a bound input
  (`model_1`–`model_4`, `base_model`) gets the staged path. Hugging Face ids and node paths
  pass through, so MergeKit fetches them itself. An inline Jinja `chat_template` needs
  `{% raw %}`, because gbserver renders config strings. `args` takes further
  `mergekit-yaml` flags. Config errors fail at step creation. Because MergeKit reports a
  failed tokenizer copy as success, the step checks the merged output (tensors, tokenizer,
  requested chat template) before registering it. Build tests on local SLURM and local
  kind run MergeKit's `gradient-slerp` example on SmolLM2-135M + -Instruct, and
  `make test-mergekit` runs the real-MergeKit tests in a separate venv.
- **`fms-hf-tuning` step (#231)**, `space://steps/train/fms-hf-tuning`: full fine-tuning, LoRA and
  aLoRA with foundation-model-stack/fms-hf-tuning 3.2.2 (`tuning.sft_trainer`) on any SkyPilot
  endpoint, single node, DDP or FSDP (fms-hf-tuning's FSDP1 defaults), ClearML tracking (`auto`
  when `CLEARML_API_*` creds are present). Training data from a bound dataset, an HF id, or an
  fms-hf-tuning `data_config`; `args` is fms-hf-tuning's JSON config, checked against its own
  parser on the node before training starts. Registers the full model or the adapter. Custom
  image `quay.io/granitebuild/steps/train/fms-hf-tuning/skypilot:fms-v3.2.2-5` (torch 2.8.0 /
  CUDA 12.8, transformers 4.55.4 with the CVE-2026-5241 fix backported, flash-attn 2.8.3) with a
  fully hashed lock. Build tests on skypilot/aws (full, aLoRA) and BlueVela SLURM (LoRA/FSDP,
  full/FSDP with `data_config`). K8s, SkyPilot-K8s and LSF are follow-ups.
- **`make publish-image` refuses to overwrite an existing image tag (#229).** A tag must keep
  pointing at one image, and SLURM's `slurm_image_cache` keys its `.sqsh` by tag, so a re-pushed
  tag never reached it. `publish-image` now checks the registry first and pushes only a new tag;
  it also refuses when the check cannot tell. Bump `IMAGE_VERSION`, or pass
  `PUBLISH_OVERWRITE=true` to replace a tag on purpose. The check is the new
  `steps/scripts/registry-tag-status.sh` (`skopeo` when installed, else the registry's v2 API).
- **`make test` warns when it would test an outdated published image (#229).** A custom-image
  step's SkyPilot build tests pull the published `IMAGE_REF`, not the local build, so with a
  pinned `IMAGE_VERSION` a Dockerfile edit passed silently against the old image. `make test` now
  compares the local image ID with the published image's config digest (podman only) and prints a
  warning when they differ or can't be compared, then runs the tests. To test a change on a
  cluster, publish it under a new (or scratch) `IMAGE_VERSION` first; `TEST_PUBLISHED=true` skips
  the check and its registry query.
- **The registry checks read a stored `podman login` (#229).** `steps/scripts/registry-tag-status.sh`
  uses `REGISTRY_USER`/`REGISTRY_PASSWORD` when set, else the `podman login` in
  `$REGISTRY_AUTH_FILE` or `~/.config/containers/auth.json`, so a step's first publish to quay.io
  (which answers an anonymous check of a missing repository with 401) works after a plain
  `podman login`.

- **granite-evals** — benchmark evaluation suite: 58 curated benchmarks across 11 harness
  families (bfcl, bird, ifbench, judged, lmeval, mcpmark, nemoskills, officeqa, swebench, tau,
  tbench), plus a generic bridge id in six of them (`lm-eval`, `nemoskills`, `tau3`, `mcpmark`,
  `swebench`, `terminal-bench`) that runs any benchmark of its kind the family's pinned harness
  knows, selected by the recipe's options. One image (GPU, plus CPU for the eight families that
  split generate from score) and one sourced step per family under `steps/eval/`, with 71
  dispatch recipes under `recipes/evals/` that split GPU generate from CPU score. No benchmark
  data is committed: dataset pins live in `steps/eval/VENDORED.md` and are fetched at run or
  image-build time (#460, #586).
- **`bfcl-v3` benchmark (#237)** in the bfcl eval family (`space://steps/eval/bfcl`,
  `benchmark: bfcl-v3`): the BFCL v3 leaderboard's own harness, data and Overall formula,
  `bfcl-eval==2025.8.6.2` (the last v3 release: 17 categories, 4,441 entries). It runs from a
  hash-locked side venv, `/opt/bfcl-v3`, in both bfcl images, because v3 and v4 are one
  distribution at conflicting pins, with the same GPU generate / CPU score split as `bfcl-v4`.
  `--option handler=` picks the request format: `fc` (the default: the checkpoint's chat
  template and vLLM's tool parser, as `bfcl-v4`) or `legacy-granite` (BFCL prompt mode with
  the Granite 4.0 prompt format; with `temperature=0.001` it reproduces the granite-4.0-micro
  and granite-4.0-h-small model cards' BFCL v3 numbers within 0.4 points). Recipe
  `recipes/evals/bfcl/bfcl-v3`; the SLURM build test covers both handlers.
- **Shared base images for the eval families** — `steps/eval/images/base/{gpu,cpu}`
  (`make -C steps/eval images-base REGISTRY=...`): what every family image installs
  anyway, carried once so a family rebuild stops reinstalling it (~9 GB on GPU). Both
  bases carry the core's dependencies in the harness venv. The GPU base also carries
  vLLM 0.33.0 in a virtualenv of its own, `/opt/vllm/.venv`, resolved from
  `images/base/vllm/{pyproject.toml,uv.lock}` at the distill GPU image's torch,
  transformers and tokenizers versions: vLLM >= 0.32 cannot share an environment with
  the harnesses (its `mcp` and `filelock` floors clash with nemo-skills' and
  bfcl-eval's pins). Its binary is exposed as `GRANITE_EVALS_VLLM` rather than on
  `PATH`. Both venvs are built in one `RUN` from one shared uv cache with
  `UV_LINK_MODE=hardlink`, so a package both install is stored once. The bases are
  gated like the family images (`scan-deps` covers both locks) and labelled with a
  lock hash (`org.granitebuild.eval-lock-sha256`) and `org.granitebuild.vllm-version`;
  a build with an empty lock hash is refused. `test/unit/asset/test_eval_base_shared_set.py`
  compares each family's resolution with the base's for linux/amd64 and CPython 3.12,
  and checks the vLLM lock against the version label and the distill stack; CI installs
  a pinned uv to run it. The families build on the bases from the vLLM raise (#768)
  onward. The bases are published with SBOMs like the family images
  (`publish-image-base-gpu|cpu` / `sbom-image-base-gpu|cpu`, `publish-images-base`
  with `fleet-push`), and the license audit in `docs/dependency-licenses.md` covers
  them.

- **`single_node` step flag (#651)** — `environment_configs.Skypilot.single_node: true` makes
  gbserver resolve `num_nodes` from every layer the launch reads (`compute_config`, the step's
  launcher config, the build's `launcher_config`) and fail the step at creation unless it is 1.
  Other environments refuse the flag. The SkyPilot `openinstruct-sft`, `hf-peft-sft`, `nemo-rl`,
  `fm-tune`, `fms-hf-tuning` and `mergekit` steps use it instead of their own Jinja `num_nodes`
  checks: they now accept exactly what gbserver parses as 1 (hf-peft-sft newly accepts `"01"`);
  only the count the launch would use matters, so a `compute_config.num_nodes: 2` overridden by
  a build `launcher_config.num_nodes: 1` now passes; and nemo-rl newly checks the build's
  `launcher_config.num_nodes`. `gb step describe` shows the flag.
- **`num_nodes` parsing (#651)** — for every SkyPilot step, a boolean `num_nodes` (`true` used
  to count as one node) is now refused, and a malformed count fails at step creation, with an
  error that names the key it came from (`compute_config.num_nodes`,
  `launchers.<name>.config.num_nodes` or `launcher_config.num_nodes`).
- **Stateless SSO login for the CLI (#723).** `gb auth login --sso` receives the provider's
  browser redirect on a local listener, `http://127.0.0.1:48731/callback` (`--redirect-port`
  overrides the port). `gb auth login --sso --remote` is for a CLI that can't receive that
  redirect, e.g. over SSH: sign in on any device and paste the verification code shown. Both use
  new gbserver endpoints, `/api/v1/auth/oidc/{authorize,token,remote-callback}`, which keep no
  login state, so any worker or replica can serve them. **Operators:** register
  `http://127.0.0.1:48731/callback` and `https://<gbserver-host>/api/v1/auth/oidc/remote-callback`
  as redirect URIs with the SSO provider, and deploy the server before the CLI: the new CLI
  can't log in to an older gbserver, and says so before opening the browser. An older CLI
  still works with a new gbserver, through the legacy endpoints, which still need a single
  rest-server worker.
- **Templated environments (#875, #879)**: site-specific environments are no longer committed.
  The repo ships templates in `configurations/templates/environments/<name>/`
  (`skypilot-slurm`, `skypilot-lsf`), and each developer renders their own from parameter files
  they keep elsewhere, with `make templated-envs ENV_PARAMS_DIR=<dir>`. The result goes into
  `$GB_HOME/configurations/assets/home/environments/<name>/` (#886), where builds use it as
  `space://home/environments/<name>`. Build tests on a missing environment skip, saying how to
  render it. See `configurations/templates/environments/README.md`.
- **`$GB_HOME` token in a space's `base_uris` (#879)**: a `file://` base may start with
  `$GB_HOME`, which gbserver expands to the absolute GB home (`$GB_HOME_DIR`, or
  `~/.granite.build`). It works only in local (`file://`) spaces: a git- or
  db-backed space and `gbserver space-snapshot` refuse it. The in-repo spaces use it to reach the templated
  environments. See `docs/spaces/README.md`.

### Changed

- **Breaking: the published step images no longer contain uv (#948).** uv is bind-mounted
  into the build steps that run it and is not copied into any image published to
  `quay.io/granitebuild`, so `uv` (and `uvx`) in a container from a newer tag fails with
  "command not found". A job that needs uv in the container installs it first. In the repo,
  the openinstruct `make scan-image` targets list the venv's packages with
  `steps/train/shared/venv_freeze.py`, the in-image `uv pip check` tests mount the
  Dockerfile's uv image, and the distill `make test-in-image` installs pytest on the host.
- **The distill recipes' benchmark evals run on the `steps/eval` families (#1062)**:
  `recipes/distill/distill` and `distill-eval` read the post-training eval catalog
  (`--param-file recipes/post-training/eval-catalog.yaml`) instead of their own sage list,
  so the eval and export targets no longer call the sage-eval, sage-export, bfcl-eval,
  bfcl-export and combined-export steps #1044 removed. Each rung gets
  `eval-<entry>-ck<N>` targets and a `results-ck<N>` check bound to that rung's evals
  alone, and `results-combined` tabulates every rung. `SCREEN_EVALS`, `FULL_EVAL_RUNGS`
  and `EVALS` take catalog entry and set names; `FULL_EVAL_SET` (default `full-eval`)
  replaces `EVAL_CATEGORIES`. `distill-eval` writes under
  `WORKDIR_ROOT/RUN_NAME/<build id>`, so `RERUN_TAG` and `EXPERIMENT` are gone, as are the
  site keys `EVAL_IMAGE_REGISTRY`, `EXPORT_PARTITION`, `OE_EVAL_BCB_API_URL` and the sage
  and BFCL output roots. Scores are not comparable with the earlier suite's.
- **Helm chart: neutral names (#984)** (breaking). To upgrade a release:
  - The database CA certificate is optional: set `secrets.dbCaCertKey` to its key (was
    `ibm-cloud-databases.cert`) to keep it, and `GBSERVER_RABBITMQ_TLS_VERIFY: /app/<key>` if
    RabbitMQ uses that CA.
  - Rename the secret key `ris3-kube-config` to `runner-kube-config`.
  - Workload clusters: before upgrading, `kubectl annotate pvc gb-afm-read-write
    gb-afm-read-only helm.sh/resource-policy=keep`, or the upgrade deletes them. To keep
    managing the first, set `pvcs.workloadReadWrite.enable: true` and `name: gb-afm-read-write`.
- **HF-push build tests need `GBTEST_HF_PUSH_ORG`**: build tests that push datasets to the
  Hugging Face Hub no longer default their target org to a fixed one in the repo. The
  `GBTEST_HF_PUSH_ORG` environment variable is now required to run them, and they skip with a
  reason naming it when it is unset, so they no longer push to an org baked into the public
  repo. (The AWS build tests are unchanged: they push to the test account's own
  `granite-build-test` user namespace, which their HF token owns.)
  The fixtures that pushed to a fixed org name it with the per-run `__GBTEST_HF_PUSH_ORG__` /
  `__GBTEST_HF_PUSH_RUN__` placeholders instead, and the nightly workflow passes the org as a
  repository variable. Set it locally to an org or user your `HF_TOKEN` can write.
- **`test/integration/standalone/` is flattened into `test/integration/` (#975).** With the `ibm/`
  tree gone (#962), the `standalone/` level no longer separated anything, so `api/`,
  `buildrunner/`, `buildwatcher/`, `lineage/`, `node_health/` and `utils/` now sit directly under
  `test/integration/`, and their fixtures moved from `test-data/integration/standalone/` to
  `test-data/integration/`. Update any local test paths, e.g.
  `make py-test ARGS=test/integration/buildrunner/bash`. `test/unit/standalone/` and
  `test/e2e/standalone/` are unchanged.
- **Breaking: `/files` folders come from a resolver plugin (#1031).** A folder's path and
  POSIX group were fixed: `<GBSERVER_FILES_BASE>/<folder>` (default `/proj`) and
  `proj_<folder>`. A `FolderResolver` registered in the
  `gbserver.environment_files_resolvers` entry-point group under the environment's name now
  maps them (see [Plugins](docs/plugins/README.md#files-folder-resolvers)); with none, every
  folder is the uniform 404. A server that sees no resolver for its files environment logs a
  warning once. `files_base` (`GBSERVER_FILES_BASE`) is removed. **Upgrade:** a deployment
  serving `/files` must install a resolver for its `GBSERVER_FILES_ENVIRONMENT`.
- **The `granite4-350m/lsf` recipes default `CLUSTER` to `mycluster` (#888)**: their
  `parameters.yaml` files named a site's cluster. A run that relied on that default now asks for
  a cluster named `mycluster` and fails at launch: pass `--param CLUSTER=<your-cluster>` (for
  `rl-checkpoint-eval`, to `generate_build.py`).
- **The `dpk-tok-image` SLURM build test takes its image from `GBTEST_DPK_TOKENIZATION_IMAGE`
  (#986)**: it pulled a DPK tokenization image from a private registry, so it failed outside
  IBM. The fixture now names a placeholder that the test fills in, and the test skips when the
  variable is unset. Build the `Dockerfile` beside the fixture (public
  `data-prep-toolkit-transforms[tokenization2arrow]==1.1.8`), push it to a registry the
  cluster's nodes can pull from, and set the variable to it (the test module's docstring has
  the commands). A build test now stops before launch when its `build.yaml` still holds a
  `__GBTEST_<NAME>__` placeholder, e.g. when the `gbtest` CLI runs a fixture whose test class
  fills one in.
- **Site-identifying values replaced with neutral ones (#1019)**: shared paths, project, group
  and partition names, and the cluster user left in docs, test fixtures, recipes, the
  `skypilot-lsf` template steps and the step READMEs after #956 are now placeholders (`/shared/...`,
  `gpu`, `my-user`). The `granite4-350m/lsf` recipes' parameter paths are now neutral
  `/shared/gb/...` paths that exist on no cluster: override them for your site.
  `scripts/slurm/gbfind.sh` and `gbmeta.sh` default `GB_BUILDS_ROOT` to `/shared/gb/builds`:
  set it to your site's build tree.
- **UI backend LLM endpoint style is configured, not inferred from the hostname (#996)**:
  `LLMClient` no longer switches its auth header and URL layout on a hostname match.
  `GB_UI_LLM_API_KEY_HEADER` (default `Authorization`, sent as `Bearer <key>`; any other
  name sends the bare key) and `GB_UI_LLM_URL_LAYOUT` (`openai`, the default, or
  `slug-prefixed` for `<base_url>/<slug>/v1/chat/completions`) set them. The API key is now
  optional: the base URL alone enables AI analysis and chat, and an empty key sends no auth
  header. Under `openai` the model name is sent unchanged, so `name:tag` is no longer split
  as `slug:name`. `GB_UI_CHAT_LLM_API_KEY` and the new `GB_UI_CHAT_LLM_API_KEY_HEADER` /
  `_URL_LAYOUT` follow their `GB_UI_LLM_*` counterparts only while `GB_UI_CHAT_LLM_BASE_URL`
  is unset, so a separate chat endpoint never receives the analysis key. **Breaking** for a
  deployment that relied on the hostname match (set both settings) or that gave chat its own
  base URL but no key (set `GB_UI_CHAT_LLM_API_KEY`). Also **Breaking**, since the key is
  optional: with `GB_UI_LLM_BASE_URL` set but no key, AI analysis now calls the endpoint
  (clearing the key no longer disables it: unset the URL or set
  `GB_UI_AI_ANALYSIS_ENABLED=false`), and with `GB_UI_CHAT_PROVIDER` unset, chat now picks
  that endpoint over Anthropic (set `GB_UI_CHAT_PROVIDER=anthropic` to keep Claude).
- **Breaking: no registry is built in for the platform images (#992).** granite.build
  publishes no gbserver or monitoring-sidecar image; a deployment pushes its own with
  `make publish-image publish-sidecar-image REGISTRY=<registry>/<namespace>` (these replace
  `publish-icr`, `publish-test-images-icr` and `ibmcloud-cr-login`). The gbstep sidecar image
  is `gb-sidecar-monitoring` beside `GBSERVER_IMAGE_REPOSITORY` (`quay.io/my-org/gbserver` →
  `quay.io/my-org/gb-sidecar-monitoring`), tagged `GBSERVER_SIDECAR_MONITORING_IMAGE_TAG`, in
  place of a built-in private-registry path: with `GBSERVER_IMAGE_REPOSITORY` unset, a k8s
  step with a `sidecar_monitor` or `event_monitor` fails at render, and a custom chart that
  reads `.Values.k8s.monitoring_sidecar_image` gets an empty image. A
  `GBSERVER_IMAGE_REPOSITORY` with a tag or digest, or a pull-secret name that isn't a k8s
  name, stops gbserver at startup.
  Build-runner jobs from the bundled `k8s/dep-build-runner.yaml` list the new
  `GBSERVER_IMAGE_PULL_SECRETS` (the Helm chart sets it from `deployments.imagePullSecrets`)
  in place of a built-in secret name. See
  [deployment.md](docs/configuration/deployment.md#images).

- **The lmeval, olmes, judged and nemoskills images are rebuilt at `78ce2ea59` (#1010).** They
  are built on the vLLM 0.33.0 base images (#877) and carry the changes above; their recipes
  and build tests are repinned to them. The other eval images stay at `e0f48662`.

- **`gb`'s server-connection errors (#1016)**: they no longer tell you to connect to a VPN.
  They name the server the command used, and the context with how to view it (`gb config view
  <context>`), since `--context`, `GB_CONTEXT` or `GBSERVER_HOST` can select a server other
  than the current context's. A server that accepts the connection but doesn't answer in time
  now gets the same hint in `gb version`, rather than the raw `Read timed out` error. A
  structured error detail from the server, such as a 422's field errors, is shown as text
  rather than a Python list. `gb version`:
  - reports an error the server returned as that error, rather than as a connection failure;
  - says to log in again when the server rejects the token. Its old check matched text the
    server never sends, so an expired token showed the raw 401.
- **`gb artifact push`/`register`'s origin message no longer points to internal resources (#1024)**:
  the error printed when neither `--origin`/`--origin-list` nor `--certify-no-restrictions` is
  given drops the pointer to an internal Slack channel, the "New Requirement" banner and the
  pointer to a restricted-model list the docs don't have. It now starts with ❌ like the other
  errors, lists the two options, names both commands' `--help`, and points questions to GitHub
  Discussions. The notice shown when `push` finds an origin file drops the banner too. The
  `--origin` and `--certify-no-restrictions` help is reworded and now matches across `push` and
  `register`; only `push`'s `--origin` help describes the origin file, since `register` doesn't
  read one. `gb artifact download --help` now says Hugging Face downloads write that file.
- **`gb artifact push` warns when `--certify-no-restrictions` meets an origin file; the origin
  error goes to stderr (#1028)**: `--certify-no-restrictions` is rejected with `--origin`, but
  push accepted it with an origin file found under `--from-local` without saying so, and recorded
  both. Push still records both, but now warns on stderr, naming the file to remove to push with only
  the certification. The "needs origin information" error from `push` and `register` now goes to
  stderr, like the other errors.
- **The login-node SSH key secret is documented as `CLUSTER_SSH_PRIVATE_KEY` (#956).** The
  docs, tests, skills and both SkyPilot templates' `example-parameters.yaml` (`skypilot-slurm`,
  `skypilot-lsf`) now use `CLUSTER_SSH_PRIVATE_KEY` (and `GBSERVER_SECRET_CLUSTER_SSH_PRIVATE_KEY`
  for the `env` secret manager) as the space secret holding the cluster login node's SSH key.
  gbserver never hardcoded the name: it reads whatever the parameter file's `SSH_KEY_SECRET`
  names. A parameter file that sets `SSH_KEY_SECRET` to an existing secret, under any name, keeps
  working. Nothing needs renaming. The unitxt `slurm-templated` build test now takes the secret
  name from the rendered environment's `IdentityKey` instead of hardcoding it. Docs, comments
  and test fixtures no longer name one internal site. The step tests' and READMEs' skip notes now
  describe the real gate (a rendered templated environment, not a key file on the host). The
  `llmbuild/...-ssh` node-label key in `k8s/dep-build-runner.yaml` is unchanged, since the
  sentinel that applies it lives outside this repo.

- **The eval recipes and build tests pin the `e0f48662` eval images (#995).** All 19
  family images, built from #995 (the compute-eval data removed from the bird, ifbench
  and nemoskills images, the bridge fixes, and the orjson advisory PYSEC-2026-4406
  accepted until 2027-03-31); 188 image references in recipes/evals and the eval steps'
  build tests move to `e0f48662`, and no older eval image tag is left in the tree.
  flores200's unused `IMAGE_CPU` key is removed (its build.yaml never referenced it).
  lmeval: the thinking probe now checks the combined off-side switches and a tokenizer
  load failure or vLLM `--chat-template` falls back to `enable_thinking` instead of aborting.
  lmeval's GPU image is rebuilt with that fix at `5ebef4d7` and its five recipes and build test are repinned to it; the other 18 eval images stay at `e0f48662`.

- **A split run whose score needs the served model is refused before the GPU generate
  (#797)**: `judge_model=self` on τ³'s NL-assertion domains (`retail`,
  `banking_knowledge`) grades them with the served model, and the score phase of a
  split run serves nothing — such a run used to hold a GPU for the whole generate and
  fail only at the CPU score, and each retry repeated it. `granite-evals run --phase
  generate` is now refused the same way `--phase score` already was (naming `--phase
  all`), in the CLI before vLLM starts, for every benchmark whose `score_needs_server()`
  can be true (tau3, judged, mcpatlas, safety, nemoskills). A domain without NL
  assertions (`airline`, `telecom`) still splits. The tau USAGE, README and step
  template document the new shape.

- **The eval bridges refuse an unpinned dataset (#818)**: the swebench and
  terminal-bench bridges required `dataset=` but not `dataset_revision=`, where the
  NeMo-Skills bridge refuses an unpinned dataset. The swebench and terminal-bench bridges
  now apply the same rule NeMo-Skills does (`granite_evals.data.check_dataset_pin`): a
  local path is its own pin, and a hub id
  must carry `dataset_revision=<40-hex commit>` — an unpinned id, or a branch or tag,
  floats with the Hub and is refused; a URL is refused outside the NeMo-Skills bridge
  (the one that reads one, pinned by its sha256). The shipped recipes all pin, so only
  a user's unpinned run changes behavior. Also from #818: a URL `dataset` no longer
  spells its encoded URL into the run-dir name (`…@dataset-https+3A+2F+2Fgithub.com…`)
  — it names 16 hex of the URL's sha256 (`@dataset-url-<hash>`) with the
  `dataset_revision` (the sha256 pin) after it, so `recipes/evals/nemoskills/ns-math-500`'s
  run dir is readable and stays under the 200-byte cut. An existing URL-dataset run
  does not resume from or extend its earlier results after the rename — the run dir is
  how a resume finds them, and the new name is a different directory, so such a run
  starts from scratch. All eleven eval steps are
  re-published with the updated run-dir block.

- **Breaking: the `ibm_extra` pytest marker is now `optional_module` (#990).** It marks the
  tests that need an optional package (e.g. `kubernetes_asyncio`), and `test/conftest.py` skips
  them, naming the module, when it is missing. `requires_k8s` in `test/libgbtest/constants.py`
  uses the new name. pytest accepts an unknown name in `-m` even with `--strict-markers`, so an
  expression that still names `ibm_extra` fails silently: `-m "not ibm_extra"` selects everything,
  including these tests, which then skip on the missing module. Change it to `optional_module`.
- **Breaking: the `ibm` pytest marker is now `templated_cluster` (#976).** It marks the tests
  that run on a cluster you configure with `make templated-envs`. The repository's suites, the
  step Makefiles' `STEP_PYTEST_MARK_EXPR` and the PR template use the new name. A `-m` expression
  that still names `ibm` selects nothing with `-m ibm` and everything with `-m "not ibm"`,
  including the cluster tests: change it to `templated_cluster`.
- **The eval recipes' partition parameters are `GPU_PARTITION` and `CPU_PARTITION` (#966)**:
  the SLURM eval recipes' `QUEUE` and `CPU_QUEUE` parameters — the GPU targets' zone and the
  CPU-only score targets' — are renamed to `GPU_PARTITION` and `CPU_PARTITION`, after the
  environment variables they default to. **Breaking:** `--param QUEUE=<partition>` and
  `--param CPU_QUEUE=<partition>` no longer apply to the eval recipes; use
  `--param GPU_PARTITION=<partition>` and `--param CPU_PARTITION=<partition>` instead.

- **The eval recipes and build tests pin the `f866aa72` eval images (#881).** All 19
  family images, rebuilt on the shared vLLM 0.33.0 base images from #877 (#768, #784);
  189 image references in recipes/evals and the eval steps' build tests move to
  `f866aa72`, and no older eval image tag is left in the tree.

- **Templated-environment buildrunner tests move under `standalone/` (#957)**: the last
  IBM-named test directory is gone. `test/integration/ibm/buildrunner/lsf/` is now
  `test/integration/standalone/buildrunner/lsf/`, and
  `.../ibm/buildrunner/skypilot/slurm_templated/` is
  `.../standalone/buildrunner/skypilot_slurm_templated/`, with their fixtures moved the same way
  under `test-data/integration/`. The tests keep their `ibm` marker, `extended_testing_only` and
  `requires_templated_env` gating, so they still skip until a template is rendered. Select them
  by the new paths. The `skypilot_slurm_templated/1step` fixture's `command` step now sets
  `launcher_config.sbatch_options.time: "00:45:00"`, so SLURM's backfill scheduler can start it
  early instead of queueing it behind higher-priority work for the partition's maximum time
  limit. Its `timeout_minutes` rises from 30 to 45 (pytest timeout 3000s): the build is three
  separate SLURM jobs, each of which queues and sets up its node. The SkyPilot-LSF
  `skypilot/lsf_templated/` tests and fixtures are deleted rather than moved: SkyPilot-LSF
  support was removed (#942), so they could no longer run (#741).

- **The `skypilot-slurm` template's I/O steps get a SLURM time limit (`IO_TIME_LIMIT`, default
  45 minutes) and the CPU partition (part of #961)**: `config.steps.hfpull` and `hfpush` now also
  set `launcher_config.sbatch_options.time` from the new optional `IO_TIME_LIMIT` parameter
  (default `"00:45:00"`), and new `s3pull` and `s3push` entries set the same limit and
  `zone: $${CPU_PARTITION}`. Without a `time`, SkyPilot asks for the partition's `MaxTime` (days
  on some sites), so these small jobs could not backfill and waited on `Priority` even with idle
  nodes. The limit counts from when the job starts (container import, SkyPilot runtime setup,
  then the transfer), not queue time. A build can't set these auto-queued steps' launcher config,
  so a site that moves very large models sets `IO_TIME_LIMIT` in its parameter file. Keep it at
  or below the CPU partition's `MaxTime`: SkyPilot does not clamp it, so a larger value leaves the
  jobs pending or rejected. **Behavior change:** the S3 pull and push jobs now run on the CPU
  partition instead of the environment's default GPU partition. A transfer that runs past the
  limit is killed by SLURM and, since these steps always retry, relaunched up to the
  environment's `retry.max_retries` times (20 in this template), so a limit that is too small
  shows up as repeated relaunches rather than one clear failure. `dpk` gets no default, since a
  data-processing job can legitimately run longer. **Upgrade:** re-run `make templated-envs`.
  Existing parameter files keep rendering without `IO_TIME_LIMIT`.

- **recipes/evals name no site**: the eval recipes' headers no longer name BlueVela, and
  multi-challenge's build-local.yaml needs `--param SCORE_REMOTE_HOST=<cluster>` (it no longer
  defaults to a site's host) and stops before scp when it is empty.

- **The `skypilot-slurm` template's GPU constraint applies to the GPU partition only (part of
  #876)**: `GPU_CONSTRAINT` moves from the env-wide `config.sbatch_options`, which gbserver
  sends with every job, to `cloud_config.slurm...partition_configs.<GPU_PARTITION>` (and an eval
  partition's entry, when there is one). A job on the CPU partition no longer gets it, so a
  CPU-only target sets only `zone: "{{ environment.variables.CPU_PARTITION }}"`, with no
  `sbatch_options.constraint: null`. The template's `hfpull`/`hfpush`/`dpk` defaults, the SLURM
  step build tests, the `slurm_templated` fixtures and the granite-switch answerability-lora
  recipe drop it, and a unit test keeps `constraint` out of the build tests. **Upgrade:** re-run
  `make templated-envs` *before* running the updated build tests or recipes: on an environment
  rendered earlier, their CPU steps still get the GPU constraint, which a site may reject on its
  CPU partition. A build that still sets `constraint: null` keeps working: on the CPU partition it
  clears nothing, and on a GPU partition it still removes that partition's constraint. **Behavior
  change:** a GPU job on any other partition no longer gets the constraint either: one sent
  elsewhere with `--param QUEUE=<partition>`, or an `EVAL_PARTITION` set without an `EVAL_QOS`
  (whose entry, with its constraint, is rendered only with an `EVAL_QOS`). Such a partition may
  have other GPUs; to pin it anyway, set `launcher_config.sbatch_options.constraint` in the build.
- **The SLURM eval recipes take their GPU model and partitions from the environment (part of
  #876)**: `accelerators` is `"{{ environment.variables.GPU_TYPE }}:<tensor-parallel size>"`,
  and `QUEUE` and `CPU_QUEUE` default to the environment's `GPU_PARTITION` and `CPU_PARTITION`
  (not BlueVela's `H200`, `gpu-mid` and `cpu`). `--param` still overrides them. On an environment
  that doesn't define those variables, the target now fails before launch, naming the variable.
  The `slurm_templated/filemount` fixture's `env://` output is a `/tmp` path, not a BlueVela GPFS
  one.
- **The GB home holds only assets, under `configurations/assets/` (#886)**: the rendered
  environments move from `$GB_HOME/local-space/overlay/` to `$GB_HOME/configurations/assets/`,
  and the setup scripts no longer write a space of their own. `configurations/spaces/local`,
  the space `gbserver standalone` serves by default, already reaches the home's assets, so
  start gbserver with plain `gbserver standalone`, not `--space-dir ~/.granite.build/local-space`.
  The in-repo spaces, the `make space` render and the BlueVela fixture spaces read the new base,
  `file://$GB_HOME/configurations/assets`. URIs don't change (`space://home/environments/<name>`,
  `space://environments/skypilot-local/<name>`), so builds and parameter files need no edits.
  `scripts/setup-local-space.sh` is renamed `scripts/render-env.sh`, since it no longer
  sets up a space, and drops `--space-dir`: passing it fails, saying why.
  An existing `$GB_HOME/local-space/` is no longer read, and there is no fallback. The setup
  scripts (`make templated-envs`, the granite-switch AWS `setup-local-space.sh`, and
  `scripts/render-env.sh` when it writes into the GB home, not with `--out`) move it before
  they render, reporting each step. The files in its `overlay/` move to
  `$GB_HOME/configurations/assets/`. Where a file is already there, an identical old copy is
  removed and a differing one is kept beside it as `<path>.pre-886`. A symlinked `overlay/` is
  moved as the link. A `space.yaml` that a setup script wrote is saved as
  `$GB_HOME/local-space.space.yaml.pre-886`; one you wrote yourself is kept, with a warning if
  it still lists the old overlay. The directory is removed once it's empty. Since the spaces
  list the GB home's assets after the shipped ones, an environment rendered at a path the
  checkout also ships is now shadowed by it, and `render-env.sh` and the migration warn when
  that happens. Two cases need a hand edit: a space kept elsewhere that lists
  `file://$GB_HOME/local-space/overlay` (change it to `file://$GB_HOME/configurations/assets`;
  gbserver now logs a warning for that base), and a home written with `--space-dir X` (move
  `X/overlay/*` into `$GB_HOME/configurations/assets/`). See
  [Moving an existing home](configurations/templates/environments/README.md#moving-an-existing-home).
- **Breaking: native-LSF jobs no longer default to an IBM jobs group (#915).** With no
  `lsf.bsub.jobs_group` in the environment or the step, the LSF job-submit script passed
  `-G grp_granite_dot_build`. It now passes no `-G`, so bsub charges the user's default group, and
  the step log says so. An `Lsf` environment that relied on the old default keeps it with
  `config.lsf.bsub.jobs_group: grp_granite_dot_build` in its `environment.yaml`.
- **Defaults no longer name a specific deployment (#929)**: `GBSERVER_WANDB_BASE_URL` defaults
  to `https://api.wandb.ai` (as `docs/builds/lineage.md` already documented), an unset
  `GBSERVER_WANDB_ENTITY` uses the API key's default entity,
  `GBSERVER_DEFAULT_BUILDWATCHER_COMMITTER_EMAIL` defaults to
  `granitebuild@users.noreply.github.com`, `GBSERVER_BUILDRUNNERJOB_SECRET_NAME` defaults to
  `gb-buildrunner-secret`, and the OpenLineage `producer` is always the public repo
  (`GB_PUBLIC_REPO_ORG`/`GB_PUBLIC_REPO_NAME`). Build-runner pods now get the server's lineage
  provider, W&B base URL and project instead of fixed values in `k8s/dep-build-runner.yaml`,
  and the runner's `GBSERVER_WANDB_API_KEY`/`GBSERVER_WANDB_ENTITY` secret keys are optional.
  **Upgrade:** a shared server that relied on the old defaults must set
  `GBSERVER_WANDB_BASE_URL`, `GBSERVER_WANDB_ENTITY`,
  `GBSERVER_DEFAULT_BUILDWATCHER_COMMITTER_EMAIL` and `GBSERVER_BUILDRUNNERJOB_SECRET_NAME`.
- **The `/files` API's environment is a deployment setting (#929)**: `files_environment`,
  `files_base` and `files_space_name` (`GBSERVER_FILES_ENVIRONMENT`, `GBSERVER_FILES_BASE`,
  `GBSERVER_FILES_SPACE_NAME`; see
  [Deployment settings](docs/configuration/deployment.md)). The API is off unless
  `GBSERVER_FILES_ENVIRONMENT` is set; before, one environment name was built in.
  `files_environment` must be one path segment (letters, digits, `.`, `_`, `-`).
  **Upgrade:** to keep `/files` on, set `GBSERVER_FILES_ENVIRONMENT` to that environment's name.
  `GBSERVER_FILES_SPACE_NAME` replaces `GBSERVER_BLUEVELA_FILES_SPACE_NAME`, which is no longer
  read (no fallback), so rename it if you set it.
- **SLURM build tests and eval recipes take their cluster from the environment (#876)**: the
  eval recipes on the templated `skypilot-slurm` environment no longer have a `CLUSTER`
  parameter (it defaulted to `bluevela`) or set `cluster:` in their builds, and the SLURM step
  build tests no longer set `cluster: "bluevela"`. The environment's own `config.cluster` (from
  its parameter file's `CLUSTER`) applies instead, so on another site they run on that site's
  cluster. A `--param CLUSTER=` passed to an eval recipe is now ignored: set the cluster in the
  environment's parameter file. Only the cluster moved: the eval recipes still default their
  partitions to BlueVela's (`QUEUE: "gpu-mid"`, `CPU_QUEUE: "cpu"`), so on another site pass
  `--param QUEUE=<gpu partition> --param CPU_QUEUE=<cpu partition>`, and the step build tests
  keep their `zone` settings for now. The LSF tests and recipes are unchanged: the
  `skypilot-lsf` template sets no `config.cluster`.
- **granite-switch `answerability-lora` (SLURM) runs on the templated environment (#899)**:
  its `site.example.yaml` holds only the recipe's own keys (`ENVIRONMENT_URI`,
  `CPU_PARTITION`, `SOURCE_DATA_URI`, `DATA_ROOT`, `ADAPTER_ROOT`, `GPU_ACCELERATOR`), with
  `ENVIRONMENT_URI: "{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}"`. The cluster's keys
  come from your `skypilot-slurm` parameter file (`make templated-envs`) instead of a
  `setup-local-space.sh` render of the site file. An existing site file still works, but its
  environment keys are no longer read: drop them, and point `ENVIRONMENT_URI` at the space
  variable.
- **The distill recipes run on the templated environment (#899)**: `recipes/distill/site.example.yaml`
  drops the 15 environment-only keys (`ENV_NAME`, `GPU_CONSTRAINT`, `SLURM_ACCOUNT`,
  `SLURM_QOS`, `CPU_QOS`, `EVAL_QOS`, the shared paths, mounts and caches, `LOGIN_HOSTS`,
  `SSH_USER`, `SSH_KEY_SECRET`) and `CLUSTER`, and keeps the recipes' own, with
  `ENVIRONMENT_URI` set to the `SKYPILOT_SLURM_ENVIRONMENT_URI` space variable. The distill
  targets no longer set `cluster:`: the environment's `config.cluster` applies, as for the
  eval recipes, and a `CLUSTER` left in an existing site file is ignored. `GPU_PARTITION`
  and `CPU_PARTITION` stay, and should match your `skypilot-slurm` parameter file. The README's setup uses `make templated-envs`, and `recipes/README.md` no longer
  points to the removed `recipes/environments/`.

- **BlueVela builds use the templated environments (#879)**: the BlueVela integration tests,
  step build tests and recipes now use `space://home/environments/skypilot-slurm` and
  `space://home/environments/skypilot-lsf`, in place of the committed
  `space://environments/skypilot/slurm/bluevela` and `space://environments/skypilot/lsf/ibm-bluevela`.
  Render them first (see Added). The `skypilot-slurm` template also runs the `dpk` step on its
  CPU partition by default (`config.steps.dpk`), as it does `hfpull`/`hfpush`, so the dpk
  fixtures no longer set a zone. The five `slurm_bluevela` tests that used the remote `gb-test`
  space now use the local space.
- **The eval recipes take their SLURM environment from the space (#879)**: their
  `ENVIRONMENT_URI` defaults to `{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}`, so each
  space names its own. `configurations/spaces/local` sets it to
  `space://home/environments/skypilot-slurm`; a shared space sets its own environment. `--param ENVIRONMENT_URI=<uri>` still overrides it
  for one build. A space that uses an undefined space variable in a URI now fails with an
  error naming the variable, instead of a generic template error.
- **The eval images serve with vLLM 0.33.0, from the shared base images (#768).** The
  `serve` extra (vllm==0.27.1) leaves the shared eval lock: vLLM cannot share the
  harness venv (its `mcp` and `filelock` floors clash with nemo-skills' and bfcl-eval's
  pins), so it lives in the GPU base image's venv of its own and
  `granite_evals/serving.py` starts it through `GRANITE_EVALS_VLLM`. The harness venv
  instead carries a `torch-stack` extra pinned at the vLLM venv's versions: on every GPU
  family, torch moves 2.13.0 → 2.14.0, transformers 5.17.0 → 5.20.2 and tokenizers
  0.23.2 → 0.23.3 (triton and the CUDA wheels with them); the CPU images of bird, ifbench
  and nemoskills move the same, and swebench's and tau's tokenizers only. The CUDA runtime
  stays at 13.0 (cuda-toolkit 13.0.3.0, which torch 2.13.0 already depended on), so the
  minimum NVIDIA driver the images need is unchanged. Every family Dockerfile now
  builds `FROM` its shared base (named by digest in `images/base/digests.mk`) and may
  only add to it: the syncs run `--inexact`, mcpmark flattens its own system layer so it
  cannot carry an overlay whiteout, the image gate refuses an image with one, and a
  family build refuses a base whose lock-hash label differs from its tree. vLLM 0.27.1's
  accepted advisories leave `scan-ignore` (0.33.0 has none known), and `results.json`
  still records vLLM's version, read from its venv without importing it.
- **The eval bases were rebuilt from 1cb43cf5 and republished (#877, #949).** The GPU
  and CPU base images picked up Debian security fixes (glibc and util-linux, and
  on GPU the kernel headers) and the enroot `.deb` sha256 check, and were published on
  2026-12-10; their SBOMs were attached later to the already-published digests,
  without a rebuild or a new tag. `images/base/digests.mk` names the
  rebuilt bases by digest; the family images build FROM them, and the license
  audit covers the two bases.
- **bfcl runs bfcl-eval in its own side venv; the `bfcl` extra leaves the shared eval
  lock.** bfcl-eval 2026.3.23 pins filelock==3.20.0, networkx==3.3 and tree-sitter==0.21.3,
  where the shared lock resolves 4.2.1, 3.7 and 0.26.0 (tbench's harbor needs
  filelock>=3.29.4), so no one pin works for every family and the bfcl image would fork
  the lock. `bfcl-v4` now runs the way `bfcl-v3` always has: the harness lives in a
  hash-locked side venv, `/opt/bfcl-v4` (built by `bfcl/extras.sh` from
  `bfcl/bfcl-v4-requirements.txt`, at the versions the job venv's bfcl fork resolved
  before the move — no version changes), and `granite_evals.benchmarks.bfcl` runs it as
  a child process (`python -I`) through `GRANITE_BFCL_V4_PYTHON`. The job venv carries
  no bfcl-eval, and `results.json` records the harness versions from the side venv under
  `details.harness_versions`. sentence-transformers and faiss-cpu — only the
  `memory_vector` category's embedding backend, and with them torch, transformers and
  the CUDA stack — are left out of the venv: naming `memory_vector` in
  `--option categories=` is refused with the reason (collections keep excluding it, as
  the reference run does). The lock lost the bfcl fork (30 packages) and its conflicts;
  no other family's resolution changed on the images' CPython 3.12.

- **granite-evals run dirs are named after every option that can change the results
  (#766).** With `output_dir` empty, a run used to write `$OUTPUT_ROOT/$RUN_NAME/<benchmark>`
  whatever its options. It now writes `$OUTPUT_ROOT/$RUN_NAME/<benchmark>@<key>-<value>...`
  whenever it has a selection option (`tasks=`, `domains=`, `categories=`, `instances=`, ...),
  a protocol option (`thinking=`, `num_fewshot=`, `judge_model=`, sampling or step limits, ...),
  a `dataset` / `dataset_revision`, or a `seed` other than 0, every value escaped into one path segment (see
  `steps/eval/README.md`, Run dirs). Only operational options (worker counts, the retries and
  timeouts of a call whose failure is left out of the score, failure thresholds such as
  `max_failed_frac`, environment and endpoint addresses) leave the name alone; a limit the
  score sees, such as `task_timeout` or tau's `max_errors`, names it. This applies to
  the curated recipes too: one that passes options or swaps its data writes to a new dir (the
  bfcl `categories=` recipes, a recipe run with `--param OPTIONS=...`, and a `DATASET` /
  `DATASET_REVISION` swap on `bird/birdbench`, `ifbench/ifbench` or `judged/gdpval`), so a
  rerun does **not** resume into a dir an older run wrote under `<benchmark>`; move that dir to
  the new name to resume it. A curated recipe run with no options and its own data keeps
  `<benchmark>`.

- **bfcl-v4 no longer scores infrastructure errors (#237).** An entry whose inference failed
  for an infrastructure reason (a vLLM 5xx, a refused connection, a timeout) used to be graded
  as an answer: wrong in AST categories, correct in irrelevance. It now follows
  `granite_evals.registry.failure_policy`, as the other infra-dependent families do: resume
  retries it (a memory category is regenerated whole), and one that still fails is left out of
  the score, with `entries_failed`, `entries_total`, `entries_failed_by_category` and
  `incomplete` in `results.json`. Above `--option max_failed_frac` (default 0.05; recipes:
  `MAX_FAILED_FRAC`), overall or in any one category, generate fails and score refuses. A
  smaller `--limit` on an output dir generated at a larger scope now scores only its
  selection. bfcl-v3 does the same.
- **bfcl FC requests get an output budget (#237).** When the bfcl step serves the model, an FC
  request that sends no `max_tokens` is capped at 16,384 tokens or the context left, as vLLM's
  served default (`--override-generation-config`), so a checkpoint that loops ends in a scored
  answer instead of a timeout. Not applied with `base_url`, `handler=legacy-granite`, an
  explicit `max_tokens`, or a checkpoint whose generation_config sets an output limit;
  `results.json` records the cap and its source under `max_tokens`.
- **bfcl-v4's `details.groups` read the right columns (#778, #798).** BFCL writes its score
  CSVs unquoted, and the display name `<model> (FC, granite)` put one cell too many into
  `data_overall.csv`'s model row, so every value under `details.groups` in a bfcl-v4
  `results.json` recorded before this fix is the previous column's (the headline `value`,
  `details.pass_at_k` and `details.per_category` were read right). The name has no comma now;
  in bfcl-v4 and bfcl-v3 a `served_model_name`'s commas, double quotes and line breaks become
  spaces, and a row with too many or too few cells is refused.
- **Breaking: student-sft's `tracking` block needs `tool` (#752).** A block that sets `clearml_project` or the
  `wandb_*` keys without `tracking.tool` turned that tool on before; it is now refused when gbserver renders the step,
  before anything is launched. Add `tool: clearml` or `tool: wandb`.
- **Breaking: a chosen tracking tool without credentials, or a ClearML task that cannot be created, ends the
  run (#752).** With `tracking.tool` (or the recipe's `TRACKING_TOOL`) set to `wandb` or `clearml`, the trainer
  now stops before any model loads when it finds no credentials, the way it already did for a missing package,
  and so when the ClearML config cannot be read or ClearML cannot create its task (credentials it rejects, or a
  server that stays unreachable through clearml's own retries). Before, missing credentials let the run go on
  untracked with a log line, and a failed `Task.init` was left to transformers' callback, which retried it with
  upstream's defaults (reusing, and so deleting, the last task). The message names what to set: `TRACKING_SECRETS` in
  the recipe, or `config.skypilot.secrets` on a step (a config that cannot be read gets its own message, which
  names the config file instead). Only `tool: none`, an empty tool or no `tracking` block is off.
  `WANDB_MODE=offline`, `WANDB_MODE=disabled` and `CLEARML_OFFLINE_MODE=1` are unchanged. The ClearML check
  runs on local rank 0 of each node only. Rollout: the fix reaches a run once the distill images are rebuilt
  and the steps repinned.
- **Breaking: a W&B address with an `@` in it is refused (#823).** wandb prints the addresses it is given,
  password included, so the trainer refuses `https://user:password@host` in `WANDB_BASE_URL`, `WANDB_APP_URL`
  (or `WANDB_APP_URL_OVERRIDE`, in any case) or a wandb settings file (the global one, and `<cwd>/wandb/settings`,
  or `<cwd>/.wandb/settings` when that directory exists) before anything prints it, and shows it as `https://***@host`. Any `@` counts
  (`%40` and a fullwidth `＠` too), in the path or query as well: a password may hold `/`, `?` or `#`, so no
  position can be trusted. Name the host only, and give the credentials as `WANDB_API_KEY` or in the netrc.
  Refused too, as wandb would print a secret from them: a settings file with a `%` wandb cannot interpolate, an
  unparsable one with an `@` in it, or any key but `email`, `entity`, `project` and the proxies whose value has an
  `@` (and a `project` wandb would reject); a proxy with an `@` that wandb
  rejects (a valid authenticated proxy is kept); and `WANDB_BASE_URL` in another case, which wandb reads as
  its server but the check does not. Rollout: the fix reaches a run once the distill images are rebuilt and
  the steps repinned.
- **Breaking: tracking values with shell characters are refused at render (#752).** The step templates, and the
  recipe when a tracking tool is chosen, refuse a project, entity or run name containing a double quote, `$`, a
  backtick, a backslash or a newline, since the values are pasted into a shell command.
- **Breaking: student-sft's `extra_config_yaml` can only set `report_to` to `tensorboard`, `none` or `[]` (#752).**
  `none`, `[none]` and `[]` all mean `[]`. Any other value (`all`, `wandb`, `[clearml, tensorboard]`) now fails
  at render; choose the tool with `tracking.tool` instead.
- **distill: experiment tracking is one chosen tool per run (#752).** logit-distill and student-sft take a
  `tracking` block whose `tool` is `wandb`, `clearml` or `none` (the default; logit-distill had no tracking
  keys before), and the distill recipe takes `TRACKING_TOOL`. A config that sets a tool's keys without
  choosing it, or both tools' keys, is refused; before, each tool was switched on by its own keys. W&B now
  talks to `https://api.wandb.ai` unless `WANDB_BASE_URL` or wandb's settings file names another server
  (wandb 0.31's own default is `https://api.forge.coreweave.com`); ClearML is left to resolve its own server,
  which is `https://api.clear.ml` unless its environment or `clearml.conf` names another. The credential check,
  when the trainer starts, looks up W&B's netrc entry the way wandb 0.31.2 does (the entry's own password,
  `default` entries, quoted names, the server's host, `WANDB_IDENTITY_TOKEN_FILE`) and validates the server with
  wandb's own validator; ClearML's is decided by clearml's own config loader. The chosen tool is the only remote
  tracker in `report_to`. The recipe can pass the credentials from space secrets (`TRACKING_SECRETS`).
- **distill images: wandb 0.31.2, filelock 4.2.11 (#752).** The GPU image moves from wandb 0.28.2 and
  filelock 3.32.7, and its `scan-ignore` lists no advisory any more. filelock stays below 4.2.12 (#788):
  nothing needs a newer release, and a move to 4.3.x needs a two-account shared-cache test first. The CPU
  image no longer installs wandb or clearml, which nothing in it imports.

- **The granite-switch SLURM answerability-lora recipe runs on any SLURM cluster, from a
  site file (#737).** It shipped in v0.3.9 as `recipes/granite-switch/slurm/answerability-lora`,
  moved to `recipes/granite-switch/skypilot/slurm-bluevela/answerability-lora` in #639 (the
  v0.3.10 path), and now moves to `recipes/granite-switch/skypilot/slurm/answerability-lora`.
  Its environment is rendered by `scripts/setup-local-space.sh` from the SLURM template the
  distill recipes use, now shared at `recipes/environments/skypilot-slurm.template.yaml`,
  where the eval lane's `EVAL_QOS` and `EVAL_PARTITION` become optional. A
  `site.example.yaml` next to the recipe lists every site key with a fake value. The
  prepare target's partition is now `$${CPU_PARTITION}`, the template's key, not a fixed
  `cpu`. **Breaking:** `parameters.yaml` no longer has `ENVIRONMENT_URI`,
  `SOURCE_DATA_URI`, `DATA_ROOT` or `ADAPTER_ROOT`, and `ACCELERATORS` is split into the
  site's GPU model, `GPU_ACCELERATOR` (as in distill), and the recipe's count, `NUM_GPUS`
  (default 4). A run needs `--param-file <site.yaml>` with those site keys (and
  `CPU_PARTITION`), and fails to render without one; a smoke run's
  `--param ACCELERATORS=<model>:1` becomes `--param NUM_GPUS=1`. Neither old path is kept.
- **The fm-tune step moves from the `tune` category to `train` (#677).** Its URI changes from
  `space://steps/tune/fm-tune` to `space://steps/train/fm-tune`. The source is now
  `steps/train/fm-tune/`, and the published copies are
  `configurations/assets/environments/{bash,skypilot}/steps/train/fm-tune/`. The build tests,
  docs and unit tests are updated. **Breaking:** a build.yaml outside this repo that uses
  `space://steps/tune/fm-tune` must switch to the new URI. The old one is not kept as an alias.
- **The `misc` step category is now `aux` (#671).** The byoc step moves from
  `space://steps/misc/byoc` to `space://steps/aux/byoc`; its source is now `steps/aux/byoc/` and
  its published copy is `configurations/assets/environments/skypilot/steps/aux/byoc/`. The
  in-repo recipes, build tests and docs are updated. **Breaking:** a build.yaml outside this repo
  that uses `space://steps/misc/byoc` must switch to the new URI; the old one is not kept as an
  alias. Environment overrides keyed `steps.byoc:` still apply, because they match only the last
  part of the step URI.
- **Framework steps: share Jinja between templates with `gb-include` (#651).** A
  `{#- gb-include <path> -#}` line in a `step-template.yaml` is replaced by the file it
  names, after a `{#- included from steps/<file> -#}` comment, when `make space` /
  `make publish-step` render the step (`steps/scripts/render_step_template.py`, which
  replaces the `sed` render; steps without such lines render byte-identically). The
  SkyPilot `openinstruct-sft` and `hf-peft-sft` steps now share their `args` checks and
  `args` argv rendering (`steps/train/shared/trainer_args.j2`) and define their
  `validate` macro once (`macros/validate.j2`) instead of in both `setup:` and `run:`.
  `fms-hf-tuning` writes its `validate` once the same way (its `args` go to the job as
  JSON, so it keeps its own checks). All three share one shell-quoting `q()`
  (`steps/train/shared/q.j2`). Messages are unchanged; the one behaviour change is that
  a `null` config value (e.g. `clearml_project: null`, `dataset_config: null`) now
  reaches openinstruct-sft's and hf-peft-sft's scripts as empty, i.e. unset, instead of
  as the word `None`. The CI test that checks every published `step.yaml` against its
  source now renders the source as `make publish-step` does, so it also covers
  `${IMAGE_REF}` and `gb-include` steps.

- **Step resolution: `base_uris` order decides, and environments own steps by `environment.yaml`
  (#558).** `space://steps/<name>` now resolves to the first base, in `base_uris` order, that
  holds a copy serving the active environment, so an earlier base always outranks a later one.
  The space's own root `steps/<name>` still wins outright. Within one base, the copy in the
  active environment's own `steps/` comes first, then shared copies; among shared copies, the
  one whose `environment_configs` list the fewest classes wins. See
  [docs/environments/step-resolution.md](docs/environments/step-resolution.md).
  **Breaking changes:**
  - **A step's name is its full path below `steps/`.** Only an env-class folder directly under
    `steps/` (`bash`, `docker`, `k8s`, `lsf`, `runpod`, `skypilot`, `skypilot_managed`) may be
    left out, as with the builtins' `space://steps/command`. Any other folder is part of the
    name, so `space://steps/<leaf>` no longer reaches `steps/<category>/<leaf>`: write
    `space://steps/<category>/<leaf>`, e.g. `space://steps/distill/sft`, not
    `space://steps/sft`.
  - **A `steps/` folder next to an `environment.yaml` serves only that environment.** Steps
    there are no longer shared with other environments, of the same class or otherwise, and
    folder names (`environments/…`) no longer decide which environments a folder serves. Put a
    step meant for several environments in a folder with no `environment.yaml`, and limit it
    with `subtypes` if needed.
  - **`subtypes` apply wherever a step lives,** including an environment's own `steps/`. The
    env-owned steps under `skypilot/aws/steps/` and `skypilot/lsf/ibm-bluevela/steps/` no
    longer declare `subtypes`; their folder scopes them.
  - **New errors instead of a silent pick:** `Ambiguous space uri` when one base holds two
    equally specific copies of a name for the environment, and `Invalid step for its
    environment` when the copy that would be selected is in the environment's own `steps/` but
    doesn't admit it.
- **`gb build --param-file` (formerly `--parameters-path`) is repeatable and layers over the
  recipe's `parameters.yaml` instead of replacing it (#663).** `start`, `validate` and
  `describe` take the recipe's `parameters.yaml` (next to `build.yaml`) as the base, then each
  `--param-file` in the order given, then `--param`. The last layer wins per top-level key, and
  a list or map value is replaced whole. For example:
  `gb build start -f build.yaml --param-file site.yaml --param-file smoke.yaml`.
  Compatibility: a single `--parameters-path` used to replace `parameters.yaml` completely; now a
  key the file does not define falls back to `parameters.yaml`. The recipe's `parameters.yaml` is
  now always loaded, so a malformed one fails the build even when another `--param-file` is
  passed. A comments-only parameters file now counts as empty instead of failing, and the error
  for a file that is not a mapping names that file.
- **With podman, `make publish-image`'s `REGISTRY_USER`/`REGISTRY_PASSWORD` login is scoped to
  `$(REGISTRY)` instead of the whole registry host (#229),** so it no longer replaces your other
  logins on that host. docker still logs in per host.
- **Each custom step image gets its own repository, named after the step's directory (#229).**
  `steps/common.mk` now pushes `steps/<category>/<name>/<env>` as
  `$(REGISTRY)/steps/<category>/<name>/<env>:<IMAGE_VERSION>`, e.g.
  `quay.io/granitebuild/steps/train/openinstruct-sft/skypilot:oi-v0.3.0-6`, instead of
  `$(REGISTRY)/gb-step-<name>:<sha>`. The tag is the new `IMAGE_VERSION` (default: git short
  SHA); `IMAGE_NAME` and `IMAGE_TAG` can still be overridden, and an invalid repository name is
  refused. On quay.io, `publish-image` creates a step's new repository **public** through quay's
  API when `QUAY_API_TOKEN` is set (a push-created repository is private, and SkyPilot pulls
  anonymously); without the token it refuses a new repository rather than create a private one.
  Local image names change too, so retag or rebuild local images. No published
  step changes.
- **The `dpk` step moved into the `data` category: `space://steps/data/dpk` (#512).** This is
  the first step to move into a category directory under `steps/` (here `steps/data`).
  **Breaking change:** `space://steps/dpk` is no longer supported, so update builds to the
  new URI. The old URI is not blocked and may still resolve, but nothing
  guarantees which copy of the step it gets (for example, it does not prefer a space's own
  copy over the published one).

- **Lineage: artifact lineage now reads the local lineage index (#470).** The artifact
  page and `POST /lineage/graph` read `gb_lineage_index`, whatever
  `GBSERVER_LINEAGE_PROVIDER` is. **Upgrading a W&B deployment:** outside standalone the
  indexer indexes nothing until a checkpoint exists, and the Helm chart never seeds
  one: seed it by hand with `gbserver lineage-index-init --base-timestamp
  from-latest|all|<ISO-8601>` (`--force` to replace an existing one; on a fresh install
  with no jobs yet, add `--empty-from-beginning` to `from-latest`, which otherwise fails
  with "No job found in the source"). The chart value
  `deployments.lineageIndexer.seedOnStart` is removed: delete it from your overrides, as
  setting it now fails the render while the indexer is enabled. URI
  normalization also changed (bucket paths, LH revisions and hosts, git refs and
  subdirectories, trailing slashes), so an existing index must be rebuilt once, with
  the indexer stopped, by `gbserver lineage-index-init --rebuild` (deletes the index rows,
  keeping the table, and re-seeds at `all`; `--force` alone would keep the old-form rows
  beside the new). A running gbserver keeps working on the emptied table; a scan already
  in progress when the rows are deleted may write a few old-form rows back.
- **Lineage API (#470).** `POST /lineage/artifact` is removed; use `POST /lineage/graph`.
  `POST /lineage/search` is deprecated (flagged in the OpenAPI schema): it stays for
  existing external callers and will be removed once they move to
  `GET /lineage/jobs` / `POST /lineage/graph` with `job_ids`.
  `POST /lineage/graph` takes the query as a JSON body (`job_ids` included, so a grouped
  node expands in one walk), answers 422 for a bad `direction`,
  and limits callers who are not super admins to `max_depth <= 20` and the default
  per-level node ceiling. Nodes carry only cross-space fields; build and target-run
  ids appear on a run node only for callers who can read that job's space.
  `GET /lineage/jobs` answers 422 for `limit` outside 1–1000 or a negative `offset`, and
  503 when the index cannot be read. `GET /artifacts/?uri=...&match_lineage_uri=true`
  also matches an artifact by its normalized lineage URI (opt-in; without it `uri` is
  matched exactly), and each artifact, including `GET /artifacts/{id}`, carries a derived
  `lineage_uri`. `GET /lineage/jobs/{id}` adds `detail_denied`, true when the detail was
  withheld for lack of access rather than a store failure.
  `POST /lineage/graph` answers 422 (was 400) for out-of-range input, and both
  `POST /lineage/graph` and `GET /lineage/jobs` answer 503 rather than an empty 200 when
  the index cannot be read. `GET /lineage/jobs` caps `job_ids` at 1000, as the graph does.
- **Lineage index init (#470).** `gbserver lineage-index-init --rebuild` with provider
  `wandb` re-seeds at `all`, so the indexer back-fills the whole shared W&B project, not
  just this deployment's runs. A new `--empty-from-beginning` flag makes a fresh install
  with no history index its first jobs instead of skipping them.
- **`gb_targets` indexes (#470).** Schema adjust adds a `(status, finished_at)` index
  and, on SQLite 3.20+, an expression index on the JSON `finished_at`, so the standalone
  lineage indexer pages successful targets by keyset instead of scanning the table. On
  Postgres the index is built `CONCURRENTLY`, one process at a time. Index-only: no row
  is rewritten.
- **W&B lineage indexer (#470).** A W&B lineage run still `running` no longer stops
  indexing: the checkpoint waits behind it (up to 6 h, then it is indexed as it is),
  while later runs are indexed at once and recorded as `done_ahead` in the checkpoint
  (at most 5000; past that the scan waits as before). The W&B source has no settle
  grace: `createdAt` is set by the W&B server and nothing commits behind it, so a
  finished run is indexed on the next scan instead of ~6 minutes later
  (`GBSERVER_LINEAGE_INDEX_SETTLE_GRACE_S` applies to `gb_targets` only).
  With `provider=none` the index is fed from `gb_targets`, so artifact lineage appears
  about 6 minutes after a target finishes (it was ~30 s); see `docs/builds/lineage.md`.
  `gb_lineage_job.recorded_at` is stamped by the database inside the INSERT/UPDATE,
  so a retried write carries the time of the attempt that commits; it lives only in
  its column (not the JSON blob), and the `db` source's grace is 5 s instead of 360 s.
- **Lineage job owner and namespace (#470).** A job's owner and namespace are taken only
  when every index row of the job agrees; a job with conflicting (e.g. forged) rows has
  neither, and its detail fails closed.
- **Step drawer timestamps (#470).** `parseTimestamp` reads a zoneless ISO timestamp as
  UTC, so displayed times shift for users outside UTC.

- **The distillation steps moved to `steps/train/distill/` and were renamed so each name
  says what the step does.** Breaking: every `space://steps/distill/<step>` URI shipped in
  v0.3.8 and v0.3.9 is gone. Inputs and outputs are unchanged, and config is unchanged
  except in `logit-distill`, which:
  - drops the retired `ce_coef`, `log_student_entropy`, `entropy_guard_drop_frac`,
    `entropy_guard_baseline_steps`, `entropy_guard_patience` and `entropy_guard_action`
    keys and the `GOLD_MIN_TOKENS` env (all retired with the CE-anchor patch they
    belonged to);
  - **refuses `loss_arm: adaptive_kld`** (the vendored implementation does not compute
    the paper's objective; see `REJECTED_LOSS_ARMS` in `render_gold_config.py`);
  - **refuses `lmbda > 0` with `vllm_num_servers: 0`**, which used to generate through
    TRL's in-process path and, with `pad == eos`, masked every generated EOS out of the
    loss.

  Migrating a recipe means changing its `step_uri` to the new name below, dropping those
  keys, switching any `adaptive_kld` arm to `jsd` or `kl_interpolation`, and giving any
  on-policy run a vLLM server. The shipped recipes use the new URIs. Resume markers keep
  their recorded step names, so outputs written before the move are still skipped, not
  redone. `student-sft` and `teacher-logits` now download the pinned Mamba2 hub kernels
  (`mamba-ssm` and `causal-conv1d`, each pinned by commit) in-job on a cold cache by
  default (`GOLD_PREFETCH_KERNELS=1`); set it to `0` to require a pre-warmed cache
  instead.

  | Was | Now `space://steps/train/distill/…` |
  |---|---|
  | `distill/corpus-sources` | `data-mixture` |
  | `distill/corpus-prep` | `data-prep` |
  | `distill/corpus-pin-check` | `data-validate` |
  | `distill/tokenizer-align` | `tokenizer-align` |
  | `distill/sft` | `student-sft` |
  | `distill/gold` | `logit-distill` (GOLD, ULD, AKL, DistiLLM-2-style objectives) |
  | `distill/logit-precompute` | `teacher-logits` |
  | `distill/vllm-server` | `student-rollout-generator` |
  | `distill/eval` | `teacher-divergence` (not to be confused with the `steps/eval/` category) |
  | `distill/gen-smoke` | `repetition-check` |
  | `distill/probe` | `preflight-check` |

  The shared Accelerate/DeepSpeed launch config moved inside the GPU image from
  `steps/distill-gold-train/configs/` to `configs/`; recipes that set `DS_CONFIG` use
  `configs/deepspeed/accelerate_deepspeed_zero3.yaml`.
- **`hf-export` moved to `steps/aux/hf-export` with its own image.** Breaking:  `space://steps/distill/hf-export` is now `space://steps/aux/hf-export`. Config, inputs
  (`train_output`, `expected_tokenizer`) and the `hf_model` output are unchanged, and an
  export made by the old step is recognised and skipped, not redone. The step no longer runs
  on the distillation CPU image: it has its own CPU image,
  `quay.io/granitebuild/steps/aux/hf-export` (no torch), and
  imports nothing from the distillation collection, so any recipe that trains with HF Trainer
  or accelerate can use it.
- **The eval and teardown steps moved from the LSF `ibm-bluevela` subtype override to the
  generic skypilot tree** (`bfcl-eval`, `bfcl-export`, `sage-eval`, `sage-export`,
  `combined-export`, `skypilot-teardown`, under
  `configurations/assets/environments/skypilot/steps/`). They were BlueVela-only overrides
  before; they now resolve for every skypilot subtype — **including Kubernetes**, whose
  environments previously did not see them. Their step URIs are unchanged.
- **The distill GPU steps refuse a GPU undercount instead of rewriting
  `CUDA_VISIBLE_DEVICES` (#604).** `gold`, `sft`, `logit-precompute`, `eval`, `vllm-server`
  and `gen-smoke` compare `SKYPILOT_NUM_GPUS_PER_NODE` with `nvidia-smi -L` and fail fast,
  naming #604, when the container can access fewer GPUs than were allocated, as hf-peft-sft
  does.

- **Published steps declare named inputs and read them from bindings (#453).** Every
  `step.yaml` under `configurations/assets/` now has an `inputs:` block. A target that
  doesn't bind a required input now fails build validation before anything is queued.
  Before, the step failed on the cluster with an unresolved `{{ bindings… }}` string.
  Steps with no fixed set of input names declare `inputs: {allow_unknown: true}` and say
  why: `byoc`, `skypilot-teardown`, `corpus-sources`, `gen-smoke`, `probe`, the servers,
  the export gates, `hello`, `sage`, and the AWS S3-mounted evals.
  **Breaking change for the distill steps, which are not in any tag yet.** Their inputs
  are required, and the old config keys are no longer read. A recipe that still sets one
  of those keys fails at run time with a message naming the input to bind.

  | Step | Old config key | Input |
  |---|---|---|
  | `distill/tokenizer-align` | `align_config.teacher_model`, `.student_model` | `teacher`, `student`, `chat_template` (optional) |
  | `distill/corpus-prep` | `corpus_config.dataset`, `.tokenizer` | `source_dataset`, `tokenizer` |
  | `distill/corpus-pin-check` | `pin_check_config.tokenizer_dir` | `tokenizer` |
  | `distill/sft` | `sft_config.student_model_path`, `.corpus_path` | `student`, `corpus` |
  | `distill/gold` | `gold_config.model_name_or_path`, `.teacher_model_name_or_path`, `.dataset_name`, `.vllm_server_url` | `student`, `teacher`, `corpus`, `vllm` (optional) |
  | `distill/eval` | `eval_config.student_model`, `.teacher_model` | `student`, `teacher` (optional) |
  | `distill/hf-export` | `export_config.train_output_dir`, `.expect_tokenizer_from` | `train_output`, `expected_tokenizer` (optional) |
  | `distill/logit-precompute` | `precompute_config.corpus_path`, `.teacher_model_path`, `.teacher_tokenizer_path` | `corpus`, `teacher`, `teacher_tokenizer` |
  | `distill/vllm-server` | `vllm_config.model_path` | `model` |

  The shipped recipes, examples and step READMEs bind the new names. See
  [Declaring inputs](docs/steps/README.md#declaring-inputs).

- **SkyPilot HPC (SLURM/LSF) — `cluster_ssh_configs` may list several candidate login
  nodes for one cluster, with automatic failover.** A `Host` block's `HostName` may now be a
  list of interchangeable login hostnames. gbserver picks one per launch and, if provisioning
  fails with a *transient SSH control-plane* error (a late banner, a wedged session, a
  key-exchange reset — the class behind SkyPilot's opaque `Failed to get partitions for
  cluster …`), rewrites `~/.<cloud>/config` to the next candidate before the launch is
  retried, reusing the ordinary provision retry budget. Capacity failures and SSH *auth*
  rejections do not trigger failover. Failover is **launch-time only**: SkyPilot pins the
  chosen login node into the provisioned cluster's handle, so once a cluster is up its status
  polling, log streaming, and teardown all stay on that node (unlike the native-LSF SSH
  tunnel, which can re-pick per operation). The per-launch pick is **sticky** — a candidate
  already written for the cluster (e.g. by a parallel launch that just failed over) is kept
  rather than re-randomized back onto a wedged node; otherwise a random candidate is chosen to
  spread load. When the infra names no cluster (a bare `lsf`/`slurm` infra) but the env
  declares exactly one host for that cloud, that host is the launch target, so its candidates
  still fail over. There is **no** up-front reachability probe: the earlier probe held a
  login-node SSH slot waiting on slow banners and starved the control SSH SkyPilot opens next,
  failing healthy clusters, so it (and `GBSERVER_SKYPILOT_SSH_PROBE_TIMEOUT_S` / the per-host
  `ssh_probe_timeout_s` key) has been removed. A single-node cluster simply retries the same
  node, so a genuine outage still surfaces the real error.
- **SkyPilot — a GPU count without a GPU request now logs a warning (#536).** The launcher does
  not read `compute_config.num_gpus_per_node`; GPUs come only from
  `launcher_config.resources.accelerators` (or an `instance_type` that has them). A step that
  sets `num_gpus_per_node > 0` with neither used to launch on a node with no GPU, silently. It
  still launches, but gbserver now warns, once per step. `Skypilot_managed` now layers resources
  like the unmanaged launcher, through the same helpers: the build's `launcher_config.resources`
  wins over the step launcher's, and `cloud`/`infra`/`zone`, `instance_type` and `use_spot` are
  honored (it used to drop the build's resources and those keys, so a managed GPU request could
  silently land on a default CPU node). It logs the same warning. The `nemo-rl` step no longer renders `accelerators` or
  defaults `num_gpus_per_node: 8`: a build sets `launcher_config.resources.accelerators` (e.g.
  `"A10G:1"`) or a GPU `instance_type`, and the step pins NeMo-RL's `cluster.gpus_per_node` from
  `SKYPILOT_NUM_GPUS_PER_NODE` (override with the new `nemo_rl_config.gpus_per_node`). A `nemo-rl`
  build with neither fails at step creation, before anything is provisioned. **Breaking change
  for `nemo-rl` builds:** `compute_config` `gpu_model` / `num_gpus_per_node` are no longer read;
  move the GPU request to `accelerators`.
- **SkyPilot — the post-build workdir-cleanup VM is right-sized to 1 CPU.** `teardown_skypilot`
  launches a throwaway VM that mounts the shared filesystem and `rm -rf`s the run's per-run
  workdir after the build has finished. It now requests a single vCPU (the smallest
  schedulable allocation, and the easiest to place when an HPC cluster is near capacity)
  instead of SkyPilot's oversized default; on non-HPC clouds it adds a 2-GiB memory floor so
  the pick does not land on a `t2.nano`/`micro` too small for SkyPilot's Ray runtime (SLURM
  and LSF match CPUs directly and do not track memory, so the floor is skipped there). The
  warning logged when this cleanup fails now states explicitly that it does **not** affect the
  build outcome — the build has already completed — and that the only consequence is a leaked
  per-run tree to be reaped separately, so its `Failed to provision …` detail is not misread
  as the build failing.
- **SkyPilot environment — secrets are now injected least-privilege (declared-only).**
  SkyPilot previously dumped the entire resolved space/user secret bag into the launched
  task environment. It now injects **only** the secrets a step declares under
  `config.skypilot.secrets.secret_names_to_use_as_env_variable`, matching the LSF and
  Kubernetes environments. **Migration:** a SkyPilot build that relied on an *undeclared*
  secret reaching the task env will now find that variable unset at runtime, with no
  launch-time error — add the secret to `secret_names_to_use_as_env_variable` to restore
  it. (Builds whose secret bag contained a non-identifier name were already failing to
  launch on SkyPilot before this change; see Fixed.)
- **SSO settings are now `GBSERVER_OIDC_*` (#723):** `CLIENT_ID`, `CLIENT_SECRET`,
  `CALLBACK_URL`, `REMOTE_CALLBACK_URL`, `ISSUER`, `JWKS_URI`, `AUTHORIZE_URL`, `TOKEN_URL`,
  `USERINFO_URL`. The legacy `GBSERVER_IBMID_*` names are still accepted; the new name wins if
  both are set, and an empty value counts as unset.
- **Plain `gb auth login --sso` exits right away when a local browser can't take the redirect
  (#723)**: in an SSH session, or with no display or browser. It points to `--remote`. Set
  `BROWSER` to skip the check, e.g. for VS Code Remote-SSH or SSH port forwarding.

### Deprecated

- **fm-tune `--fleet` values `ccc-a100`, `bv-h100` and `bv-h200` (#1018).** The fleets are
  now named by hardware rather than by site: `a100-1rail` (the new default), `h100-8rail` and
  `h200-8rail`. The old names, and the earlier `a100` and `h100`, still select the same rails
  and GPU model and log a deprecation warning. They will be removed in the next release.
- **`gb build --parameters-path`, in favor of `--param-file` (#663).** The option now adds a
  layer instead of naming the one parameters file, and `--param-file` pairs with `--param`.
  `--parameters-path` still works on `start`, `validate` and `describe` as an alias, and the two
  names can be mixed; layers apply in command-line order. It will be removed in a future
  release.
- **Config keys that carried an input path in steps shipped in v0.3.x (#453).** These
  steps now declare the input as optional and read the binding when it is bound. A bound
  input wins over the key. When the input isn't bound, the step falls back to the old
  key and prints a `DEPRECATED` warning. A key set to the same value as the bound input
  also gets a `DEPRECATED` note asking the recipe to drop it. The fallback will be removed
  in a future release.

  | Step | Deprecated key | Input |
  |---|---|---|
  | `sage-eval` (LSF) | `sage_eval_config.model_path` | `model` |
  | `bfcl-eval` (LSF) | `bfcl_config.model_path` | `model` |
  | `openinstruct-sft` (LSF) | `sft_config.model_path` | `model` |
  | `openinstruct-rl` (LSF) | `rl_config.rm_server_url`, `rl_config.code_server_url` | `rm_url`, `code_url` (`mem://`) |
  | `dpk` | `dpk_config.input_path` | `docs` |

  The AWS `openinstruct-sft` also declares an optional `model` input, but its
  `sft_config.model_path` is **not** deprecated: it is the Hugging Face id the trainer
  downloads when `model` is not bound, so it stays as a real default with no warning.

### Removed

- **Helm chart (#984)**: the read-only workload PVC and the build-runner's SSH-sentinel
  anti-affinity.

- **SkyPilot-LSF (part of #943, #741)**: every `recipes/granite4-350m/lsf/` recipe (the SFT,
  RL and eval recipes, `bcb-server` and `export-results`), the `skypilot-lsf` environment
  template with its own steps (`openinstruct-sft`, `openinstruct-rl`, `rm-server`,
  `code-server`, `bcb-server`), and `docs/environments/skypilot-lsf.md`. Use the
  `recipes/post-training/` recipes on SLURM. The native `Lsf` environment template and its
  `command` step stay.

- **The LSF job wrapper's helm values merge (#1031).** Every LSF step merged its values files
  into `output-values.yaml`, which nothing read, in a conda env
  (`LLMB_LSF_HELM_MERGE_EMULATION_CONDA_ENV`) that defaulted to a path on one cluster. The
  merge, its script, the LSF copies of the values files, and `LLMB_LSF_HELM_MERGE_SCRIPT_PATH`
  and `LLMB_LSF_ASSET_MERGED_VALUES_PATH` are gone, so LSF sites no longer need that env.
- **Breaking: the builtin `cosrclone` steps and COS/S3 stores on K8s and LSF (#1017).** The
  k8s `cosrclone` step pulled a private image (`icr.io/gb-prod/rclone`), so outside users
  couldn't run it. Removed: `builtins/steps/{k8s,lsf}/cosrclone`, and `pullasset_cosstore` /
  `pushasset_cosstore` on `K8s` (with its `afm_mount` / `cos_mount` / `cos_pull` modes) and
  `Lsf`. A `cos://` or `s3://` input or output on a K8s or LSF environment now fails build
  validation, before any target launches, with an error naming the environment and the store
  types it supports. This holds for any store type an environment has no handler for. An
  output whose URI has no literal scheme before its first template tag (e.g.
  `{{ ROOT }}/x`) can't be checked then; it fails with the same error when its push runs. A
  push to an unsupported store type used to fail with a bare `KeyError`. The native-LSF template
  no longer declares `space://assetstores/s3/`, and its `S3_CACHE_PATH` parameter is gone.
  `Cosstore.get_metadata` no longer fills in an IBM COS us-east `cos_endpoint` / `cos_region`
  when unset; only the removed steps read those defaults. SkyPilot's `s3pull` / `s3push` are
  unchanged.
- **The SkyPilot PR workflow and its Makefile targets (#1019)**: `.github/workflows/skypilot-pr.yml`
  (disabled, and it failed whenever it ran: its `pytest -m g4os` filter matched no test), the
  `cicd-skypilot-pr` and `test-g4os` targets, the `G4OS_TEST_FILES` list, and the deprecated
  `standalone-venv`, `demo-venv` and `g4os-skypilot-venv` aliases of `make venv`. The listed files
  already run in `ci.yml`'s `make quick-tests`.
- **Private space repos in `samples/config` (#994)**: `create-dev-spaces.yaml`,
  `create-prod-spaces.yaml` and `create-staging-spaces.yaml` registered spaces from private
  repos. One `samples/config/create-spaces.yaml` with placeholder URIs replaces them, as an
  example `gbserver create-spaces --spaces-path` file.
- **The `sage-eval`, `sage-export`, `bfcl-eval`, `bfcl-export` and `combined-export` steps
  (#1020).** They ran images from a private registry. Removed:
  `space://steps/{sage-eval,sage-export,bfcl-eval,bfcl-export,combined-export}` for the shared
  SkyPilot environments, and the `RITS_API_KEY`, `RITS_SECRET_NAME` and `RITS_SECRET_KEY`
  settings of the SkyPilot Kubernetes setup script. The AWS environment keeps its own
  `sage-eval*` and `bfcl-eval` steps. The benchmark-eval and export targets of
  `recipes/distill/distill` and `recipes/distill/distill-eval` use these steps and cannot run
  until they move to the `steps/eval` family. Run `distill` with `SCREEN_EVALS` and
  `FULL_EVAL_RUNGS` empty, the default, to leave those targets out. The `granite4-350m/lsf`
  eval recipes, `rl-checkpoint-eval` and `export-results` reference these steps too, and resolve
  only in a space that provides them.
- **The DiGiT and Sage templates and the `sage` and `digit` steps (#993).** They ran images from
  a private registry. Removed: `space://templates/{DiGiT,Sage}_Skypilot{,_PVC}`, and
  `space://steps/sage` and `space://steps/digit` for the SkyPilot, SkyPilot managed Kubernetes and
  K8s environments, and the local space's `S3_DIGIT_INPUT_URI`, `S3_DIGIT_OUTPUT_URI` and
  `S3_SAGE_OUTPUT_URI` variables. A build that uses them now fails to resolve the URI.
- **`gb model` (#929)**: `gb model list|prompt|chat` and the client's `Model` class worked with
  one specific inference service only. Use any OpenAI-compatible client instead.
- **Unused code (#929)**: `GBSERVER_IBM_SEC_MAN_ENDPOINT`/`_API_KEY` and the secrets-manager
  client they configured (never called), `GBCLI_REPO_URL`, `GBSERVER_FUNCTIONAL_IDS`, and an
  unused log-ingestion handler.
- **SkyPilot-LSF support in the SkyPilot environment (part of #741).** The pinned SkyPilot
  (0.14.2) has no LSF cloud, so this code could not run. `slurm` is now the only SSH-reached
  HPC cloud: `"lsf"` left `_SSH_HPC_CLOUDS` and `_CLOUDS_NEEDING_MANUAL_TEARDOWN`, and the
  `bjobs` liveness probe and `bkill` at the poll-failure ceiling, the LSF job-name tracking
  and the LSF multi-node executor check are gone. The `lsf` entries in the SkyPilot SSH config
  helpers went with them. AWS, Kubernetes and SLURM behave as before; new unit tests pin it.
  The native `type: Lsf` environment is unchanged. The last commit with the code is
  `e260ca9c`; read it with `git show e260ca9c:src/gbserver/environment/skypilot.py`.

- **`cluster_ssh_configs.lsf` in SkyPilot environments (part of #741).** Only SkyPilot-LSF read
  it, to write `~/.lsf/config`. An environment that still has the section loads, and the section
  is ignored. The native `type: Lsf` environment does not use it.

- **The granite-switch LSF answerability-sr recipe (#725).** It shipped in v0.3.9 as
  `recipes/granite-switch/lsf/answerability-sr` and moved to
  `recipes/granite-switch/skypilot/lsf-bluevela/answerability-sr` in #639. It ran on SkyPilot
  LSF, and since #617 the SkyPilot release `pyproject.toml` pins has no LSF cloud (see
  `docs/environments/skypilot-lsf.md`); #631 tracks retiring LSF from the docs.
  `skypilot/aws/answerability-sr` builds the same kind of Shadow Residual adapter, with the same
  training config, from data you bring. The last version of the recipe (`README.md`,
  `build.yaml`, `parameters.yaml`) is at commit `ebabfa44`. From the repo root, read a file with
  `git show ebabfa44:recipes/granite-switch/skypilot/lsf-bluevela/answerability-sr/<file>`, or
  restore the directory with
  `git checkout ebabfa44 -- recipes/granite-switch/skypilot/lsf-bluevela`.
  The restored recipe runs only with a SkyPilot build that has the LSF cloud, such as the fork
  that tag `pre-slurm-only-2026-11-02` pins.
- **The LSF and single-pair distillation recipes (#664).** Replaced by
  [`recipes/distill/`](recipes/distill/README.md): one `distill` pipeline with off-policy,
  ramp and on-policy λ modes (`LMBDA_MODE`) and a `smoke.yaml` layer, plus `distill-eval`
  for benchmarking existing exports. LSF is being decommissioned, so the LSF recipes are
  deleted rather than migrated. Removed, with their unit tests:
  - `recipes/granite4-gold-distillation/` (all of it: `distill-gold`, `distill-pipeline-smoke`,
    `distill-sft-gold`, `gold-blend-smoke`, `gold-onpolicy-smoke`, `gold-onpolicy-full-smoke`,
    `gold-smoke`, `gold-sweep-100`, `gold-sweep-smoke`);
  - `recipes/granite4-350m/lsf/distill-{probe,smoke,stage1,stage1-v2,onpolicy-v2,checkpoint-eval}`.
- **The committed BlueVela environments (#879)**:
  `configurations/assets/environments/skypilot/{slurm/bluevela,lsf/ibm-bluevela}`, the byoc
  step's example BlueVela `environment.yaml`, and `recipes/environments/` (its SLURM template
  moved to `configurations/templates/environments/skypilot-slurm/`). Builds that referenced the
  old URIs should use the templated environments instead (see Added).
- **Build tests that need internal-only environments or steps (#879)**, moved to IBM's internal
  repo: `slurm_bluevela/custom_code`, the native-LSF `lsf/1step/bluevela`, the k8s build tests,
  and the Vela `buildwatcher` and `buildrunnerjob` tests. The Bash-based
  `test/integration/standalone/buildwatcher/test_buildwatcher.py` stays.
- **The `poll_failure_max_seconds` SkyPilot monitor setting (part of #741).** It was the ceiling
  for the SkyPilot-LSF `bjobs` check and `bkill`, which are gone, so no cloud read it. A monitor
  config that still sets it is not an error: the value is ignored.

### Fixed

- **`gb build restart` feeds a reused target's output to a downstream target that re-runs
  (#907).** A restart reuses the targets that already succeeded and runs the rest in a fresh
  runner, so nothing pushes a reused target's output in that run. A downstream target that
  pulled it then failed at once with a bare `KeyError` naming the output's URI, for example
  `train` after `prepare` succeeded and `train` hit a transient failure. A reused target's
  outputs are now marked available (`Environment.mark_asset_available`, which literal-URI inputs
  also use), and a pull of an asset nothing produced or marked fails with a clear error instead.
  A two-target restart test covers it (`test_buildrunner_restart_downstream.py`).
- **The bird, ifbench and nemoskills eval images no longer ship compute-eval's problem sets
  (#947)**: nemo-skills depends on compute-eval, whose wheel force-includes its problem sets
  (`compute_eval/releases/`) under the NVIDIA Evaluation Dataset License, which bars
  distributing them — and no curated benchmark uses them. Each of the six family Dockerfiles
  (`steps/eval/{bird,ifbench,nemoskills}/Dockerfile.{gpu,cpu}`) now deletes the directory from
  the venv in every `RUN` that syncs the extras (a same-layer deletion, so the data never
  lands in an image layer), and asserts after the install layer that it is absent, so a
  nemo-skills bump cannot bring it back unnoticed; an offline unit test
  (`test/unit/asset/test_eval_compute_eval_data.py`) checks all six Dockerfiles keep both.
  The images are rebuilt and republished in this round; the already-published digests that
  contain the data (the bird, ifbench and nemoskills GPU and CPU images at `f866aa72` and
  earlier tags) will be removed from the registry once the recipes pinning the new
  `e0f48662` images are on `main` (docs/dependency-licenses.md).
- **A refused mini-swe-agent submission now warns, and a failing preamble probe no longer
  escapes into the agent loop (#813)**: follow-up to #784's fix in the steps/eval core
  (`SandboxEnvironment._check_finished`, `minisweagent_env.py`), which accepts the submit
  marker only right after the measured startup output. A refusal left no trace — how the
  original bug went unnoticed, a whole smoke run scoring 0.0 — and was still reachable
  (startup output that differs between runs, `$$`/`$RANDOM`; a nested
  `bash -c 'echo <marker>'` whose inner shell prints the startup output again). A successful
  command whose output holds the marker but is declined now logs a warning with the start of
  the output and of the measured preamble. The probe that measures the startup output could
  raise an `OSError` from the container exec, and ignored its own timeout and return code;
  since `_check_finished` raised nothing but `Submitted`, such an exception escaped into the
  agent loop and could lose a good submission. The probe now returns an empty preamble on an
  exception, a timeout or a nonzero return code. The swebench tests also pin the safety rule
  the fix relied on — startup output of the same length but different text, blank lines
  between the startup output and the marker, the marker inside a longer line, a probe that
  times out — which a mutation run of #784's fix had left unchecked (the refusal warning and
  the probe hardening change `steps/eval/src/core`, which every eval image copies, so all 19
  eval images need a rebuild and repin with it).

- **lm-eval bridge: the thinking probe and two late failures (#797, #818)**, all checked
  before vLLM starts:
  - `max_retries=`/`request_timeout=` were cast in `make_lm`, after the server was up, so a
    malformed value (`max_retries=x`, `request_timeout=1.5`) raised a bare `ValueError`
    traceback. Both are parsed at construction with the other option checks now (a whole
    number of 0 or more; `request_timeout` at least 1 second), and the adapters get the
    parsed values.
  - A chat-mode task on a checkpoint whose chat template the probe cannot read is refused:
    the chat endpoint renders every request with it, so there is nothing to render (it
    used to warn and send `enable_thinking` anyway).
  - A template whose default render already thinks, with no switch that turns it off, is
    refused under `thinking=off` (default or given): the thought cannot be stopped, and
    the text-stop guard that protects `thinking=on` would not run, so a stop like gsm8k's
    `Question:` could cut the thought into an empty response. `thinking=on` runs such a
    template, with its checks (budget, stop refusal pointing at `mode=base`).
  - Requests set every switch the probe finds, not just the first: a template reading both
    `enable_thinking` and `thinking` gets both. `reasoning_effort`-style switches (a level,
    not a bool) are probed too, each side the level whose render does/does not open a
    thought.
  - The thinking status line is printed the way the CLI prints its `granite-evals:` lines,
    always shown — it was logged at `INFO`, so a run logged at `WARNING` hid it.
  - `gen_kwargs=` is refused when no task in the selection runs in chat mode (`mode=base`,
    or an all-loglikelihood `mode=auto` selection): it applies to chat-mode generation
    only, so it silently changed nothing but the run-dir name (#818).
- **`make kube-setup` and `make kube-teardown` no longer leave a SkyPilot API server that
  gbserver refuses (#937)**: their `sky local up`/`down` and `sky check` started the API server
  when none was running, without gbserver's `sky_patches` plugin, so the next SkyPilot build on
  any cloud failed with "The SkyPilot API server was started without gbserver's sky_patches
  plugin". `scripts/kube/setup-kind.sh`, `scripts/kube/teardown-kind.sh` and
  `scripts/demo-slurm.sh` now export `SKYPILOT_SERVER_PLUGINS_CONFIG` first, through the new
  `scripts/sky-plugins.sh` library and `python -m gbserver.utils.sky_plugin_env`, which registers
  the plugin with the same config gbserver uses and prints its path. When a server is already
  running without the plugin, or can't be asked which plugins it loaded, setup and the demo stop
  with the fix (`sky api stop`) and teardown warns; without a Python that can run gbserver, they
  say to activate the venv.
- **The native-LSF template test and docs named a removed retry strategy**: after #912 removed
  `AsperaRetryStrategy`, `test/unit/environment/test_lsf_template.py` (#917) failed to import,
  and `docs/environments/lsf.md` and the `lsf` template's comments still listed `AsperaFailure` as
  a default. They now give `LsfTransientError` as `Lsf`'s only default.
- **LSF `s3pull`/`s3push` steps could not run (#915)**: their `command.sh` scripts were not
  executable, so the LSF job wrapper refused them. They now are, and a unit test checks every
  builtin LSF step's script.
- **`docs/environments/lsf.md` corrections (#915)**: it now documents the env-wide `lsf.bsub`
  and `workload.python_env` keys, and corrects several statements:
  - `ssh_host_key_verification` defaults to the `GBSERVER_ENABLE_SSH_HOST_KEY_VERIFICATION` env
    var, else false (the doc said true).
  - The probe timeout key is `ssh_probe_timeout_s`, default 30 (the doc named `ssh_timeout`,
    which nothing reads).
  - `workload.python_env.env_dirs` are directories searched for a step's named venv or conda env,
    not PYTHONPATH entries.
  - The default retry strategies are `LsfTransientError` and `AsperaFailure`, and a
    `strategies:` list replaces them.

- **distill: logit-distill's in-allocation vLLM split tells the trainer where the server
  is, and no distill rollout server binds every interface (#776, #775).** In
  logit-distill's in-allocation on-policy mode (`vllm_num_servers > 0` with the `vllm`
  input unbound), the trainer was never given the serving nodes' address: it fell back to
  trl's default `vllm_server_host`, `0.0.0.0`, which as a client address means the
  trainer's own node, where no server runs. Nothing had exercised the path — every
  logit-distill build test sets `vllm_num_servers: 0`, and the distill recipe's on-policy
  targets use the external server. The step now computes the serving nodes' addresses from
  `SKYPILOT_NODE_IPS` (the last `vllm_num_servers` entries of the same rank-ordered list
  the master address comes from), passes `--vllm_mode server --vllm_server_host <first
  serving node> --vllm_server_port ${KD_VLLM_API_PORT:-8001}` to the trainer through
  `VLLM_ARGS` the way the external-server branch does, and with more than one server
  exports the `VLLM_SERVER_HOSTS`, `VLLM_SERVER_PORTS` and `VLLM_NCCL_COORDINATOR_PORTS`
  env vars `custom_gold_trainer.py`'s multi-server block reads (coordinator ports from
  trl's `vllm_group_port` default, 51216, one distinct port per client on the trainer's
  node). Before the trainer launches, each trainer node waits for every serving node to
  answer vLLM's `/health` (at most 1800 s of wall clock, then a FATAL exit naming the
  nodes and each one's last probe error); trl's own client (240 s `vllm_server_timeout`)
  can give up during a cold model load. The server itself now binds its own node's address
  (`--host`) instead of trl's default `0.0.0.0`, every interface of the serving node
  (#775); student-rollout-generator already bound its advertised address and is unchanged.
  The in-allocation servers now stop when training ends: rank 0 writes a per-launch stop
  marker as soon as the trainer exits 0, and each serving rank stops its server and exits
  0, instead of serving on to the job's time limit. The server's own exit now also takes
  surviving engine-core processes down (TERM, then KILL after the stop's 30 s grace)
  instead of leaving them holding the GPUs. A `gold_config.vllm_mode` other than
  `server` is now refused when the run uses a vLLM server (`vllm_num_servers > 0` or the
  `vllm` input bound), at the same render as the tracking rules: the rendered config
  states `server` and trl lets the command-line flag override it, so any other mode would
  run a colocated vLLM engine in every trainer process and leave the serving nodes idle.
  With the `vllm` input bound, `vllm_num_servers > 1` is refused too: that input names one
  server. The routes remain unauthenticated on the one address each server binds, still
  accepted in `steps/train/distill/images/gpu/scan-ignore` until 2027-05-31; the USAGE
  notes of both steps and that entry now describe what is left. `golden_run_scripts.json`
  is regenerated — the role split is a run-time branch, so all five cases gain the
  in-allocation role-split and health-gate hunks (the stop-marker setup is rendered only
  when the `vllm` input is unbound, so `resume_emit_vllm` omits it). The step tests
  cover a 4-node, 2-server split and a `KD_VLLM_API_PORT` override. On a 2-node SLURM
  run the trainer found the server, the health gate passed and both on-policy steps
  trained, with weight syncing off (the sync itself is #869).

- **distill: an evaluation pass no longer leaks into the next training log line (#810).**
  `CustomGOLDTrainer.compute_loss` fed its train-only accumulators with no `model.training`
  guard, and trl's evaluation runs `compute_loss`, so after an evaluation the next training
  line averaged the evaluation batches in: `sampled_opd_loss`, `matched_loss`,
  `unmatched_loss`, `hidden_loss`, the `train/hybrid_opd_reward_*` and `train/hybrid_opd_group_*`
  statistics, `train/alignment_total`, `_truncated` and `_truncation_rate`, and the `uld/*`
  per-turn counters. Evaluation batches now go to trl's per-mode `_metrics["eval"]` (logged as
  `eval_sampled_opd_loss`, `eval_matched_loss`, `eval_unmatched_loss`) or to nothing, and the
  loss object's counters are put back after an evaluation call (also when the loss raises).
  The `eval_*` values are rank-local, so `log()` averages them over ranks with one fixed-length
  sum/count all-reduce, gated on the config only. Training lines are unchanged on a run with no
  evaluation. `test_eval_log_isolation.py` runs the real trainer on CPU and
  `test_log_accumulator_sites.py` checks, from the source, that plain assignments,
  augmented assignments and the named mutating calls in `compute_loss` and the `CustomULDLoss`
  methods are guarded, restored or listed as exempt.
  The tests need trl, so they run in the GPU image (`make test-in-image`). Rollout: the fix
  reaches a run once the distill images are rebuilt and the steps repinned.

- **distill: the hybrid ULD loss's sampled-OPD term needs lmbda 1.0 at every step (#803).**
  `uld_hybrid_sampled_opd_weight` > 0 adds a policy gradient on the sampled token to the
  hybrid ULD loss. The loss does not read whether the batch was sampled by the student, and a
  corpus step has no vLLM logprobs, so under lmbda below 1 or a moving linear ramp the term
  scored corpus tokens, the same defect as #793. `CustomGOLDConfig` now refuses it unless
  lmbda is 1.0 at every step (a constant schedule, or a linear one with `lmbda_init` equal to
  `lmbda`), the rule `use_sampled_opd_loss` has. Not reachable from `logit-distill` or the
  distill recipe, which have no key for it; only a hand-written gold config could set it.
  A positive weight without `use_uld_loss` and `uld_use_hybrid_loss` is refused too.
  Rollout: the fix reaches a run once the distill images are rebuilt and the steps repinned.
  The tests need trl, so they run in the GPU image (`make test-in-image`), except a guard in
  `test/unit/recipes` that runs the config's real `__post_init__` without trl.

- **distill: the ULD loss scores a base student's stop position (#804).** When the
  student's EOS token is not the turn-end token (Qwen2.5 base, EOS `<|endoftext|>`, with an
  instruct teacher), the student's completion region ends `<|im_end|>`, newline, while the
  teacher's render had that suffix stripped and no EOS appended. The alignment left those two
  student tokens unconsumed, counted the row as truncated, and gave them no ULD term. The
  guard did not see it: the row still had groups, so it is not "unaligned", and only
  `train/alignment_truncation_rate` rose. The teacher now keeps the turn suffix for a row whose
  labelled student region ends with it; rows ending in the student's EOS, and rows cut short
  by `max_length` (including an on-policy completion cut right after a generated suffix, which
  keeps one copy), are unchanged. Scope: a base student and a teacher with the same
  newline-terminated turn-suffix text (ChatML-style). Pairs whose suffixes differ (the suffix
  is only the teacher's EOS, or one suffix is a prefix of the other) are not fixed and still
  show in `train/alignment_truncation_rate`. The single-region render only;
  `uld_per_turn_regions` does not reach the helper. The hybrid path's stop-position term
  relies on #794's mapping of the teacher's EOS. ULD values for affected pairs differ from
  earlier runs. The tests need trl, so they run in the GPU image (`make test-in-image`), and
  the fix reaches a run once the distill images are rebuilt and the steps repinned.

- **distill: the sampled-OPD loss needs lmbda 1.0 at every step (#793).** Under
  `lmbda_schedule: linear`, `lmbda` is the ramp's end value, so a 0 → 1 ramp passed the
  `lmbda == 1.0` rule and drew corpus batches until its end, which the loss (a policy
  gradient on the sampled token) scored as if the student had sampled them.
  `CustomGOLDConfig`, `render_gold_config.py` (the switch and `loss_arm: sampled_opd`) and
  the distill recipe now refuse it. The step-side rule is lmbda 1.0 at every step, judged by
  value as the `0 < lmbda < 1` rule is: a constant schedule, or a linear one whose
  `lmbda_init` equals `lmbda` (a ramp that never moves). The recipe's ramp always moves
  (`lmbda_init` is fixed at 0.0 and `LMBDA` is above 0), so it takes the loss with
  `LMBDA_MODE=on-policy` only
  (`LMBDA_MODE_must_be_on_policy_for_the_sampled_OPD_loss`, which replaces
  `LMBDA_MODE_must_be_ramp_or_on_policy_for_the_sampled_OPD_loss`).
  - The renderer's `lmbda_eq` arm requirement means "lmbda is this value at every step", so
    `loss_arm: ce` (lmbda 0.0) also refuses a linear ramp that moves, such as 0.5 → 0. With
    `lmbda_init` above 0 that ramp generates on-policy before its end, and the trainer reads
    only the end value to decide the run is off-policy (`custom_gold_trainer.py` dataset
    filter on `args.lmbda == 0.0`, `gold.py` run label). A ramp with `lmbda_init` 0 and
    `lmbda` 0 never generates and is accepted.
  - A new test in `test/unit/recipes` calls the renderer in-process for the arm, the switch
    and `ce`, so CI (which runs only the root `test/`) covers the gates.
  - Rollout: the recipe refusal is live at once. The step-side gates
    (`CustomGOLDConfig`, `render_gold_config.py`) take effect when the distill images are
    rebuilt and the steps repinned.

- **distill: the hybrid ULD loss keeps the vocabularies' mapping of the teacher's EOS
  (#794).** `CustomULDLoss` overwrote trl's entry for the teacher's EOS with the student's
  EOS id unless that entry already pointed there. For two tokenizers of one family with
  equal vocabularies and different EOS (a base student, an instruct teacher), the matched
  block then counted the student's `<|endoftext|>` column twice and left its `<|im_end|>`
  column out. The EOS entry is now added only when the teacher's EOS token is absent from
  the student's vocabulary. That is unchanged where the token is absent, but not for
  different vocabularies that both contain the teacher's EOS token, which now map it to
  the student's id for that token instead of the student's EOS. Hybrid-loss values for
  affected pairs differ from earlier runs. Only `uld_use_hybrid_loss`, set in a gold
  config gold.py reads, uses the mapping; the logit-distill step does not render it. The
  tests need trl, so they run in the GPU image (`make test-in-image`), and the fix reaches
  a run once the distill images are rebuilt and the steps repinned.

- **bfcl-v3's run dir and handler check (#798 follow-up).** A typo'd `handler=` is refused before
  the run dir is created; it used to leave an empty `bfcl-v3@handler-<typo>` dir. A run with no
  `handler=` now writes `.../bfcl-v3@handler-fc`, the same dir as `handler=fc`, and records
  `handler=fc` in its options; it wrote `.../bfcl-v3`, so such a run made since #798 resumes only
  with `output_dir` set to that dir. bfcl's `include_input_log`, which only adds the prompt to the
  result logs, no longer names the run dir. The FC budget helper gets the options as the step read
  them, so a `$`, backtick or `"` in a value stays literal. The eval families' shared output-dir
  macro takes a call block for such checks, run after the options are read and before the run dir
  is named.
- **logit-distill: `loss_arm: uld` trains on what it aligns, or fails loudly (#754, #760).**
  It had never run end to end, and at the step's defaults it could not align a single
  multi-turn row (or, on a ChatML template, any row).
  - **New render refusal:** `loss_arm: uld` requires `last_message_only: true`. The ULD
    teacher is the last assistant turn alone, so with `false` the student's span starts at
    the first turn, and the loss is exactly zero. The step's renderer refuses `false` or
    unset, and, for this arm alone, now emits `last_message_only` off-policy (before, it
    was dropped whenever `vllm_num_servers` was 0). `CustomGOLDConfig` refuses it at
    startup for a config that bypasses the renderer. The distill recipe refuses
    `LOSS_ARM=uld` without `--param LAST_MESSAGE_ONLY=true` before submission, and the
    sampled-OPD loss without it likewise. Every other arm renders byte-identically.
  - **Changed numerics:** the non-hybrid ULD loss (trl 0.26.2's, vendored) read each
    completion token's distribution at the token itself, one position late. It now reads
    the logits one position earlier (start-1), as the hybrid ULD path and the JSD path do,
    so ULD losses differ from earlier runs. A row whose alignment yields no groups now
    contributes no loss; before, it raised a shape `RuntimeError` or scored unaligned
    positions against each other.
  - **New runtime `RuntimeError` and metrics:** the trainer now sums ULD rows over all ranks
    at every optimizer step. It raises when every row of a step is unaligned, or when more
    than half the rows of a logging window are (`uld_max_unaligned_fraction`, default 0.5;
    the final partial window is judged at train end). The log line carries the new
    `train/alignment_rows`, `train/alignment_unaligned_rows` and
    `train/alignment_unaligned_rate`, all summed over ranks.
  - A completion starting at position 0 now raises `ValueError` on both ULD paths.
    `masking.py check-config` now requires `last_message_only: true` for `uld` and
    `sampled_opd` instead of reporting it.
  - Separately, the checkpoint watcher's `sleep` no longer holds rank 0's output open for
    up to 60 s after the script exits.
- **distill: ULD edge cases off the logit-distill step's path (#781).** The trainer's new
  refusals cannot be reached through that step, whose renderer exposes no `uld_*` option
  and builds no layout with a completion at position 0. They matter for `gold.py` run with
  a hand-written config. The guard's bookkeeping does run on every `loss_arm: uld` run
  through the step: its per-step all-reduce carries one more count, and train end adds one
  more all-reduce. The two sampled-OPD refusals at the end are on the step's and the
  recipe's path.
  - A ULD completion at position 0 no longer raises `ValueError` in the loss, on the one
    rank whose row it is, which left the other ranks waiting in backward's collective until
    the NCCL timeout. The loss skips the row and counts it, and the alignment guard raises
    `RuntimeError` on every rank together, whatever `uld_max_unaligned_fraction` is: at the
    optimizer step, or at train end for a row evaluated after the last step.
  - `uld_reuse_student_input` cropped the teacher at the batch's longest prompt, which cut
    into any row whose completion starts earlier (at a batch above 1), and cut the earlier
    turns of a multi-turn row under `last_message_only: false` (at any batch). It now crops
    at the earliest completion, so every row's completion is kept whole.
  - `CustomGOLDConfig` and `masking.py check-config` no longer refuse
    `uld_rebuild_student_input_with_teacher_template` without `last_message_only: true`:
    that mode rebuilds the student's labels from the teacher's last-turn texts.
  - `masking.py check-config` takes the config's form: `--form trainer` (the default, a
    gold config gold.py reads) or `--form step` (a logit-distill step's gold_config block).
    For `last_message_only`, the two switches and the three ULD modes it passes exactly the
    ULD configs that start as configured. A table covers {`use_uld_loss`, `loss_arm: uld`}
    × {no mode, rebuild, reuse, per-turn regions} × `last_message_only` {unset, false,
    true, `"true"`, `"false"`, 1, 0}, checked against the step, the renderer, gold.py's
    `TrlParser` and `CustomGOLDConfig`. A second table covers every switch value in both
    forms. It does not check lmbda or any other key.
    - The ULD exemptions apply to `use_uld_loss` only. In a step block, `use_uld_loss`
      and the ULD modes are reported, because the step's template passes none of them to
      its renderer, so they are dropped.
    - In an exempt mode, `last_message_only: true` is no longer reported as the
      response_template scan bypass. `uld_per_turn_regions` with true is reported as
      `CustomGOLDConfig`'s refusal, where before it was reported as the bypass.
    - Each of those booleans is read with its form's parser (`TrlParser`, or the
      renderer's `_bool`), so `"true"` and 1 now satisfy the uld and sampled_opd rule
      (they were reported), `"true"` is reported as the scan bypass for every other arm
      (it was not), and a value its parser refuses is reported for each key that parser
      reads. A step block's value is read as the step's template renders it, so null and
      an empty value, which the renderer refuses, are reported.
    - A `loss_arm` key in a trainer config is reported: `TrlParser` refuses it.
    - In a step block, `last_message_only: true` off-policy is no longer reported as the
      scan bypass for an arm other than uld: the renderer drops it there, so it is
      reported as a setting with no effect (#795). Every other `uld_*` key in a step
      block is reported as having no effect unless it is null or `CustomGOLDConfig`'s
      default for the field (#795).
    - In a step block, check-config reports three of the step's renderer refusals, and
      then makes no scan-bypass or no-effect report for
      `last_message_only` (#795; a requiring arm's own problem is still reported): a
      `loss_arm` that is not exactly one of its arms (`" uld"`, `"Uld"`, `"ULD"`; the
      template passes the value as written; a rejected arm such as `adaptive_kld` with
      the renderer's reason for refusing it), a `vllm_num_servers` that argparse does
      not read as an integer (null, `""`, `1.5`, `"1.0"`, `true`), and a negative
      `vllm_num_servers`, which the renderer also refuses at render: it compared as
      off-policy while the step's template still subtracted it from the node count, so
      `accelerate` waited at rendezvous for a machine that never joined and the
      inflated resume world size moved complete checkpoints aside as incomplete. The
      defaults table is compared with `CustomGOLDConfig` where trl is installed (the
      GPU image's `make test-in-image`); the arm list with the renderer's `LOSS_ARMS`
      in CI. It still reads no lmbda key. `masking.py` is baked into both distill
      images, so the change reaches a step run once the images are rebuilt and the
      steps repinned.
  - The distill recipe refuses, before submission, every arm configuration the step's
    renderer refuses: an unknown or rejected arm, a switch set against the arm
    (`USE_LIGER_FUSED_JSD`, `USE_SAMPLED_OPD_LOSS`), ce off its lmbda 0, the distillm2
    arms without both policy classes, and the kl_interpolation arms with `BETA` at 0 or 1.
    It passes the arm trimmed and lowercased, and `use_liger_fused_jsd: true` with a
    liger arm (the two liger arms failed at launch at their defaults).
  - `uld_reuse_student_input` without `uld_use_hybrid_loss` no longer fails at trainer
    init with `AttributeError: ... 'jaccard'` (#785). Its tokenizer check now compares the
    two vocabularies and requires them to be equal, since the teacher reads the student's
    token ids. The old check, a Jaccard index of 1.0, also passed a teacher with other ids.
  - The distill recipe refuses `USE_SAMPLED_OPD_LOSS=true` and `LOSS_ARM=sampled_opd` with
    `LMBDA_MODE=off-policy` before submission, and the logit-distill step's renderer
    refuses `use_sampled_opd_loss: true` off-policy. Off-policy the switch was dropped, and
    the run trained plain JSD.
  - The sampled-OPD loss with an `LMBDA` other than 1 under `LMBDA_MODE` on-policy is
    refused by the recipe before submission, for both forms (a ramp is refused whatever
    `LMBDA` is, #793), and the step's
    renderer refuses `use_sampled_opd_loss: true` with `lmbda` other than 1.0. Before, the
    switch form failed at trainer start in `CustomGOLDConfig` and the arm form at the
    step's launch, both once the allocation was up. Likewise the renderer now refuses the
    switch without `last_message_only` or with `use_liger_fused_jsd`, and the recipe
    refuses either form with `USE_LIGER_FUSED_JSD=true`, as `CustomGOLDConfig` does.
  - `LOSS_ARM=sampled_opd` in the distill recipe failed at the step's launch whatever
    `LMBDA` was: the recipe passed `use_sampled_opd_loss: false` beside the arm, which the
    step's renderer refuses. It now passes true with either form. A new test renders the
    recipe through the step's template and runs its renderer.
- **Bash, Docker and SkyPilot: `hf://` inputs that differ only in type, host or bucket path no
  longer share a pull dir (#715).** `<cache>/<owner>/<repo>/<revision>` ignored all three, so a
  model and a same-named dataset overwrote each other's files, two paths of one bucket synced into
  one dir, and on Docker both were mounted at one container path. A dataset or space is now pulled
  under `datasets/` or `spaces/`, each bucket input under `buckets/<owner>/<bucket>/<hash of its
  path>`, and content on another host under `@<host>/`; models on huggingface.co keep their dirs,
  so their caches stay valid. Docker refuses an input whose content another `cache_path` already
  mounted, instead of failing every later container on a duplicate mount point, and passes mounts
  as structured bind mounts, so a `:` in a path in a repo no longer breaks the volume spec. K8s
  and LSF are unchanged. **Behavior change:** cached datasets, spaces and buckets are downloaded
  once more into their new dirs. A dataset or space pulled before this change still sits in the
  model layout, so if one shared an owner/repo with a model you use, delete
  `<cache>/<owner>/<repo>/<revision>` once, or the model pull adds to its files. The cache is the
  store's `cache_path`, else `~/.cache/gbserver/hf` (Bash, Docker) or `<shared_workdir>/hf_cache`
  (SkyPilot).
- **openinstruct-sft, hf-peft-sft: an `args` value that starts with `-` is refused at step
  creation (#613).** Each value is its own argv word after the step's flags, so a value
  such as `--output_dir=/x`, or a list item `--output_dir`, was read by the trainer's
  argparse as a flag and could override a step-owned one (`output_dir`, `report_to`,
  `push_to_hub`). A value or list item that starts with `-` followed by anything but a
  digit or `.` (`-x`, `--x`, `--`) is now refused; negative numbers (`-1`, `-0.5`, `-.5`)
  and a lone `-` pass. The check lives in `validate_args` in
  `steps/train/shared/trainer_args.j2`.

- **Legacy `space://steps/openinstruct-sft` on SkyPilot/AWS refuses multi-node builds
  (#683).** The hand-authored step trains on one machine (`accelerate launch
  --num_machines 1`), but nothing checked `num_nodes`, so with `num_nodes: 2` SkyPilot
  provisioned 2 nodes that each trained on their own (the #609 bug, fixed for the framework
  step in #625). It now sets `single_node: true`, and gbserver refuses any resolved
  `num_nodes` other than 1 at step creation. The `skypilot/lsf/ibm-bluevela` copy is
  unchanged: the pinned SkyPilot 0.14.2 has no LSF cloud, so it can't launch (LSF is being
  retired, #631).

- **SkyPilot SLURM: a step's `total_memory_per_node` is sent as `--mem` on clusters that track
  memory (#657).** Before, it was always dropped on SLURM, so jobs got SkyPilot's 1 GB per CPU.
  The built-in `hfpull`/`hfpush` (10Gi) were OOM-killed on BlueVela. gbserver now reads the
  cluster's `SelectTypeParameters` and sends the step's memory only on `CR_*_Memory` clusters;
  `CR_CPU`/`CR_Core` clusters and LSF are unchanged. **Behavior change:** on a memory-tracking
  cluster a step now requests its declared memory, so one that declares more than the partition
  allows sits PENDING instead of running. Set `resources.memory` to override it per step
  (`memory: 0` omits `--mem`). The BlueVela environment's `resources: { memory: 8 }` stopgap
  for hfpull/hfpush is removed. See
  [skypilot-slurm.md](docs/environments/skypilot-slurm.md#step-memory-total_memory_per_node).
- **K8s steps no longer fail for email usernames (ibmid auth) (#630).** The gbstep chart rendered
  `run_metadata.username` verbatim as a label, so the API server rejected the AppWrapper.
  `launch_helm` now passes a sanitized username (`user@x.com` -> `user_x.com`) chart-wide.
- **`space://steps/train/openinstruct-sft` refuses multi-node builds set through
  `launcher_config.num_nodes`, and abbreviated `args` keys (#609).** Before,
  `launcher_config.num_nodes: 2` passed the step's single-node check, so SkyPilot ran two
  independent single-node trainings, and `1.0` was refused. Now both `compute_config` and
  `launcher_config` must be 1 (`1.0` and strings like `"01"` count, as gbserver reads them).
  An `args` key that abbreviates a step-owned flag (`output_d`), is a `no_*` key (it takes no
  value), or is not a bare name is refused at step creation, and the image (`oi-v0.3.0-9`)
  parses `finetune.py`'s flags with prefix matching off, so `learning_rat` fails the run
  instead of setting `learning_rate`. `dataset_cache_mode` is now step-owned and pinned to
  `local`: `hf` pushed the tokenized dataset to the Hub whenever `HF_TOKEN` was set. The
  `Step:` status message now carries the whole progress line (LR, loss, throughput), not just
  `Step: <n>`. The image also moves `Authlib` from 1.9.0 to 1.9.5 for GHSA-8m4g-j4wp-wgcg
  (JWS/JWT forgery with an empty HMAC key). The legacy hand-authored
  `space://steps/openinstruct-sft` assets are unchanged; see #569.

- **Workload-status events now carry the `message` field step monitor rules send (#598).**
  Before, the `Step:` progress events were dropped and gbserver logged a traceback for each
  matching line. These events are now stored and published once per matching log line, and the
  build runner logs the message with the status.

- **`make publish-step` no longer reports a published single-platform image as missing (#568).**
  Without `skopeo`, its image check used `podman manifest inspect`, which fails on a
  single-platform image. It now uses `steps/scripts/registry-tag-status.sh`, the same check as
  `publish-image`.

- **SkyPilot launch crash on non-identifier secret names.** Whole-bag secret injection
  turned every secret name into a task env-var key, so a name such as `rits-access`
  violated SkyPilot's env-key naming rules and failed the launch. Declared secrets are
  mapped to valid env-var names via `secret_names_to_use_as_env_variable`, so hyphenated
  (and otherwise non-identifier) secret names no longer break SkyPilot launches.
- **SSO login with several rest-server workers (#723).** Pending logins lived in one worker's
  memory, so the browser could show "Session not found or expired" or the CLI could poll
  `/status` without end. The new CLI uses the stateless `/oidc/*` endpoints instead.
- **nemoskills: `fetch_pinned` retry and `incomplete` parity (#797 §§5–6).** The
  `fetch_pinned` helper (`wget` shim and `urlopen` guard) retries transport errors
  (`NetworkError`/`RemoteProtocolError`), timeouts and 5xx a few times with backoff,
  keeps the sha256 check on the final body and never retries 4xx. The
  `nemoskills` bridge's `run` now sets `incomplete: true` when any generation
  failed (parity with `lm-eval`'s `incomplete`) and, in that case, adds a
  `generations_failed_note` that ns, not the bridge, scores failed rows as
  empty, wrong answers.

### Security

- **openinstruct-sft and openinstruct-rl images: hashed overrides and a HIGH gate (part of
  #943).** The security pins on top of upstream's lock are installed from a compiled,
  hash-checked `requirements-overrides.txt` (`--no-deps --require-hashes`) instead of by
  version; `make overrides` regenerates it. `litellm` moves to 1.100.4 (GHSA-g5ff-637f-6q2m,
  GHSA-7hp6-4w63-5g45, GHSA-3cv6-jpf6-8222), with `openai`, `boto3` and `pydantic-settings`
  at the versions it needs; `aiohttp` to 3.14.4 and `cryptography` to 50.0.0 (twelve and
  three HIGH advisories); `PyJWT` to 2.15.0 (GHSA-x33g-cr3x-6449); and the `opentelemetry`
  packages to the versions wandb 0.31.2 needs.
  `make scan-image` also fails on a fixable HIGH outside `scan-ignore` and a reviewed
  `scan-baseline` of the existing backlog (#567). New tags `oi-v0.3.0-15` (SFT) and
  `oi-v0.3.0-7` (RL). Step images record their source commit in the
  `org.opencontainers.image.revision` label.

- **datamodel-code-generator 0.25.7 → 0.84.0 in both bfcl venvs (#237).** bfcl-eval pins 0.25.7,
  under 8 fixable HIGH advisories (fixed by 0.81.0); the job venv overrides it
  (`steps/eval/src/core/pyproject.toml`) and the bfcl-v3 side venv compiles it in
  (`bfcl-v3-overrides.txt`). The handlers the step uses never call it; only BFCL's MiniCPM
  handler does, which the step never selects. The 24 accepted ids leave `steps/eval/scan-ignore`;
  the other 17 eval images' install sets are unchanged.
- **Reflected XSS on the legacy SSO `/api/v1/auth/callback` page (#723).** The provider's
  `error_description` was put into the HTML unescaped; it is now escaped.
- **Eval step images: security baseline and a publish gate (#764).** All 19 images
  under `quay.io/granitebuild/steps/eval/<family>/images/{gpu,cpu}` were rebuilt, and the
  recipes pinned `136b0f80` (bird, ifbench and nemoskills: `a3e62a3b`); they now pin
  `f866aa72` (#881). The images:
  - start from a base pinned by digest and take Debian security updates;
  - ship no compiler in the CPU images, and no pip or uv cache in any;
  - raise the shared lock's vulnerable packages to their fixes, and drop wandb, which
    NeMo-Skills declares only for optional logging.

  `make -C steps/eval scan-deps` and `scan-image-*` now gate every publish target (no
  fixable HIGH or above), unless `SKIP_SCAN=true` is given, which each push then says.
  `publish-images` scans every image and checks every tag before the first push. The
  bare push targets it uses refuse on their own. The scanners are pinned:
  - trivy, which rates by GHSA, on the lock and the image;
  - osv-scanner with distill's `osv-gate.py`, which rates by CVSS, on the lock and on
    the environments an image resolves at build time (its `granite-freeze.txt` files).

  Accepted advisories in `steps/eval/scan-ignore` carry an expiry and a package scope
  (`pkg:` purls). Both gates enforce the scope, so an accepted id still fails in any
  other package or version. `osv-gate.py` reads the same optional `exp:` / `pkg:`
  fields, and bare ids keep their old meaning. It also counts an OSV range that ends
  in `last_affected` as fixable when a later release exists.
- **The gbserver image's wandb moves to 0.31.2 (#787).** The bundled `wandb-core` binary of
  0.27.2, which the image shipped before, had HIGH trivy findings; this one has none.
  SkyPilot still caps `click<8.2`, so wandb stays `--no-deps`; the build fails on a broken `import wandb, sky` or
  an unmet requirement other than its `click` floor and `cwevals`. The lineage service and
  indexer now pass `verify=False` to `wandb.login`, as older wandb did by default.
- **The `space://steps/train/openinstruct-sft` Dockerfile moves wandb from 0.31.0 to 0.31.2,
  and nltk from 3.10.3 to 3.10.4 (#786).** 0.31.0's bundled `wandb-core` binary carries
  CVE-2026-78661 (`golang.org/x/net`) and CVE-2026-111943 (Go stdlib), both HIGH, and
  GO-2026-5932; 0.31.2's has no trivy findings. nltk 3.10.4 fixes CVE-2026-128138 (CRITICAL).
  The step pins the new image `oi-v0.3.0-10` (`sha256:b4e9b79e7a23ea7f0aac868258ab30627761eaeafb7053b84907d2cac86fef47`), built with `--no-cache`
  from this Dockerfile.
- **nemoskills: Authorization redaction (#797 §4).** The guards' `Authorization`
  redaction matches the key `Authorization` case-insensitively, optionally quoted
  (`"Authorization"`/`'Authorization'`), followed by optional whitespace, `:` or
  `=`, optional whitespace and an optional opening quote, and redacts the whole
  value, scheme included, to the matching closing quote on the same line — a
  quote after `:`/`=` or directly before the key delimits it, backslash escapes
  honoured (`\"`/`\'` never close) — or to the end of the line if there is no
  such closing quote, as `<key part><redacted>`, preserving any trailing text
  after the closing quote (e.g. `Authorization: <redacted>`,
  `{"Authorization": "<redacted>", "x": 1}`); a bare `Authorization:` with no
  value (whitespace only to the terminator) is left alone and does not redact
  the next line, and the standalone `bearer <token>` rule is unchanged.
- **The orjson advisory PYSEC-2026-4406 is accepted until 2027-03-31 because no release
  fixes it (#770).** Heap buffer overflow in `orjson.dumps()` when closing nested arrays
  (also GHSA-x24x-6cph-g679, CVE-2026-120506), published 2026-12-08. The latest orjson
  release, 3.13.0, is affected; the fix exists only as an upstream commit, which
  osv-scanner counts as a fix, so the gate fails without an entry. The job venv
  (`steps/eval/src/core/uv.lock`) resolves 3.12.0 and the GPU base's vLLM server venv
  (`steps/eval/images/base/vllm/uv.lock`) resolves 3.13.0.

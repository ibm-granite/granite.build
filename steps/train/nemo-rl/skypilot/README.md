# nemo-rl (SkyPilot) — development

> **Using this step?** See [USAGE.md](USAGE.md) for how to reference and configure
> `nemo-rl` in a `build.yaml` (config contract, inputs/outputs, examples). This file
> covers how the step is *built, tested, and published*, and why it is shaped the
> way it is.

A reusable NeMo-RL training step: one step serves every NeMo-RL algorithm (SFT, DPO,
GRPO, PPO, RM), selected by `nemo_rl_config.algorithm` + `config_name`. It runs
inside the public NGC `nemo-rl` release image, so it has no `Dockerfile`. It is
referenced as `space://steps/train/nemo-rl` (the URI follows the nested
`steps/train/nemo-rl` authoring path) and is tested end to end on two clusters, AWS
and IBM BlueVela SLURM. The framework it follows is described in
[steps/README.md](../../../README.md).

## Layout

```
step-template.yaml   the step; renders `${IMAGE_REF}`-free (public-image step)
.gbignore            files gbserver ships without Jinja-rendering (docs, src/)
src/                 shipped with the step (file_mounts), run on the node
  nemo_rl_guard.sh   pre-flight checks on the staged binding paths
  nemo_rl_setup.sh   verify the image carries the NeMo-RL tree; prep dirs
  nemo_rl_run.sh     assemble Hydra argv, train, convert, push, emit marker
  clearml_launch.py  run the driver in-process under ClearML Task.init()
test/                unit tests at the root; one dir per cluster e2e test
  aws-sft/           SFT on a real EC2 GPU instance
  slurm-sft/         SFT on a real SLURM GPU node (site environment)
test-data/           build.yaml exemplar + one fixture dir per cluster test
USAGE.md             user docs; published as the released step's README.md
```

**Why the shell lives in `src/`, not inline in `step-template.yaml`.** The template
only computes *values* with Jinja (algorithm, paths, the overrides map) and passes
them as argv; the scripts do the shell. That keeps every line of shell `bash -n`-able
and unit-testable instead of only renderable. The step's `.gbignore` must list
`src/**` because gbserver runs a strict Jinja pass over the whole merged step
directory, and `nemo_rl_guard.sh` contains literal `{{`/`{%` (its
unrendered-binding detector).

## Generating and publishing the step

No `Dockerfile`, so `image`/`publish-image` are no-ops. The targets that matter:

- `make space` — render a self-contained Space into `space/` (references the step
  as `space://steps/train/nemo-rl`). This is what the cluster tests run against.
- `make publish-step` — promote the step into the committed release trees:
  `configurations/assets/environments/skypilot/steps/train/nemo-rl/` (rendered
  `step.yaml`, `src/`, and `USAGE.md` as `README.md`), plus the cluster tests into
  `test/steps/train/nemo-rl/skypilot/` and their fixtures into `test-data/steps/...`.
- `make check-published` — re-render and diff against the committed trees. CI does
  not run it, so run it after any change to the template, `src/`, `USAGE.md`, or a
  cluster test.

Publishing also requires the step to be listed in the step-inputs inventory in
`test/unit/asset/test_step_inputs_declared.py` (`base_model` required, `dataset`
optional).

## Running the tests

```
make -C steps/train/nemo-rl/skypilot test   # unit tests + both cluster tests
```

The **unit tests** at `test/`'s root need no cluster. They fake `uv` (the node's
only entrypoint into the image) so they can pin the exact argv the step emits:

| Test | Pins |
|---|---|
| `test_nemo_rl_run_sh.py` | Hydra override order, `cluster.gpus_per_node` from `SKYPILOT_NUM_GPUS_PER_NODE`, a fresh checkpoint dir per run, `output_path` and the staged, re-run-safe conversion, converter argv, `hf upload` argv (private by default), and the artifact marker against the shipped monitor's regexes |
| `test_v2_save_format.py` | the V2-only `torch_save` override, resolved in the driver's process through NeMo-RL's own loader (config + overrides) |
| `test_nemo_rl_guard_sh.py` | binding-path rejections on the node (empty or unrendered `base_model`/`dataset`, a dataset without its key) |
| `test_nemo_rl_step_render.py` | the rendered template: render-time config validation (missing keys, bad `output`), the `single_node` declaration gbserver enforces, GPUs left to the build, image ref (including `.sqsh`), guard/run argv |
| `test_exemplar_build.py` | every shipped build.yaml (exemplar and both cluster fixtures) against the step contract |
| `test_clearml_launch.py` | ClearML enablement (`auto`/`on`/`off`), and that the driver runs as `python examples/run_x.py` would (argv, `sys.path[0]`) |
| `test_clearml_rule_parity.py` | the bash install rule (`uv --with clearml`) and the Python import rule agree on every mode × credential combination |
| `test_aws_sft_skip_gate.py` | aws-sft skips unless a Hub-writable `HF_TOKEN` will reach the build |

The **cluster tests** are marked `extended` and skip unless their backend is
available. `make test` and a plain `pytest test/` do **not** deselect `extended`, so
with AWS credentials, or a rendered site environment (`make test-env SITE=<site file>`)
and its SSH key secret, present they provision real resources.
To run only the unit tests, use `pytest test/ -m "not extended"`.

### aws-sft (real EC2)

Skips unless `AWS_PROFILE` or an AWS key pair is exported, and unless the Hub push
can succeed (see the last bullet). To run it:

- `AWS_PROFILE=gb-skypilot`, with the `GB_AWS_*` secrets stored for **the generated
  space**: `~/.granite.build/space_secrets/public/` (`make space` names it `public`,
  common.mk's `SPACE_NAME` default). Files placed directly in `space_secrets/` are
  ignored. Runbook: `docs/environments/skypilot-aws.md`.
- `GB_ENVIRONMENT=STANDALONE`, as `make extended-tests` sets. Under the default
  `DEV`, gbserver records lineage to WandB, which is not configured here, and the
  test fails with "created 0 JobStats".
- For the Hub push: a write-capable `HF_TOKEN` plus
  `GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE=true`. Without both the test skips: the test
  setup would replace the token with a read-only one, and the push would fail with
  403 after the whole training run. The skip cannot check write access itself (no
  network at collection time), so a read-only token still fails at the push.

### slurm-sft (a real SLURM cluster)

Runs against the site environment (`file:site-env`): render it first with
`make -C steps/train/nemo-rl/skypilot test-env SITE=<site file>`. Skips until it is
rendered and the local space holds the SSH key secret the site file names
(`SSH_KEY_SECRET`; `gb secret create <name> --from-file <private key>`), and skips
on SPS CI. It needs:

- The step's image in the environment's shared image cache
  (`<share_path>/enroot/`, the site file's `IMAGE_CACHE_SHARE_PATH`; see "SLURM
  launches from a cached image" below). A cold cache adds a ~72 min import that the
  90-minute timeout does not cover; warm it with one longer run.
- `GB_ENVIRONMENT=STANDALONE`, for the same lineage reason as aws-sft.

## Why the step looks the way it does

Each of these was found by a real-cluster run; the tests that pin them are named so a
change that undoes one fails fast instead of on a GPU node.

- **`torch_save` only for V2 workers.** NeMo-RL's V2 DTensor worker (`_v2: true`, the
  default for SFT/GRPO/PPO) saves sharded HF safetensors with no DCP `.metadata`, and
  `convert_dcp_to_hf.py` requires one. `nemo_rl_run.sh` adds
  `++checkpointing.model_save_format=torch_save` only for a V2 run; V1 workers
  (DPO/RM) reject a non-null `model_save_format` and already write DCP. `++` is
  needed because the key is absent and Hydra runs in struct mode. V2 vs V1 is
  decided by `clearml_launch.py --v2-save-format`, which resolves the config with
  NeMo-RL's own loader (`defaults:` inheritance plus the Hydra overrides) in the
  driver's own process, just before running it: recipe configs inherit `_v2` from a
  parent and a user may override it, and a text grep of the named file misses both.
  Resolving in-process costs no extra interpreter start (slow on SLURM's `.sqsh`
  container fs), and a bad override fails there with the loader's own traceback.
- **Convert into a staging dir, then move.** The converter raises `FileExistsError`
  if `--hf-ckpt-path` exists, so it writes `<output_path>.partial` (cleared first),
  which replaces `output_path` once non-empty. A re-run of the run phase therefore
  replaces the previous model instead of failing on it.
- **A fresh checkpoint dir per run.** `results/<algorithm>/` is removed before
  training. The working dir survives on a warm cluster, and both NeMo-RL's
  auto-resume and checkpoint discovery pick the highest `step_N`, so an earlier
  run's `step_20` would otherwise be resumed from, or registered instead of a later
  run's `step_3`.
- **Config errors fail at step creation.** The launcher prepends the inline
  `hf download` to `setup:`, so a script there runs only after the node is up and
  the base model is downloaded. Config-only checks are `raise_error`s in the
  template's `validate` macro instead, which fail the strict launcher-config fill.
  `nemo_rl_guard.sh` keeps only what is known on the node: the staged binding paths.
- **`hf upload`, not `huggingface-cli`.** The image's `huggingface_hub` removed the old
  CLI.
- **wandb off by default.** The shipped configs default `logger.wandb_enabled: true`,
  which aborts with "No API key configured". The step injects `false` *before* the
  user's overrides, so a user who brings a key can turn it back on.
- **The artifact marker is pinned to the monitor.** A unit test loads
  `src/gbserver/builtins/monitors/skypilot/monitor.yaml` and checks its regexes
  extract the id and path from the script's real output. A prefix the monitor does
  not match registers zero artifacts while the build still reports SUCCESS.
- **GPUs come from the build, once.** The build sets
  `launcher_config.resources.accelerators` (e.g. `"A10G:1"`) or a GPU `instance_type`;
  the template sets none and no `num_gpus_per_node` default (#536). With neither, the
  `validate` macro fails the build at step creation: the node would have no GPU, and
  NeMo-RL would fail only after the image pull and staging. `nemo_rl_run.sh` pins
  NeMo-RL's `cluster.gpus_per_node` from `SKYPILOT_NUM_GPUS_PER_NODE`, which SkyPilot
  sets from the GPUs it allocated (including an `instance_type`'s), so the count is not
  repeated where it could drift. `nemo_rl_config.gpus_per_node` overrides it, and a
  count that is not a whole number is logged rather than dropped silently.
- **SLURM launches from a cached image.** Importing the NGC image inside a GPU job
  can take over an hour, more than a GPU job's preemption window can safely absorb
  on top of training. `slurm-sft` therefore sets no `image_id`: the environment's
  `slurm_image_cache` (#560) imports the step's pinned registry image
  once into a shared `.sqsh`, in a CPU job before the GPU job is submitted, and
  later launches start from that file. `test_exemplar_build.py` checks the fixture
  keeps it that way. An `image_id` that is already a `.sqsh` path still works and is
  used as is: the template adds `docker:`, which SkyPilot's SLURM cloud requires
  before it will read an image, and SkyPilot passes the path to Pyxis
  (`test_nemo_rl_step_render.py` pins both halves).

## The two cluster tests, side by side

`aws-sft` and `slurm-sft` run the same SFT smoke test, so their fixtures differ only
where the cluster forces it:

| | aws-sft | slurm-sft |
|---|---|---|
| environment | `skypilot/aws` | `file:site-env` (rendered from a site file) |
| image | NGC registry ref (pulled at launch) | same ref, launched from the environment's shared `.sqsh` cache |
| GPU | `A10G:1` | `H200:1` (the environment's GPU constraint; calibrated on H200) |
| `step_count` | 1 (aws stages `hf://` inline) | 2 (separate hfpull step) |
| Hub push | yes (`hf_output_repo`) | no |

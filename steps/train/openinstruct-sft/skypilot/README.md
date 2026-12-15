# openinstruct-sft (SkyPilot): development

> **Using this step?** See [USAGE.md](USAGE.md) for how to reference and configure
> `openinstruct-sft` in a `build.yaml` (config contract, inputs and output,
> examples). This file covers how the step is built, tested and published, and why
> it is shaped the way it is.

A reusable SFT step: upstream Open-Instruct `finetune.py` (v0.3.0), single node,
multi-GPU, tracked with ClearML. It is a custom-image step: the `Dockerfile` here
bakes Open-Instruct and `src/` into the image. It is referenced as
`space://steps/train/openinstruct-sft` (the URI follows the nested
`steps/train/openinstruct-sft` authoring path). It has build tests on two clusters,
AWS and IBM BlueVela SLURM. The framework it follows is described in
[steps/README.md](../../../README.md).

## Layout

```
step-template.yaml          the step: config defaults, render-time validation, launcher blocks
macros/validate.j2          the validate macro; setup: and run: both gb-include it
Makefile                    STEP_NAME, REGISTRY, IMAGE_VERSION; includes steps/common.mk
Dockerfile                  the image: CUDA base, pinned Open-Instruct, clearml, src/
.gbignore                   files gbserver ships without Jinja-rendering (docs, src/)
src/                        baked into the image at /opt/openinstruct-sft/
  openinstruct_sft_guard.sh   on-node checks of the staged base_model/dataset paths
  openinstruct_sft_setup.sh   image sanity check: finetune.py present, training stack imports
  openinstruct_sft_run.sh     GPU count, ClearML on/off, accelerate launch, rung watcher, swap, markers
  openinstruct_sft_finalize.py  the saved model made ready to serve: base dtype, tied head, config, tokenizer
  accelerate/                 accelerate configs accelerate_config can name
    fsdp_full_shard.yaml        FSDP full shard, transformer-based wrap
patches/                    build-time patches applied to upstream Open-Instruct
  finetune_local_model.py     skip the Hub pre-fetch for a local model dir
  finetune_no_abbrev.py       turn off argparse's prefix matching (allow_abbrev)
  finetune_tokenized_data.py  --tokenized_data: load a save_to_disk dir
  finetune_reduce_loss.py     --reduce_loss mean|sum
  chat_template_file.py       chat_template_name may be a template file
  finetune_hf_rungs.py        --hf_rungs: save a servable HF model at named epochs or steps
test/                       unit tests at the root; one dir per cluster build test
  test_dockerfile.py
  test_exemplar_build.py
  test_finetune_flags_in_image.py   run in the image; skips without its Open-Instruct source
  test_image_pins_in_image.py       run in the image; skips without its Open-Instruct venv
  test_finetune_local_model_patch.py
  test_finetune_no_abbrev_patch.py
  test_fork_parity_patches.py
  test_finetune_hf_rungs_patch.py
  test_openinstruct_sft_guard_sh.py
  test_openinstruct_sft_run_sh.py
  test_openinstruct_sft_finalize.py  the weight-cast tests run in the image; they skip without torch
  test_openinstruct_sft_setup_sh.py
  test_skypilot_train_openinstruct_sft_render.py
  aws/test_skypilot_aws_train_openinstruct_sft.py                   real EC2 (A10G:1)
  slurm-templated/test_skypilot_slurm_templated_train_openinstruct_sft.py  real BlueVela (H200:1)
test-data/
  build.yaml                exemplar build a user copies (pasted into USAGE.md)
  parameters.yaml           parameters for the exemplar
  aws/build.yaml            aws build test fixture
  aws/buildtest.yaml        aws build test expectations
  slurm-templated/build.yaml       BlueVela build test fixture
  slurm-templated/buildtest.yaml   BlueVela build test expectations
USAGE.md                    user doc; published as the released step's README.md
README.md                   this file; not published
```

## Why the shell lives in src/

The template only computes values with Jinja (paths, the mixer list, the `args`
map) and passes them as argv. The scripts do the shell. So every line of shell is
`bash -n`-able and unit-testable, not only renderable.

Config-only checks are `raise_error()`s in the template's `validate` macro, not
script checks. The launcher prepends the inline `hf download` (aws) to `setup:`, so
a script there runs only after the node is up and the model is downloaded. A
`raise_error` fails the strict launcher fill at step creation instead, before
provisioning. The guard script keeps only what is knowable on the node: the staged
paths. Both `setup:` and `run:` call the guard and validate, because a warm-cluster
re-run renders `run:` without `setup:`. The macros are written once and pulled into
both blocks by `gb-include` lines, which `make space` and `make publish-step` expand
(see [steps/README.md](../../../README.md#sharing-jinja-between-templates-gb-include)):
`validate` is in `macros/validate.j2`; the `args` checks (`validate_args`) and the
`args` argv (`render_args`) are in `steps/train/shared/trainer_args.j2`, shared with
hf-peft-sft; `q()` is in `steps/train/shared/q.j2`, shared with hf-peft-sft and
fms-hf-tuning (a `null` value renders as empty).

`.gbignore` lists `src/**` because gbserver runs a strict Jinja pass over the merged
step directory, and `openinstruct_sft_guard.sh` contains literal `{{` and `{%` (its
unrendered-binding detector). `**/*.md` is listed so the docs can show `{{ ... }}`.

## Image

`quay.io/granitebuild/steps/train/openinstruct-sft/skypilot:oi-v0.3.0-13`. It holds:

| Part | Pin |
|---|---|
| Base | `nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04`, by digest. `devel` because DeepSpeed JIT-compiles its ops. |
| uv | `ghcr.io/astral-sh/uv:0.13.5`, by digest (copied in as a stage). |
| Open-Instruct | allenai/open-instruct tag v0.3.0, commit `26de99604002d6a7b25a2c5f2ee880e388a21dca` (Apache-2.0), at `/opt/open-instruct`. The build fetches exactly that commit and fails if `HEAD` differs. |
| Training stack | `uv sync --frozen` from Open-Instruct's own `uv.lock` into `/opt/open-instruct/.venv`. |
| clearml | `clearml==2.1.12`, installed into the same venv. |
| Security patches | On top of the frozen lock, in the same install RUN: `vllm` uninstalled (the fixed release needs torch 2.11; SFT does not use it); `pillow`, `nltk`, `litellm`, `PyJWT`, `Authlib`, `fastmcp`, `anyio`, `GitPython`, `certifi`, `cryptography`, `aiohttp` upgraded to their first fixed releases, except `Authlib`: 1.9.5, the newest when it was pinned (the first fixed one is 1.9.1). `wandb` is 0.31.2, whose bundled `wandb-core` binary has no trivy findings (0.31.0's carried CVE-2026-78661, CVE-2026-111943 and GO-2026-5932; #786). `oi-v0.3.0-10` is the first tag with these pins (`oi-v0.3.0-9` had `wandb` 0.31.0 and `nltk` 3.10.3). Versions are pinned in the Dockerfile and `test/test_dockerfile.py`, and `test/test_image_pins_in_image.py` checks the built image's venv holds them. `litellm` and `wandb` leave upstream's pins: `litellm` for the first fixed release, `wandb` for its bundled `wandb-core` binary. The copy of `aiohttp` that `ray` vendors for its runtime-env agent (3.13.2, GHSA-63hf-3vf5-4wqf), which SFT never starts, is deleted, so the agent would import the venv's. The NVIDIA Nsight Compute profiler is purged from the CUDA base. |
| Step scripts | `src/` at `/opt/openinstruct-sft/`. |

Why `finetune.py`: it is deprecated upstream in favour of `olmo_core_finetune.py`,
which supports only OLMo and Qwen3 configs (no Granite). The commit pin makes the
deprecation an explicit decision.

Choices in the Dockerfile that look odd, and why:

- **`uv sync --frozen` keeps the default groups.** `open_instruct/utils.py` imports
  `beaker` unconditionally, and `beaker-py` is in the `dev` group at v0.3.0. Dropping
  the groups breaks `import open_instruct`.
- **`OPEN_INSTRUCT_COMMIT`, not `GIT_COMMIT`.** `finetune.py`'s `get_wandb_tags()`
  calls the GitHub search API when `GIT_COMMIT` is set. The step reads
  `OPEN_INSTRUCT_COMMIT` to print it at setup and to emit the
  `open_instruct_commit` metadata.
- **`chmod -R a+rX`.** Pyxis on SLURM runs the container as the job user, not
  root. The venv, uv's managed Python (`/opt/uv-python`, not root's home, since the
  venv's interpreter is a symlink into it) and the scripts are readable by any uid.
- **The venv is first on `PATH`.** That also provides the `hf` CLI the aws
  environment's inline `hf download` uses.
- **Open-Instruct is patched at build time** (the Patches section of this list), by
  six scripts under `patches/`, applied in a fixed order. The build fails if any
  upstream anchor is missing or appears more than once.
  - `finetune_local_model.py`: upstream pre-fetches `--model_name_or_path` with
    `snapshot_download()`, which rejects a local directory, so the pre-fetch is
    skipped when the path is a local dir (the step always passes the staged
    `base_model`).
  - `finetune_no_abbrev.py`: upstream's `HfArgumentParser` leaves argparse's
    `allow_abbrev` on, so a unique prefix in a build's `args` (`learning_rat`) silently
    sets the full flag (`learning_rate`), and a prefix can change meaning when a
    later pin adds a flag. The parser is built with `allow_abbrev=False`, so a
    prefix fails the run as an unrecognized argument. Prefixes of the step-owned
    flags are also refused at render time: that also covers an older or custom
    image set through `image_id`, and fails before provisioning. The render-time
    rule relies on no other `finetune.py` flag being a prefix of a step-owned
    one, which `test_finetune_flags_in_image.py` checks against the image's own
    source. Run it after any Open-Instruct pin bump (see Tests).
  - `finetune_tokenized_data.py`: adds `--tokenized_data <dir>`, which loads a
    `datasets.save_to_disk` dir (a `Dataset`, or a `DatasetDict`'s `train` split)
    with `load_from_disk` in place of tokenizing `dataset_mixer_list`, and keeps only
    the columns training reads (missing ones fail). The step passes it for a bound
    `tokenized_dataset` input, so it is step-owned.
  - `finetune_reduce_loss.py`: adds `--reduce_loss mean|sum`. `mean` (the default)
    keeps upstream's `outputs.loss`; `sum` computes the shifted cross-entropy summed
    over the micro-batch's non-`-100` labels, in fp32. `sum` is refused with
    `sequence_parallel_size > 1`, whose loss path differs, and with
    `use_liger_kernel` (its fused cross-entropy yields no logits; also refused at
    render time).
  - `chat_template_file.py` (`dataset_transformation.py`): a `chat_template_name`
    that is not a built-in name but an existing file is read as the template. The
    tokenizer cache key hashes the resulting template, so a changed file
    re-tokenizes.
  - `finetune_hf_rungs.py`: adds `--hf_rungs epoch:<N>,...|step:<N>,...` and
    `--hf_rungs_dir`. At each rung every rank runs upstream's `save_with_accelerate`
    into `<hf_rungs_dir>/epoch_<N>` (1-based) or `step_<N>`, between barriers, and
    rank 0 then writes `COMPLETED`. A rung past `num_train_epochs` or
    `max_train_steps` fails before the first step; a `hf_rungs_dir` overlapping
    `output_dir` is refused, so upstream's checkpoint cleanup cannot remove a rung.
    The run script's watcher finalizes and registers each rung (USAGE.md, "Rungs").

  The tokenized-data, reduce-loss and chat-template-file patches bring the step to
  parity with recipes written for a forked `finetune.py`; USAGE.md maps the fork's
  flags. `src/accelerate/` holds the
  accelerate configs `accelerate_config` can name (FSDP full shard).

**Security trade-off.** The base is Ubuntu, not UBI or a minimal image. SkyPilot
bootstraps itself by running `apt-get` inside the container, so a UBI/RPM base fails
provisioning. The mitigations:

- every base is pinned by digest (`test_dockerfile.py` checks this);
- `apt-get upgrade` runs at build time;
- the container runs as **root**, like the repo's other step images. A non-root
  default `USER` does not work under SkyPilot's docker runtime: SkyPilot sets the
  container up as root and saves root's environment (`HOME=/root`) to
  `/etc/profile.d`, so the non-root user logs in with `HOME=/root` and provisioning
  fails. The VM exists for one job and is torn down after; Pyxis on SLURM still runs
  the container as the job user. Restoring a non-root user needs a SkyPilot fix
  (#566);
- files under `/opt` are readable by any uid but writable only by root;
- the image is scanned for vulnerabilities before `make publish-image` (below).

### Scanning

Scan every image before `make publish-image`:

1. Run the team's container scanner on the built image.
2. As a stop-gap, run `trivy image --severity CRITICAL,HIGH <ref>`.
3. Do not publish with a fixable CRITICAL in a package the Dockerfile controls (the
   apt layer, clearml, the security-patched venv packages listed under Image, the
   step scripts).
4. Record the CRITICAL and HIGH counts in the PR.

A fixable CRITICAL in a package that comes from upstream's lock is fixed by
upgrading that package on top of `uv sync --frozen` in the install RUN (or removing
it when SFT does not use it and the fix would move the training stack), then
rebuilding and rescanning. Check quay's own scan of the pushed tag too: its
database differs from trivy's (it flagged `Authlib`, `certifi` and `cryptography`
CRITICALs that trivy did not, fixed in `oi-v0.3.0-5`; and an `Authlib` 1.9.0 one,
GHSA-8m4g-j4wp-wgcg, that trivy rates HIGH, fixed in `oi-v0.3.0-8`). When quay's
scan of a tag fails on quay's side (status `failed`, no report), check the venv's
Python packages against the OSV database, the source quay uses for Python.

Result for `oi-v0.3.0-13` (trivy 0.76.2 and osv-scanner 2.7.1, both run 2026-12-15 on
the published tag). `-13` adds the `--hf_rungs` patch to `finetune.py` and the rung
watcher to `src/`. Its deb packages are `-12`'s, but three Python packages moved,
because the build resolved them anew: `aiofile` 3.12.3 to 3.14.0 and `caio` 0.12.10 to
1.0.0 (nothing in the venv requires `aiofile`), and `uncalled-for` 0.6.4 to 0.7.0 (a
dependency of `fastmcp`).

- trivy (CRITICAL+HIGH): 0 fixable CRITICAL. 49 CRITICAL have no fix, all in Ubuntu's
  `linux-libc-dev`. 885 HIGH, 83 of them fixable, tracked in #567. That is `-11`'s
  picture under a newer vulnerability DB.
- OSV, over the venv's 314 Python packages: no CRITICAL; the three moved packages
  have no advisory.
- quay's scan of the pushed tag failed on quay's side ("The manifest for this tag
  could not be scanned for vulnerabilities"), so the OSV check above stands in for it.

Result for `oi-v0.3.0-12` (trivy 0.76.2 and osv-scanner 2.7.1,
both run 2026-12-12): the same as `-11`'s below. `-12` adds only the finalize script
to `src/`; its packages are `-11`'s.

Result for `oi-v0.3.0-11` (trivy 0.76.2 and osv-scanner 2.7.1, both run 2026-12-11
on the `--no-cache` build):

- trivy (CRITICAL+HIGH): 0 fixable CRITICAL. 48 CRITICAL have no fix, all in Ubuntu's
  `linux-libc-dev`. 883 HIGH, 83 of them fixable, tracked in #567. The counts are
  higher than `-10`'s because the vulnerability DB is newer; the packages the
  Dockerfile controls carry no CRITICAL.
- OSV, over the image's Python packages: no CRITICAL. A first scan of `-11` found
  one, GHSA-63hf-3vf5-4wqf in `aiohttp` (3.13.3 in the venv, 3.13.2 vendored by
  `ray`), which trivy rates HIGH; `aiohttp==3.13.4` and deleting the vendored copy
  fixed it.
- quay's scan of the pushed tag (status `scanned`): no Critical; 139 High, all with a
  fix.

Result for `oi-v0.3.0-10`, the previous image (trivy 0.76.2, vulnerability DB
updated 2026-11-27 07:06 UTC, scanned when built):

- trivy (CRITICAL+HIGH): 0 fixable CRITICAL. 26 CRITICAL have no fix, all in Ubuntu's
  `linux-libc-dev` (kernel UAPI headers, needed by DeepSpeed's JIT build). 621 HIGH,
  95 of them fixable, tracked in #567. The bundled `wandb-core` binary has no findings.
- Same-DB comparison with `-9`: rescanned with that DB, `-9` had 29 CRITICAL (3 fixable)
  and 708 HIGH (182 fixable); `-10` has 26 CRITICAL (0 fixable) and 621 HIGH (95
  fixable) (measured in #791, same trivy and same DB for both images). The `-9`
  numbers below were taken with an older DB, so they do not compare directly with these.
- The OSV and quay checks were not re-run for `-10`.

Result for `oi-v0.3.0-9`, the previous image:

- trivy (CRITICAL+HIGH): 0 fixable CRITICAL. 18 CRITICAL have no fix, all in Ubuntu's
  `linux-libc-dev` (kernel UAPI headers, needed by DeepSpeed's JIT build). 562 HIGH,
  81 of them fixable (70 Python packages, 9 jar, 2 Go binaries), tracked in #567.
- OSV, for all 316 Python packages in the venv: none has a CRITICAL advisory.
- quay's scan of the tag stayed `queued` (the `-8` scan ended `failed` on quay's side).

Build a published image with `podman build --no-cache`. A cached build reuses an
old `apt-get upgrade` layer: a cached `-7` build had a fixable `linux-libc-dev`
CRITICAL and 44 fixable Ubuntu HIGHs that the no-cache build does not.

### Bumping IMAGE_VERSION

The Makefile's `IMAGE_VERSION` is a stable version (`oi-v0.3.0-13`), not the
per-commit git SHA. The image is large, and BlueVela caches a `.sqsh` per tag
(each new tag means a fresh cold import), so it must not churn on unrelated commits.

- Bump the suffix (`-1` to `-2`) when the Dockerfile or `src/` changes.
- Bump the prefix with the Open-Instruct pin (for example `oi-v0.4.0-1`).

After a bump, publish the image, then re-run `make publish-step`. BlueVela
re-imports the new tag automatically on its next run (see
[BlueVela image cache](#bluevela-image-cache)).

## Publishing the image

The image is `$(REGISTRY)/steps/train/openinstruct-sft/skypilot:<IMAGE_VERSION>`:
`steps/common.mk` gives every custom step its own repository, named after the step
directory, and the tag is `IMAGE_VERSION`. The repository must be public (SkyPilot
pulls anonymously); see `steps/README.md`, "A custom image-based step's image repository".

Log in first (`podman login quay.io/granitebuild`, or `REGISTRY_USER` /
`REGISTRY_PASSWORD` in the environment; see `steps/README.md`, "Registry
credentials"), then:

```bash
make -C steps/train/openinstruct-sft/skypilot image publish-image
sh steps/scripts/registry-tag-status.sh quay.io/granitebuild/steps/train/openinstruct-sft/skypilot:oi-v0.3.0-13
```

`publish-image` refuses a tag that already exists, so bump `IMAGE_VERSION` (see
above) before publishing a changed image. Run `registry-tag-status.sh` with no
credentials: `present` means the image pulls anonymously.

The image is large (CUDA, torch, DeepSpeed and flash-attn wheels). A local
build needs well over 60 GB free in the podman machine.

`make publish-step` refuses a custom-image step until its `IMAGE_REF` exists on the
registry, so publish the image first. Run `make check-published` after any change
to the template, `src/`, `USAGE.md` or a build test.

## BlueVela image cache

The `bluevela` SLURM environment's `slurm_image_cache` block (#560) caches the
step's registry image as `/proj/granite-build/g4os/enroot/<image>.sqsh`. A cold cache
is filled by a CPU import job before the first GPU job (gbserver waits up to 5 h,
queueing included); later launches start the container from the `.sqsh` in seconds.
Bumping `IMAGE_VERSION` therefore needs nothing on BlueVela: the next run imports
the new tag. To force a re-import of an unchanged tag, delete its `.sqsh` there.
See `docs/environments/skypilot-slurm.md`, "slurm_image_cache".

## How ClearML is wired

Open-Instruct has no ClearML option, and `finetune.py` assumes wandb when tracking
is on. With `--with_tracking`, upstream `finetune.py`:

- calls `maybe_use_ai2_wandb_entity()`, which calls `wandb.login()`, when
  `--wandb_entity` is unset;
- calls `accelerator.get_tracker("wandb")`, which raises `ValueError` if no wandb
  tracker exists, and reads `wandb_tracker.run.url`.

So ClearML runs as accelerate's built-in ClearML tracker, next to a disabled wandb
tracker. When ClearML is on, `openinstruct_sft_run.sh` passes:

```
--with_tracking --report_to wandb clearml --wandb_entity none
```

and always exports `WANDB_MODE=disabled`. wandb becomes a no-op (`run.url` is
`None`), `--wandb_entity` skips the login, and accelerate's ClearML tracker gets all
scalars and hyperparameters. The project and task come from `CLEARML_PROJECT` and
`CLEARML_TASK`, which the script exports from `clearml_project`/`clearml_task_name`
(defaults `openinstruct-sft`/`finetune`). When ClearML is off, no tracking flags
are passed.

Verified 2026-10-23 by a CPU spike: accelerate with wandb disabled and
`CLEARML_OFFLINE_MODE=1` ran with no error, and the offline session recorded
`train/loss`.

## Tests

The unit tests at `test/`'s root need no cluster or image. They stub `accelerate`,
`nvidia-smi` and the venv Python, so they pin the exact argv the step emits.

| Test | Pins |
|---|---|
| `test_dockerfile.py` | every `FROM` digest-pinned; Open-Instruct pinned to a full commit and checked after fetch; `uv sync --frozen` and an exact `clearml==` pin; no `USER` and no `useradd` (runs as root); `OPEN_INSTRUCT_COMMIT` set and no `GIT_COMMIT`; every script the template calls exists in `src/`; every file under `patches/` runs, before `uv sync` |
| `test_finetune_flags_in_image.py` | run in the image (it skips without `/opt/open-instruct`; see its docstring for the `podman run` line): no `finetune.py` flag is a prefix of a step-owned one, every step-owned flag still exists, and the real `HfArgumentParser` built with the patched arguments refuses `--learning_rat` and parses `--learning_rate`. Run it after building the image and after any Open-Instruct pin bump |
| `test_image_pins_in_image.py` | run in the image (it skips without `/opt/open-instruct/.venv`; see its docstring for the `podman run` line): every `name==version` the Dockerfile passes to `uv pip install` (clearml and the security pins, which upstream's lock does not cover) is the version installed in the venv, and `vllm` is absent. Run it after building the image |
| `test_finetune_local_model_patch.py` | the build-time pre-fetch patch applies once, refuses an upstream change, refuses a second apply |
| `test_fork_parity_patches.py` | the `tokenized_data`, `reduce_loss` and chat-template-file patches, run on stand-ins of upstream's code: each applies, behaves (load and column selection, sum vs mean and the `sequence_parallel_size` and `use_liger_kernel` refusals, a file read as the template), refuses an upstream change and a second apply; the summed-loss value test needs torch and skips without it |
| `test_finetune_hf_rungs_patch.py` | the `--hf_rungs` patch, run on a stand-in of upstream's training loop: no rungs saves only the final model; epoch rungs are 1-based and step rungs land on their optimizer step (the last step too, before the `max_train_steps` break); each is saved between barriers and then marked `COMPLETED`; an unreachable rung fails before training; malformed lists, a missing `hf_rungs_dir` and one overlapping `output_dir` are refused; it refuses an upstream change and a second apply |
| `test_finetune_no_abbrev_patch.py` | the build-time `allow_abbrev` patch, run on a stand-in of upstream's `__main__`: an abbreviation is expanded before the patch and refused after it, full flags still parse; it refuses an upstream change and a second apply |
| `test_skypilot_train_openinstruct_sft_render.py` | the template rendered with gbserver's strict renderer: identity and I/O schema, the shared monitor and its `Step:` rule (a real `finetune.py` progress line through gbserver's log parser gives the whole line as the message), no GPU request, both blocks pull in the shared macros, the `single_node` declaration (gbserver refuses 2 nodes; the template leaves `num_nodes` to it), the `docker:` prefix (including `.sqsh`), valid bash, every `raise_error` (data source, mixer and splits shape, `output`, no GPU request, `deepspeed_config`, `clearml_enabled`, step-owned flags and their `no_*` forms, any other `no_*` key, abbreviations of step-owned flags, non-bare keys, map and empty-list `args`, malformed `hf_rungs`, `rungs_path` without it, a bad watch interval), flags sharing a step-owned stem still pass, and the guard and run argv (defaults, bound dataset, splits, `args` rendering, ClearML mode, output path) |
| `test_openinstruct_sft_guard_sh.py` | staged-path checks: empty or unrendered `base_model`, missing dir, no `config.json`, missing dataset, a `tokenized_dataset` that is missing, unrendered or not a `save_to_disk` dir, a missing `chat_template_path`, unknown option; valid paths pass silently |
| `test_openinstruct_sft_setup_sh.py` | the image check: passes on a good image, fails without `finetune.py` or when the training stack does not import |
| `test_openinstruct_sft_run_sh.py` | the `accelerate launch` argv and cwd, step-owned flags before build args, no-DeepSpeed, GPU count (SkyPilot, `nvidia-smi` fallback, none), ClearML off/on/auto and default names with `WANDB_MODE=disabled`, the staging swap and re-run, refusing a non-model `output_path` or one overlapping `base_model` (same, inside, containing, via a symlink, or at the staging dir), no marker without a model, the finalize call on the staged model before the swap (and nothing registered when it fails), the markers last and absolute, an `accelerate_config` passed as `--config_file` and refused with DeepSpeed, a `/` or a missing file; rungs: off by default, each complete rung finalized and registered as `<output-id>_<unit>_<N>` (mid-run, before training ends) before the final model, a rung never written or not `COMPLETED` or not finalizable fails the step, rungs written before a training failure stay registered, a previous run's rungs cleared, a `rungs_path` holding other files or overlapping the output, staging dir or base model refused, malformed `--hf-rungs` and watch intervals refused |
| `test_openinstruct_sft_finalize.py` | the finalize rules: RoPE and other nested numeric values copied to the top level of `config.json` (a disagreeing pair refused), `use_cache` on, the `__float__` sentinel dropped, the base model's dtype recorded as `dtype` and `torch_dtype`, `padding_side` right, load-time keys removed, `TokenizersBackend` renamed, `tokenizer.json`'s truncation and padding cleared; a base model with no dtype keeps the weights, one with an unknown dtype or a model with no weights is refused; the same results as `space://steps/aux/hf-export`'s rules (skips without that source); the weight cast (float tensors only, unchanged files untouched, a sharded index's `total_size`) and the tied `lm_head.weight` (dropped when bit-identical to the input embedding, also from its own shard with the index rewritten; refused when it differs; left alone untied, with no `tie_word_embeddings`, or with no single matching embedding) need torch and skip without it |
| `test_exemplar_build.py` | every shipped build.yaml (exemplar and both fixtures) against the contract: step URI, `output` names a model output, exactly one data source, `base_model` bound, GPUs requested, no step-owned `args` (parsed from the template's `owned` list, 20 names), single node, the BlueVela GPU matching the environment's constraint, every exemplar parameter defined |

Run the unit tests only with `-m "not extended"`, and with AWS credentials unset.
`make test` and a plain `pytest test` do not deselect `extended`, so with AWS
credentials or the BlueVela key present they provision real clusters:

```bash
cd steps/train/openinstruct-sft/skypilot
env -u AWS_PROFILE -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY \
  pytest test -m "not extended"
```

The two build tests are marked `extended` and train three steps on a real GPU. Both
need the image published first.

| | aws | slurm-templated |
|---|---|---|
| environment | `skypilot/aws` | `home/environments/skypilot-slurm` |
| image | quay.io ref, pulled at launch | registry ref, cached as a shared `.sqsh` (`slurm_image_cache`) |
| GPU | `A10G:1` | `{{ environment.variables.GPU_TYPE }}:1` (the environment's GPU model), `memory: "64"` |
| data | `dataset_mixer_list` (HF id) | bound `dataset` input |
| DeepSpeed | ZeRO-3 (default) | none (`deepspeed_config: ""`) |
| ClearML | `auto` (off without creds) | `true`, `CLEARML_OFFLINE_MODE=1` |
| `step_count` | 1 (hf:// staged inline) | 3 (two hfpull steps + the step) |

Both check the `model` artifact and the `open_instruct_commit` metadata. The
BlueVela `step_count` is calibrated (3) against a green run (build 5cf7d460).

### aws

Skips unless AWS credentials are in the environment. Credentials go in the
generated space's secrets, per `docs/environments/skypilot-aws.md`.

```bash
export AWS_PROFILE=gb-skypilot
make -C steps/train/openinstruct-sft/skypilot space
cd steps/train/openinstruct-sft/skypilot && PYTHONPATH=src \
  python -m pytest -s test/aws -k test_runner    # with the repo .venv active
```

`make test` would also rebuild the image (needs >60 GB free); the direct pytest call
reuses the published image.

### slurm-templated

Marked `ibm`. Skips unless the BlueVela key for the `granitebuild` functional ID is
at `~/.ssh/ibm-bluevela.key`, and skips in CI. A cold image cache adds an
import job before the GPU job (about 10 minutes, plus CPU-partition queueing; see
[BlueVela image cache](#bluevela-image-cache)).

```bash
make -C steps/train/openinstruct-sft/skypilot space
cd steps/train/openinstruct-sft/skypilot && PYTHONPATH=src \
  python -m pytest -s test/slurm-templated -k test_runner    # with the repo .venv active
```

`make test` would also rebuild the image (needs >60 GB free); the direct pytest call
reuses the published image.

## Follow-ups

- **More environments.** Build tests for K8s, SkyPilot-K8s and LSF. Issue #229
  stays open for them.
- **Multi-node.** The step is single-node only (`compute_config.num_nodes` and
  `launcher_config.num_nodes` must be 1).
- **Non-root image (#566).** Blocked on a SkyPilot fix; see Security trade-off.
- **Fixable HIGH and MEDIUM findings in the image (#567).** See Scanning.
- **`publish-step`'s image check without skopeo (#568).** It reports a published
  single-platform image as missing, so this step was published with
  `PUBLISH_REQUIRE_IMAGE=false`.
- **Legacy recipe compatibility (#569).** The 8 `recipes/granite4-350m/{lsf,aws}/sft*`
  builds use the hand-authored `space://steps/openinstruct-sft` (the
  `home/environments/skypilot-lsf` and `skypilot/aws` assets, unchanged here). They
  depend on:
  - fork-only `finetune.py` flags: `--tokenized_data` (pre-tokenized data),
    `--padfree`, `--reduce_loss`, `--hf_dir`, `--chat_template <file>`;
  - FSDP with `fsdp_accelerate_mamba.yaml` for granite-4;
  - the `sft_config.*` keys and the `model`/`checkpoint`/`final` names.

  Carrying them over needs a pre-tokenized `tokenized_data` input (a fork image or
  an upstream patch), FSDP, a chat-template file option, and a translation layer
  for the old names. The two steps do not collide: `space://steps/openinstruct-sft`
  never resolves to this nested step, because step names resolve by longest prefix.

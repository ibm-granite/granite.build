# data-validate (SkyPilot; SLURM declared but not yet exercised; LSF work in progress)

Checks that a pinned corpus, one built by an earlier run and reused by this one, was
built the way this build would have built it. It reads the corpus's
`corpus_manifest.json`, compares it against this build's teacher, prep policies and
retagged tokenizer, and fails on any mismatch. It runs before any GPU allocation is held,
so a stale or mismatched corpus fails in seconds rather than after a training run.
CPU-only, standard library only, and it needs no trainer source.

It is a `data_processing` step that declares SkyPilot's SLURM and LSF backends
(`subtypes: [lsf, slurm]`) and runs on CPU. It has no SLURM build
test and no cluster run is recorded yet; its unit tests (`test/test_check_corpus_pin.py`, which runs the check script locally,
and `test/test_step_template.py`) cover it. The `lsf` subtype is kept as work in progress —
SkyPilot-LSF support was removed in #942 and no LSF cluster is available.

> **Developing or testing this step?** See `steps/train/distill/data-validate/skypilot/README.md`
> in the granite.build repository for how the step is generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/train/distill/data-validate` URI:

```yaml
steps:
  - step_uri: space://steps/train/distill/data-validate
```

## Config contract (`pin_check_config`)

All fields live under the step's `config.pin_check_config`. Use the same values the
recipe would pass to corpus prep: a pin check fed different values from the prep it
stands in for checks the wrong thing.

### Required

| Field | Type | Purpose |
|---|---|---|
| `corpus_dir` | string | The pinned corpus directory, holding `corpus_manifest.json`, `train.jsonl` and (when the corpus has an eval split) `eval.jsonl`. A directory with no `corpus_manifest.json` fails immediately. |
| `teacher_model` | string | The teacher this build distils from. Its basename (trailing `/` ignored) must equal the manifest's `tokenizer_identity`. |
| `max_length` | integer | Must equal the manifest's `policies.max_length`. The default `0` never matches a real corpus. |
| `think_policy` | string | Must equal the manifest's `policies.think_policy`. |
| `documents_policy` | string | Must equal the manifest's `policies.documents_policy`. |
| `eval_fraction` | number | Must equal the manifest's `eval_fraction`, and decides whether `eval.jsonl` must exist. The default `0.0` matches only a corpus prepped without an eval split. |

The retagged tokenizer is no longer a config field; it is the required `tokenizer` target
input, byte-compared against the manifest's `tokenizer_path` when that directory still
exists — see [Inputs](#inputs) below.

### Optional

| Field | Type | Purpose |
|---|---|---|
| `output_dir` | string | Where `corpus_pin.json` is written. A relative path lands under `$GB_BUILD_WORKDIR`. Default: `corpus-pin`. |
| `python` | string | The interpreter in the image. Default: `/stage/.venv/bin/python`. |

## Inputs and outputs

### Inputs

The step declares one required input, read as `{{ bindings.tokenizer.binding.path }}`:

| Input | Required | Type | Typical source |
|---|---|---|---|
| `tokenizer` | yes | model | `align.retagged_student` (the `space://steps/train/distill/tokenizer-align` step) |

The binding is also the ordering edge that guarantees align has run before the
comparison is made. `corpus_dir` and `teacher_model` stay config keys: the first names
the pinned directory, the second is compared by basename only.

The shipped recipes also declare `pinned_corpus` — a direct `uri:` to the corpus's
`train.jsonl` (`type: dataset`) — so the pinned corpus appears in the build's lineage.
The step accepts extra inputs like this one (`allow_unknown: true`).

`pin_check_config.tokenizer_dir` is no longer read; a target that still sets it fails at
run time with a message naming the input to bind instead.

### Outputs

| Output | Type | What it is |
|---|---|---|
| `pin_check` | `fileset` | `<output_dir>/corpus_pin.json`, written only on acceptance. It records the corpus directory, `accepted: true`, which tokenizer check ran, and the manifest's tokenizer identity, policies, eval fraction, seed, counts and splits. |

`src/check_corpus_pin.py` registers it with:

```
GB_ARTIFACT_ID:pin_check GB_ARTIFACT_PATH:<output_dir>/corpus_pin.json
```

Bind `pin_check` into every target that reads the pinned corpus (in the shipped recipes:
the SFT and GOLD training targets and the baseline eval). That makes the check an
ordering edge rather than a suggestion: nothing can train on the corpus before it is
accepted.

## Working directory and paths

The run block sets `WORK` to `$GB_BUILD_WORKDIR` (falling back to the current directory).
A relative `output_dir` becomes `$WORK/<output_dir>`; it is created before the check runs.
`src/` is baked into the shared CPU image and the workload runs
`python $DISTILL_HOME/steps/data-validate/check_corpus_pin.py` with the config values as positional arguments.
`corpus_dir` and `teacher_model` are used as given, so pass absolute paths; the
`tokenizer` input's resolved binding path is used the same way.

## Example build.yaml

```yaml
granite.build:
  name: data-validate-example
  version: 0.0.1
  targets:
    data-validate:
      environment_uri: space://home/environments/skypilot-slurm
      inputs:
        pinned_corpus:
          uri: "env://<shared-fs>/run/corpus/train.jsonl"
          type: dataset
        tokenizer:
          binding: align.retagged_student
      outputs:
        pin_check:
          uri: "env://{{ binding.path }}"
          type: fileset
      steps:
        - step_uri: space://steps/train/distill/data-validate
          config:
            compute_config: {num_nodes: 1, num_cpus_per_node: 4}
            launcher_config:
              resources: {memory: 32}
            pin_check_config:
              corpus_dir: <shared-fs>/run/corpus
              teacher_model: <shared-fs>/models/<model>
              max_length: 4096
              think_policy: keep
              documents_policy: keep
              eval_fraction: 0.005
              output_dir: <shared-fs>/run/corpus-pin
    train:
      inputs:
        pin_check: {binding: data-validate.pin_check}
      # ...
```

The `align` target is a `space://steps/train/distill/tokenizer-align` target defined elsewhere
in the same build.

## Notes and limitations

### When to use it

When a recipe skips corpus prep and reads an existing corpus directory instead. The
corpus is defined by the retagged tokenizer and by the prep policies: the rows were
rendered through that chat template, the assistant masks were built with that tokenizer,
and rows (5,908 in the reference corpus) were dropped for exceeding that `max_length`. A pin taken from a run that
differed in any of those trains on a corpus this build does not describe, and every
metric downstream would still look normal.

### What it checks

- `train.jsonl` is present, and so is `eval.jsonl` when `eval_fraction > 0`. Corpus prep
  writes `eval.jsonl` only when `eval_fraction > 0`, so without an eval split its absence
  is the consistent state.
- The manifest's `tokenizer_identity` is the basename of `teacher_model`.
- `max_length`, `think_policy` and `documents_policy` match the manifest's `policies`, and
  `policies.completion_boundary` is `last_message`. That one is not a parameter: the
  recipes hard-code `last_message` because the eval measures divergence over the final
  assistant turn.
- `eval_fraction` matches the manifest's (compared as a float).
- When the manifest's `tokenizer_path` still exists, its `tokenizer.json` and
  `chat_template.jinja` are byte-identical (SHA-256) to the ones in the `tokenizer` input; a file
  missing on either side is a mismatch. When `tokenizer_path` no longer exists, that
  comparison is skipped — a pin should outlive the build that produced it — and
  `corpus_pin.json` records `identity-only (pinned tokenizer_path no longer on disk)`
  instead of `byte-compared against the pinned tokenizer_path`.

The reasoning behind each comparison is in `src/check_corpus_pin.py`.

### Failures

Every mismatch is reported in one run, under a `CORPUS-PIN REJECTED <corpus_dir>` line,
and the target fails with `FATAL [data-validate]: N mismatch(es) between this build
and the pinned corpus manifest`. A directory with no `corpus_manifest.json` fails
immediately with `FATAL: no corpus_manifest.json under <corpus_dir>`. On acceptance the
log shows `CORPUS-PIN ACCEPTED <corpus_dir> (<mode>)`.

### No source delivery

The step is stdlib-only and CPU-only, and needs no trainer source; its script is baked into
the shared CPU image under `$DISTILL_HOME` (`/opt/distill`).

## Running as root

This step's image (`quay.io/granitebuild/steps/train/distill/images/cpu`) defaults to `DISTILL_UID=0` (root). On SLURM/enroot that
is the expected behaviour: the containers run against group-shared
filesystems and a shared HF cache whose group membership a fixed uid cannot assume. On
Kubernetes or plain docker, where running as root is the actual exposure, build the image
with `--build-arg DISTILL_UID=1000` (see `steps/train/distill/images/cpu/Dockerfile`) or set `securityContext.runAsUser` in the
pod spec.

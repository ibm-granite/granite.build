# preflight-check (SkyPilot; SLURM declared but not yet exercised; LSF work in progress)

Runs one of three cheap checks on a checkpoint, used to settle questions before a
distillation run is spent on them. It trains nothing and produces no artifact: the
answer is a `PROBE VERDICT` line in the target's log.

| probe | question | needs |
|---|---|---|
| `load-student` | does the model load in this image, with FlashAttention-2 and with eager attention? | 1 GPU |
| `tokenizer` | does the checkpoint's declared `tokenizer_class` change how text is split into tokens? | CPU |
| `tokenizer-fit` | which way of splitting do the checkpoint's weights prefer, measured by NLL per byte? | 1 GPU |

It has no SLURM build test and no cluster run is recorded yet; its tests
(`test/test_distill_probe.py`, and `test/test_step_template.py`) cover the probe scripts.

> **Developing or testing this step?** See `steps/train/distill/preflight-check/skypilot/README.md` in
> the granite.build repository for how the step is generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/train/distill/preflight-check` URI:

```yaml
steps:
  - step_uri: space://steps/train/distill/preflight-check
```

## Config contract (`probe_config`)

All fields live under the step's `config.probe_config`.

### Required

| Field | Type | Purpose |
|---|---|---|
| `probe` | string | Which probe to run: `load-student`, `tokenizer` or `tokenizer-fit`. Any other value, including the empty default, fails the step. |
| `checkpoint` | string | An HF checkpoint directory. It is only read: the tokenizer probes edit a scratch copy. An empty value fails the step. |

### Optional

| Field | Type | Purpose |
|---|---|---|
| `corpus` | string | A JSONL of `{"messages": [...]}` rows. **Required for `tokenizer-fit`**, which fails without it; ignored by the other two probes. Default: `""`. |
| `rows` | integer | `tokenizer-fit` only: how many rows of `corpus` to score; at least 1. Default: `200`. |
| `python` | string | Interpreter in the image that runs the probe. Default: `/stage/.venv/bin/python`. |

## Inputs and outputs

### Inputs

The step declares no named inputs (`inputs: {allow_unknown: true}`): it is a diagnostic
run against literal paths, not a pipeline stage. It reads the `checkpoint` directory and,
for `tokenizer-fit`, the `corpus` file, both given as plain paths in `probe_config` that
must be visible on the compute node (for example on the cluster's shared filesystem). A target
that wants to probe an upstream target's output can set either field to
`{{ bindings.<name>.binding.path }}` after declaring the input on the target.

### Outputs

None. The step registers no artifact. The result is the `PROBE VERDICT` line in the
workload log (along with the other `PROBE ...` lines each probe prints):

| probe | verdict line | meaning |
|---|---|---|
| `load-student` | `PROBE VERDICT loaded=flash_attention_2,eager` | the attention implementations that loaded; `loaded=NONE` means neither did |
| `tokenizer` | `PROBE VERDICT differing=N/M` | `N > 0`: the declared class splits text differently, so any eval recorded with it needs a tokenizer-control comparison |
| `tokenizer-fit` | `PROBE VERDICT nll_per_byte asis=… pinned=… prefers=… ratio=…` | `prefers=pinned`: the declared class is the mismatch and pinning fixes it; `prefers=asis`: pinning would be a regression |

The target succeeds whatever the verdict is. A wrong answer is a finding to read, not
a failure. It fails only on bad arguments, for example `tokenizer-fit` without a
`corpus`, or when the probe itself crashes.

## Working directory and paths

`run` starts in the step's per-run working directory. The step's `src/` is baked into the
shared GPU image, and `run` invokes `python $DISTILL_HOME/steps/preflight-check/distill_probe.py <probe>
--checkpoint ... --corpus ... --rows ...`. `checkpoint` and `corpus` are passed through
unchanged, so give absolute paths. The step writes nothing to the working directory;
the tokenizer probes make their scratch copy of the checkpoint in a temporary
directory.

## Example build.yaml

One target per probe. All three can run against the same checkpoint in one build:

```yaml
granite.build:
  name: preflight-check-example
  targets:
    load-student:
      environment_uri: space://home/environments/skypilot-slurm
      steps:
        - step_uri: space://steps/train/distill/preflight-check
          config:
            compute_config: {num_nodes: 1, num_gpus_per_node: 1}
            launcher_config:
              resources: {accelerators: "{{ environment.variables.GPU_TYPE }}:1", memory: 256}
            probe_config:
              probe: load-student
              checkpoint: <shared-fs>/run/checkpoints/epoch_hf_2
    tokenizer:
      environment_uri: space://home/environments/skypilot-slurm
      steps:
        - step_uri: space://steps/train/distill/preflight-check
          config:
            compute_config: {num_nodes: 1, num_cpus_per_node: 2}
            launcher_config:
              resources: {zone: "{{ environment.variables.CPU_PARTITION }}", memory: 32}
            probe_config:
              probe: tokenizer
              checkpoint: <shared-fs>/run/checkpoints/epoch_hf_2
    tokenizer-fit:
      environment_uri: space://home/environments/skypilot-slurm
      steps:
        - step_uri: space://steps/train/distill/preflight-check
          config:
            compute_config: {num_nodes: 1, num_gpus_per_node: 1}
            launcher_config:
              resources: {accelerators: "{{ environment.variables.GPU_TYPE }}:1", memory: 256}
            probe_config:
              probe: tokenizer-fit
              checkpoint: <shared-fs>/run/checkpoints/epoch_hf_2
              corpus: <shared-fs>/run/corpus/eval.jsonl
              rows: 200
```

## Notes and limitations

- **Needs** torch and transformers from the image, one GPU for `load-student` and
  `tokenizer-fit`, and no trainer source; its script is baked into the shared GPU image
  under `$DISTILL_HOME` (`/opt/distill`).
- **No `HF_HUB_OFFLINE`.** The step deliberately does not set it. `load-student` asks
  whether transformers can fetch its kernels lazily in this image, and an offline hub
  would answer a different question.
- **What each probe does, and why,** is in [`src/distill_probe.py`](src/distill_probe.py).

## Running as root

This step's image (`quay.io/granitebuild/steps/train/distill/images/gpu`) defaults to `DISTILL_UID=0` (root). On SLURM/enroot that
is the expected behaviour: the containers run against group-shared
filesystems and a shared HF cache whose group membership a fixed uid cannot assume. On
Kubernetes or plain docker, where running as root is the actual exposure, build the image
with `--build-arg DISTILL_UID=1000` (see `steps/train/distill/images/gpu/Dockerfile`) or set `securityContext.runAsUser` in the
pod spec.

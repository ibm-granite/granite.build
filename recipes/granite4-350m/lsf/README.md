# Granite 4.0 350M — SkyPilot/LSF recipes

Build recipes for SFT training and evaluation of the Granite 4.0 350M
model on an LSF cluster via the SkyPilot LSF backend.

## Recipes

| Recipe              | Purpose                                                     |
| ------------------- | ----------------------------------------------------------- |
| `sft-10k-test`      | Open Instruct SFT training on a 10k sample                  |
| `bfcl-eval`         | BFCLv3 function-calling evaluation                          |
| `bcb-server`        | BigCodeBench evaluation server                              |
| `general-eval`      | General-domain Sage eval suite (5 targets)                  |
| `math-eval`         | Math-domain Sage eval suite (5 targets)                     |
| `code-eval`         | Code-domain Sage eval suite (9 targets)                     |
| `multilingual-eval` | Multilingual Sage eval suite (5 targets)                    |
| `safety-eval`       | Safety Sage eval suite (2 targets)                          |
| `full-eval`         | Combined 27-target suite (26 Sage + 1 BFCL)                 |
| `sft-10k-eval-test` | SFT (2 epochs) chained to the 27-target eval suite via output binding |
| `ifrl-smoke`        | IFRL GRPO smoke test (rm-server + code-server + 2-update trainer) |
| `export-results`    | Copy results from shared FS to the configured output store  |

## Distillation

The LSF distillation recipes (`distill-*` here, and the single-pair GOLD recipes) were
retired along with LSF support. Distillation now lives in
[`recipes/distill/`](../../distill/README.md): one `distill` pipeline with off-policy, ramp
and on-policy λ modes and a `smoke.yaml` layer, plus `distill-eval` for benchmarking
existing exports.

## Defaults are placeholders

The `parameters.yaml` files in this directory carry default values for
the cluster, paths, queues, and resources. `CLUSTER` defaults to
`mycluster` and the paths are neutral `/shared/gb/...` placeholders; none
of them exist on a real cluster, so set `CLUSTER` to your cluster's name
and override every path for your site. Their layout is relative to the cluster's shared filesystem, for example:

```yaml
MODEL_PATH: "<shared-fs>/granite-4.0-350m-base/r251014a"
OUTPUT_DIR: "<shared-fs>/sft/checkpoints"
QUEUE: "normal"
ACCELERATORS: "H100:1"
```

`<shared-fs>` in these docs and comments stands for a directory on the
cluster's shared filesystem; see [Placeholders](../../README.md#placeholders).

To run on your LSF cluster, override every infrastructure-specific
parameter on the command line:

```shell
gb build start -f recipes/granite4-350m/lsf/sft-10k-test/build.yaml \
  --parameters-path recipes/granite4-350m/lsf/sft-10k-test/parameters.yaml \
  --space <your-space> \
  --param CLUSTER=your-cluster \
  --param MODEL_PATH=/your/cluster/path/to/model \
  --param TOKENIZED_DATA_PATH=/your/cluster/path/to/data \
  --param OUTPUT_DIR=/your/cluster/path/to/output \
  --param QUEUE=your-lsf-queue \
  --param ACCELERATORS=H100:8
```

`--space` selects which registered space the build runs in (the space
carries the asset/environment/step bindings the recipe resolves
against). Use `--space-config-uri <uri>` instead if you're pointing at
an unregistered space config directly.

`QUEUE` maps to SkyPilot's `zone` field, which the LSF cloud backend
interprets as the LSF queue name (e.g. `normal`, `preemptable`).

## BigCodeBench server URL

The `olmes-bigcodebench` eval sends its code to a BigCodeBench server. It runs in
`code-eval`, `full-eval`, `sft-10k-eval-test` and `sft-eval-full-dataset`, and in
`rl-checkpoint-eval` when the chosen `EVAL_SETS` include it. `OE_EVAL_BCB_API_URL`
has no usable default: its value in `parameters.yaml` is the placeholder
`<bcb-server-url>`, and with it that eval cannot reach a server and fails.

1. Start the server with the `bcb-server` recipe. It runs on whichever compute node
   LSF assigns, so the URL changes with every run.
2. Read the URL from the build status artifacts of that build (its
   `bcb_server_url` output). It has the form `http://<host>:7860/evaluate/`.
3. Pass it to the eval build:

   ```shell
   gb build start -f recipes/granite4-350m/lsf/code-eval/build.yaml \
     --parameters-path recipes/granite4-350m/lsf/code-eval/parameters.yaml \
     --space <your-space> \
     --param OE_EVAL_BCB_API_URL=http://<host>:7860/evaluate/
   ```

   For `rl-checkpoint-eval`, pass the same `--param` to `generate_build.py`, which
   writes it into `parameters-resolved.yaml` (see
   [its README](rl-checkpoint-eval/README.md)).

## Standalone gbserver

These recipes are typically driven against a local standalone gbserver
launched from the repo root with:

```shell
gbserver standalone --space-dir configurations/spaces/local --port 8080 2>&1 | tee /tmp/gbserver.log
```

`--space-dir configurations/spaces/local` registers the local space
referenced by `--space` in the `gb build start` command above; the tee
keeps a log of the run for debugging.

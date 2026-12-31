# dpk (SkyPilot)

Runs a [Data Prep Kit](https://github.com/data-prep-kit/data-prep-kit) (DPK) transform on a
SkyPilot cluster. You name the transform and its flags; the step derives the python module
and the pip dependencies, installs them on the node, wires the build's input/output paths
in, and registers the output artifact.

One step serves **every** DPK transform — tokenization, PII redaction, dedup, and the rest.
Switching transform is a change to the build.yaml, never to the step. It runs on the bare
launcher node by default (pure-python DPK, CPU-only), so it needs no container runtime and
works on clusters without the Pyxis SPANK plugin.

> **Developing or testing this step?** See `steps/data/dpk/skypilot/README.md` in the
> granite.build repository for how the step is generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/data/dpk` URI:

```yaml
steps:
  - step_uri: space://steps/data/dpk
```

> **Moved from `space://steps/dpk`.** The step now lives in the `data` category. The old
> URI is no longer supported: update builds to `space://steps/data/dpk`. A build that
> still uses the old URI may happen to resolve, but nothing guarantees which copy of the
> step it gets.

## Config contract (`dpk_config`)

All fields live under the step's `config.dpk_config`. The step runs **one DPK transform** —
you name it, and the step derives the python module and the pip dependencies.

| Field | Type | Required | Purpose |
|---|---|---|---|
| `transform` | string | **yes** | DPK transform short name, e.g. `tokenization2arrow`, `pii_redactor`, `ededup`. See [What `transform` derives](#what-transform-derives). |
| `input_path` | string | no | **Deprecated** — bind the `docs` input instead. Read only when `docs` is not bound, with a `DEPRECATED` warning; removed in a future release. See [Inputs](#inputs). |
| `output` | string | **yes** | Name of a declared target `outputs:` entry. Used as the registered artifact's ID. |
| `args` | map | no | Transform flags, rendered in order as `--<key> '<value>'`. Keys are the **full flag name** as DPK spells it, without leading dashes. See [Transform flags](#transform-flags). |
| `output_path` | string | no | Path the transform writes to. Defaults to `./output` in the step's working directory. **Set it explicitly when the output's `uri` names a path** — it must match, and a path another target reads must be on the shared filesystem. See [When a downstream target reads the output](#when-a-downstream-target-reads-the-output). |
| `validate` | bool | no | Check the transform's output before registering it. Default `false`. See [Validating output](#validating-output). |
| `dpk_version` | string | no | DPK release to install. Default `1.1.8`. Ignored when `dpk_image` is set. |
| `dpk_image` | string | no | Container image to run in. Default `""` = the bare launcher node. See [Running in a container image](#running-in-a-container-image). |
| `pip_index_url` | string | no | Index for the pip install. Default `https://pypi.org/simple`. |
| `pip_constraints` | list of strings | no | Version constraints for the bare-node install, passed to `uv pip install --constraint`. Default `["pyarrow<26"]`. Setting it **replaces** the default; `[]` means none. Must be a list: anything else is refused before the install. Has no effect when `dpk_image` is set. See [Dependency constraints](#dependency-constraints). |
| `module` | string | no | Override the derived python module. An escape hatch for a transform whose runtime is not `dpk_<name>.runtime`; the derivation holds for every transform in DPK 1.1.8. |

## Inputs

The step declares one input, `docs`, and reads it as `{{ bindings.docs.binding.path }}`:

| Input | Required | Type | Purpose |
|---|---|---|---|
| `docs` | yes, in practice | dataset | Directory the transform reads. Becomes the transform's `input_folder`. |

```yaml
targets:
  tokenize:
    inputs:
      docs:
        uri: hf:///datasets/org/corpus
    steps:
      - step_uri: space://steps/data/dpk
        config:
          dpk_config:
            transform: tokenization2arrow
            output: tokens
```

`docs` is declared **optional** for one deprecation window, so that builds that still set
the old `dpk_config.input_path` keep validating. When `docs` is unbound the step reads
`input_path` and prints a `DEPRECATED` warning. When both are given, the bound input wins.
With neither, the step refuses to run before it installs anything. The step accepts extra
inputs (`allow_unknown: true`), so a recipe can bind other inputs purely to order targets.

Filesystem-backed schemes (`hf://`, `env://`, `file://`, `s3://`) are staged by
the assetstore before `run`; an `hf://` input is downloaded during `setup` automatically.

## Per-transform DPK documentation

The step derives the module and dependencies, but a transform's **flag names come from DPK**.
Each transform's docs live in the DPK repo, pinned below to the `v1.1.8` tag — the release
`dpk_version` installs by default, so the flags match the code you are running. Change the
tag in the URL if you set a different `dpk_version`.

The paths are not derivable from the transform name (the category is not encoded in it, and
`tokenization2arrow` shares a directory with `tokenization`), hence the table.

| Transform | Docs |
|---|---|
| `blocklist` | [universal/blocklist](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/blocklist/README.md) |
| `bloom` | [universal/bloom](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/bloom/README.md) |
| `c4_annotator` | [universal/c4_annotator](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/c4_annotator/README.md) |
| `code2parquet` | [code/code2parquet](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/code2parquet/README.md) |
| `code_profiler` | [code/code_profiler](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/code_profiler/README.md) |
| `code_quality` | [code/code_quality](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/code_quality/README.md) |
| `collapse` | [universal/collapse](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/collapse/README.md) |
| `doc_chunk` | [language/doc_chunk](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/doc_chunk/README.md) |
| `doc_id` | [universal/doc_id](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/doc_id/README.md) |
| `doc_quality` | [language/doc_quality](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/doc_quality/README.md) |
| `docling2parquet` | [language/docling2parquet](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/docling2parquet/README.md) |
| `ededup` | [universal/ededup](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/ededup/README.md) |
| `enrichment` | [language/enrichment](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/enrichment/README.md) |
| `extreme_tokenized` | [language/extreme_tokenized](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/extreme_tokenized/README.md) |
| `faces` | [images](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/images/README.md) (shared) |
| `fdedup` | [universal/fdedup](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/fdedup/README.md) |
| `filter` | [universal/filter](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/filter/README.md) |
| `fineweb_quality_annotator` | [universal/fineweb_quality_annotator](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/fineweb_quality_annotator/README.md) |
| `folder2parquet` | [universal/folder2parquet](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/folder2parquet/README.md) |
| `gneissweb_classification` | [language/gneissweb_classification](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/gneissweb_classification/README.md) |
| `gopher_repetition_annotator` | [universal/gopher_repetition_annotator](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/gopher_repetition_annotator/README.md) |
| `hap` | [universal/hap](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/hap/README.md) |
| `header_cleanser` | [code/header_cleanser](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/header_cleanser/README.md) |
| `html2parquet` | [language/html2parquet](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/html2parquet/README.md) |
| `lang_id` | [language/lang_id](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/lang_id/README.md) |
| `license_select` | [code/license_select](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/license_select/README.md) |
| `malware` | [code/malware](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/malware/README.md) |
| `ml_filter` | [language/ml_filter](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/ml_filter/README.md) |
| `nsfw` | [images](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/images/README.md) (shared) |
| `opensearch` | [universal/opensearch](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/opensearch/README.md) |
| `people` | [images](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/images/README.md) (shared) |
| `pii_redactor` | [language/pii_redactor](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/pii_redactor/README.md) |
| `profiler` | [universal/profiler](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/profiler/README.md) |
| `proglang_select` | [code/proglang_select](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/proglang_select/README.md) |
| `readability` | [language/readability](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/readability/README.md) |
| `rep_removal` | [universal/rep_removal](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/rep_removal/README.md) |
| `repo_level_order` | [code/repo_level_order](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/repo_level_order/README.md) |
| `resize` | [universal/resize](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/resize/README.md) |
| `similarity` | [language/similarity](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/similarity/README.md) |
| `text_encoder` | [language/text_encoder](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/language/text_encoder/README.md) |
| `tokenization` | [universal/tokenization](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/tokenization/README.md) |
| `tokenization2arrow` | [universal/tokenization (README-tkn2arrow.md)](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/tokenization/README-tkn2arrow.md) |
| `web2parquet` | [universal/web2parquet](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/universal/web2parquet/README.md) |
| `yara` | [code/yara](https://github.com/data-prep-kit/data-prep-kit/blob/v1.1.8/transforms/code/yara/README.md) |

Notes on the irregular entries, all verified against the tag:

- **`tokenization2arrow`** is documented in `README-tkn2arrow.md`, not the directory's
  `README.md` (which covers the older `tokenization`). The two transforms share a directory
  and a pip extra, but are different modules.
- **`faces` / `nsfw` / `people`** have no per-transform README; the shared
  `transforms/images/README.md` documents all three.
The table lists the transforms a build can actually run. Three DPK entries are deliberately
absent because they are **not installable from PyPI** — verified against the published
`data-prep-toolkit-transforms==1.1.8` wheel, which ships 44 `dpk_*` modules and declares 50
extras:

- **`c4_annotator`** and **`noop`** — neither module is in the wheel and neither is a
  declared extra, so `transform: noop` / `transform: c4_annotator` cannot resolve at all
  (`noop` is a test fixture in any case). They are not a dependency problem; there is
  nothing to install.
- **`dpk_transform_chain`** — a chaining utility, not a data transform.

## What `transform` derives

`transform: <name>` gives the step two things, by rule rather than by lookup table — which
is why a transform added to DPK later needs no change here:

```
transform: pii_redactor
  ├─ module → python -m dpk_pii_redactor.runtime          ("dpk_" + name + ".runtime")
  └─ pip    → data-prep-toolkit-transforms[pii-redactor]  (name, "_" → "-")
```

Every DPK transform exposes `dpk_<name>.runtime` (a `PythonTransformLauncher` accepting
`--data_local_config`), and `data-prep-toolkit-transforms` declares one pip extra per
transform. Deriving the extra means the step installs exactly the packages DPK itself
declares for that transform — including awkward ones like `pii_redactor`'s pinned
`numpy<1.29` and its presidio/flair versions. The only thing the step adds is
`pip_constraints`, which can bound the versions of those packages but never adds one
(see [Dependency constraints](#dependency-constraints)).

### Dependency constraints

DPK's extras do not pin every transitive dependency, so a new upstream release can break
a bare-node install that used to work. `pip_constraints` bounds those versions without
adding packages. Each entry is one requirement specifier, written to a constraints file
and passed to `uv pip install --constraint`.

The default is `["pyarrow<26"]` (#653). pyarrow 26 refuses to import under NumPy 1.x
but does not declare that requirement, and several DPK extras pin `numpy<2`: on
Python < 3.13 for `pii-redactor`, `fdedup`, `docling2parquet` and others, and on every
Python for `images`, `faces`, `nsfw` and `people`. Without the constraint the
resolver pairs the two, and the transform fails with
`ImportError: pyarrow requires NumPy 2.0 or newer`. The constraint applies to every
transform: with it, every extra of DPK 1.1.7 and 1.1.8 still resolves, and pyarrow 25
works under NumPy 1.26 and 2.x.

A build's list **replaces** the default, so keep `pyarrow<26` if you add your own:

```yaml
dpk_config:
  transform: pii_redactor
  pip_constraints:
    - "pyarrow<26"
    - "pandas<3"
```

Set `pip_constraints: []` to install with no constraints, for example on a DPK release
that needs pyarrow 26 or later. If an install fails while constraints are applied, setup
prints them and points at this setting, because uv's "No solution found" names the
package but not where the bound came from. Constraints have no effect with `dpk_image`,
because nothing is installed.

The value must be a **list of strings**; `[]` is the only way to say "none". The check runs
in both phases and with `dpk_image` too, so a malformed value fails the same way
everywhere. Setup refuses the following, before any install work:

- a value that isn't a list: `null`, `""`, a bare string, a mapping or a number. A mapping
  is the dangerous one, because iterating it would yield its keys and silently drop the
  bounds.
- an entry that isn't exactly one specifier: empty, multi-line, starting with `-`, `#` or
  whitespace, or ending with `\`.

The entries are written to a requirements-syntax constraints file, where those shapes
would be read as options, comments or continuations rather than as bounds. uv honours
`--extra-index-url`, `-c` and `-r` lines there, so such an entry would make the install
query another index or read another file. Environment markers and inline comments are fine, for example
`pyarrow<26; python_version < "3.13"`.

The step also auto-injects the launcher's data config, so you never write it:

```
--data_local_config "{'input_folder': '<input>', 'output_folder': '<output_path>'}"
```

## Parallelism

The step runs DPK's **pure-python runtime**, always. That runtime is **sequential by
default** — DPK's own behaviour, which the step does not override — and has a
multiprocessing pool you can turn on per build:

```yaml
dpk_config:
  transform: ededup
  output: deduped
  args:
    runtime_num_processors: 8
compute_config:
  # Size the node for the pool you asked for.
  num_cpus_per_node: 8
```

| Flag | Default | What it does |
|---|---|---|
| `runtime_num_processors` | `0` | Size of the `multiprocessing.Pool`. DPK gates on `> 0`, so **`0` means sequential** — and so does any negative value. There is no "use all cores" sentinel. |

**Why you set it rather than the step guessing.** Auto-sizing was implemented and reverted,
for two reasons worth knowing before asking for it again:

* **A node-side CPU count is not portable across endpoints.** The only allocation-aware
  signals are SLURM's (`SLURM_CPUS_PER_TASK`, `SLURM_CPUS_ON_NODE`). Off SLURM the fallback
  is the machine's core count, and inside a cgroup-limited container that reports the *host*
  — measured: a `--cpus=1` container reports `6`. On Kubernetes that means forking 6 workers
  into a 1-CPU cgroup: context-switching, throttling, and 6x the memory for no throughput.
  A default that is right on one endpoint and harmful on another is worse than no default.
* **Peak memory scales with the pool.** Each worker is a process holding its own copy of the
  transform's models — `pii_redactor` loads flair and presidio — so the pool size is really a
  memory decision, and only the build knows the node's RAM.

So pick a number and size `compute_config.num_cpus_per_node` to match. Under SLURM, keep it
at or below the CPUs you requested: asking for more workers than cores oversubscribes the
node and slows down every other job on it. Start small for a model-heavy transform.

## Running in a container image

By default the step runs on the bare launcher node and installs DPK at run time. Set
`dpk_image` to run inside a container instead:

```yaml
dpk_config:
  transform: tokenization2arrow
  dpk_image: "quay.io/my-org/dpk:1.1.8"
```

Two things to know:

* **Any registry works.** Give the plain image reference; the step adds SkyPilot's `docker:`
  scheme marker for you, which is what tells SkyPilot the value is a container rather than a
  cloud VM image.
* **The pip install is skipped entirely.** That is the point — a prebaked image starts
  faster. It also means **the image must already provide DPK**; `dpk_version` is ignored, so
  a base image without DPK will not work.

Container images need the Pyxis SPANK plugin on SLURM/LSF. Leave `dpk_image` empty on
clusters without it — including the local Docker SLURM cluster used for testing, which is
why image mode has no local cluster test.

## Validating output

`validate: true` runs a bundled validator against the transform's output, on the node,
**after** the transform and **before** the output is registered — so a failed check fails the
target and nothing downstream ever sees bad data.

```yaml
dpk_config:
  transform: tokenization2arrow
  output: tokens
  validate: true
```

**Which transforms have a validator.** The step looks for `src/validate_<transform>.py` — a
rule, not a lookup table, so a validator added for another transform works with no config
change. Today only **`tokenization2arrow`** ships one; it checks that the Arrow token stream
agrees with its `meta/` sidecars and, given the source, that every non-empty input file
produced output.

**For any other transform `validate: true` is a no-op** — the step prints

```
dpk: validate requested, but no validator for transform 'pii_redactor'
(expected ./src/validate_pii_redactor.py) — skipping
```

and carries on. It is deliberately not an error: the request is general even though the
coverage is not. It is equally deliberately not *silent* — a skipped check that said nothing
would look exactly like a passed one on a green build, so check the step log if you are
relying on validation.

**Where the report goes.** The validator writes `validation.json` into the output directory,
so the record travels with the data it describes rather than in a separate artifact that can
drift from it.

## Transform flags

`args` keys are the **full flag name**, because DPK's flag prefix is *not* derivable from
the transform name. Roughly 40% of transforms use an arbitrary abbreviation:

| Transform | Flag prefix |
|---|---|
| `tokenization` | `tkn_` |
| `gopher_repetition_annotator` | `gra_` |
| `doc_quality` | `docq_` |
| `opensearch` | `os_` |
| `pii_redactor` | `pii_redactor_` |

So the step passes your keys through verbatim rather than guessing. Get the flag names from
[the transform's DPK documentation](#per-transform-dpk-documentation) or from
`python -m dpk_<name>.runtime --help`, which is authoritative when the two disagree.

Not every `args` key is transform-specific: DPK's **runtime** flags go through the same
channel and apply to any transform. `runtime_num_processors` is the one worth knowing — see
[Parallelism](#parallelism).

Value handling: every value renders as `--flag 'value'`, booleans included —
`true`/`false` become `--flag 'true'`/`--flag 'false'`. DPK declares its boolean arguments
as value-taking (`str2bool`) rather than presence flags, so a bare `--flag` would make
argparse consume the next token. Only **null** omits a flag: `false` is a real setting and
is sent. `0` is likewise sent, which matters for e.g. `tkn_chunk_size`.

### Values that vary per run

`args` is the only way to pass transform flags, so there is one quoting model to learn:
every value is quoted for you and reaches the transform byte-for-byte. That is what makes
python-literal values work — `pii_redactor`'s `--pii_redactor_entities` is
`ast.literal_eval`'d, so `"['PERSON','EMAIL_ADDRESS']"` has to arrive with its inner quotes
intact — and it means a value containing spaces or quotes can never be word-split by
accident.

The consequence: `args` values are **not** shell-expanded, so `"$MY_VAR"` reaches the
transform as the literal characters `$MY_VAR`. Parameterise the build instead — two
mechanisms, both resolved before the step runs:

**`$${PARAM}` — a build parameter** (the usual choice). Values come from a
`parameters.yaml` beside the build, and any of them can be overridden per run on the command
line:

```yaml
# parameters.yaml
TOKENIZER: "hf-internal-testing/llama-tokenizer"
DOC_COLUMN: "contents"
```

```yaml
# build.yaml
dpk_config:
  transform: tokenization2arrow
  output: tokens
  args:
    tkn_tokenizer: "$${TOKENIZER}"
    tkn_doc_content_column: "$${DOC_COLUMN}"
```

```
gb build start -f build.yaml --parameters-path parameters.yaml
gb build start -f build.yaml --parameters-path parameters.yaml --param TOKENIZER=bigcode/starcoder
```

**`{{ run_metadata.* }}` — a per-run value the server knows**, for things no one can supply
by hand, such as keying an output path to the run so concurrent builds do not collide:

```yaml
  output_path: "/shared/tokens/{{ run_metadata.targetsteprun_id | short_hash }}"
```

Both are better than shell expansion, not merely equivalent: the value is resolved before
the step renders, so it appears in the persisted step config and in build lineage instead of
being decided invisibly on a node. `gb build start --dry-run` prints the fully resolved
build.yaml if you want to check what a run will actually use.

If you need genuine shell logic — a computed path, a conditional, a pipeline — that is not
this step's job. Use the `byoc` (`steps/aux/byoc/skypilot/USAGE.md`) step or the built-in
`command` step, either of which runs an arbitrary command alongside your DPK targets.

## Example build.yaml

Tokenize a HuggingFace dataset and validate the result — one target, because `validate: true`
folds the check into the same step.

```yaml
granite.build:
  name: dpk-tokenize
  targets:

    tokenize:
      environment_uri: space://environments/skypilot/slurm/local
      inputs:
        docs:
          uri: hf:///datasets/my-org/dpk-tokenization-sample
      outputs:
        tokens:
          uri: "env:///tokens"          # no path to match => default output_path
          type: dataset
      steps:
        - step_uri: space://steps/data/dpk
          config:
            poll_interval_seconds: 30
            dpk_config:
              transform: tokenization2arrow
              output: tokens
              validate: true            # runs the bundled tokenization validator
              args:
                tkn_tokenizer: hf-internal-testing/llama-tokenizer
                tkn_doc_id_column: document_id
                tkn_doc_content_column: contents
                tkn_text_lang: en
                tkn_chunk_size: 0
            compute_config:
              num_gpus_per_node: 0
              total_memory_per_node: "4Gi"
```

Switching transform touches only `dpk_config`. This one is also a single terminal target, so
`output_path` is left out and the step writes to `./output`:

```yaml
      outputs:
        clean:
          uri: "env:///tmp/dpk-clean"
          type: dataset
      steps:
        - step_uri: space://steps/data/dpk
          config:
            dpk_config:
              transform: pii_redactor   # -> dpk_pii_redactor.runtime + [pii-redactor]
              output: clean
              args:
                # literal_eval'd by the transform, so a python list literal
                pii_redactor_entities: "['PERSON','EMAIL_ADDRESS']"
                pii_redactor_operator: replace
                pii_redactor_score_threshold: 0.6
```

### When a downstream target reads the output

The examples above are terminal — nothing else consumes them — so the default `output_path`
is fine. If another target binds this output, it must live on the shared filesystem, because
the default lands in the per-target workdir that is removed when the target finishes:

```yaml
      outputs:
        tokens:
          uri: "env:///shared/dpk/tokens"
          type: dataset
      steps:
        - step_uri: space://steps/data/dpk
          config:
            dpk_config:
              transform: tokenization2arrow
              output: tokens
              output_path: /shared/dpk/tokens    # must match the uri above
```

That example is for the `skypilot/slurm/*` and `skypilot/lsf/*` environments, where `/shared` is mounted on every
node. What works depends on the endpoint:

| Endpoint | Output URI for a handoff | `output_path` |
|---|---|---|
| `skypilot/slurm/*`, `skypilot/lsf/*` | `env:///shared/…` | explicit, matching the `uri` |
| `skypilot-aws`, BYO-EFS form (`EFS_FILE_SYSTEM_ID` set) | `env:///mnt/gb-shared/…` (under `EFS_MOUNT_POINT`, mounted on every instance) or `s3://bucket/…` (the S3 assetstore pushes it; the consumer's s3pull caches on the EFS) | `env://`: explicit, matching the `uri`; `s3://`: may be left default |
| `skypilot-aws`, plain-EC2 form | none: each step runs on its own instance with no shared filesystem, and the template's s3 store has no pull cache, so an `s3://` input is refused at build planning | — |
| `skypilot/kubernetes/local` | `env:///shared/…` (the env's shared volume, mounted in every pod) | explicit, matching the `uri` |
| `skypilot/kubernetes` | none until its shared storage is enabled — the env ships the PVC wiring commented out | — |

On `skypilot/kubernetes`, a cross-target handoff needs its documented shared-storage block
enabled (a ReadWriteMany PVC as `shared_workdir`, then as `skypilot/kubernetes/local`). An
`s3://` handoff also needs that `shared_workdir` (or a pull `cache_path` every pod sees): the
s3pull step caches there for the consumer. A node-local `env:///tmp/…` is never safe for a
handoff: the consumer may run on a different node or pod and read an absent directory.

## Notes and limitations

- **Runtime dependency install.** On the bare launcher node, dependencies are installed per
  cluster during `setup` with [`uv`](https://github.com/astral-sh/uv), so the worker needs
  outbound access to `pip_index_url`. For an air-gapped cluster, or to avoid the install cost
  (`pii_redactor` pulls presidio + flair, which is heavy), pre-bake an image and set
  `dpk_image` — see [Running in a container image](#running-in-a-container-image).
- **`output_path` is unchecked.** Nothing validates that it agrees with the output's declared
  `uri`; a mismatch fails at run time, not at submit time.
- **Flag names are transform-specific.** The step derives the module and the dependencies,
  but not `args` keys — see [Transform flags](#transform-flags).
- **One transform per step.** To chain transforms, declare one target per transform and bind
  each output to the next target's input. For work that is not a DPK transform, use
  `byoc` (`steps/aux/byoc/skypilot/USAGE.md`) or the built-in `command` step.

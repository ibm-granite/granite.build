# Vendored source: granite-evals

The benchmark runtime is vendored from
[laminair/granite-evals](https://github.com/laminair/granite-evals) at commit
`dce96b3` (Apache-2.0), so the eval steps do not depend on an external repository.

Layout (paths relative to this directory). The images assemble one
`granite_evals` package by overlaying a family's `src/` onto the core's
`granite_evals/benchmarks/` package directory; each family's vendored unit
tests sit beside its modules at `<family>/tests/`:

| Directory                    | Contents                                                                      |
|------------------------------|-------------------------------------------------------------------------------|
| `src/core/`                  | CLI, registry, data, meter, serving, sandbox, `benchmarks/nemo_skills.py`, `pyproject.toml`, `uv.lock` |
| `bfcl/src/`                  | `bfcl` (BFCL v4) and its child `bfcl_v4_child`; `bfcl_v3` and its child `bfcl_v3_child` (BFCL v3). Written here, not from upstream. Each child runs in its own side venv that `bfcl/extras.sh` bakes (`/opt/bfcl-v4`, `/opt/bfcl-v3`): neither harness can live in this venv |
| `bird/src/`                  | `birdbench`                                                                   |
| `ifbench/src/`               | `ifbench` (split out of upstream `chat_if.py`)                                |
| `judged/src/`                | `judge_general` (profbench, gdpval), `mcpatlas`, `multi_challenge`, `safety`; `salad_bench` (written here, not from upstream granite-evals: it carries SALAD-BENCH's MD-Judge `TASK_POLICY` / `TASK_QAPAIR_TEMPLATE` verbatim and a port of its label parser, from [OpenSafetyLab/SALAD-BENCH](https://github.com/OpenSafetyLab/SALAD-BENCH) at `575d5369` (Apache-2.0); the questions and the judge weights are fetched at run time, never vendored) |
| `lmeval/src/`                | `chat_if` (mmlu-prox-lite)                                                    |
| `mcpmark/src/`               | `mcpmark` (filesystem, postgres, playwright; upstream's own harness runs as a subprocess from the checkout `mcpmark/extras.sh` bakes with a side venv — it cannot live in this venv — and the service runtimes live in the family image; task state downloads at run time, never vendored) |
| `nemoskills/src/`            | `nemo_skills_code`, `nemo_skills_codegen`, `nemo_skills_extended`, `nemo_skills_ruler`, `scicode_prefill`, `tools_agentic`; `bigcodebench_grader` and `bigcodebench_runner` (written here: they grade ns's `eval_type=bigcodebench` in the image's BigCodeBench env, `nemoskills/extras.sh`; `nemoskills/harness/bigcodebench` is the job venv's stand-in package for ns's import; no BigCodeBench code is vendored) |
| `officeqa/src/`              | `officeqa` (a port of Databricks OfficeQA's Apache-2.0 scorer and page extraction; the gated CC-BY-SA-4.0 questions and corpus are fetched at run start, never vendored) |
| `olmes/src/`                 | `olmes` (written here: the generic bridge to upstream [allenai/olmes](https://github.com/allenai/olmes) at `5a51f502` (Apache-2.0), whose tree `olmes/extras.sh` bakes into a side venv with granite.build's patches (`olmes/patches/`, each one's header says why); `olmes/harness/` holds granite.build's own driver and MultiPL-E executor, copied into that tree; no OLMES code is vendored) |
| `swebench/src/`              | `swebench`                                                                    |
| `tau/src/`                   | `tau`                                                                         |
| `tbench/src/`                | `tbench`                                                                      |

Changes from upstream:

- Internal service endpoints (judge gateway, MCP search) are no longer defaulted;
  pass `--option judge_base_url=...` / `--option search_mcp_url=...`.
- `languages=ibm` is now `languages=extended`.
- Site-specific scripts, docs, registry defaults and author metadata were dropped.
- Comments and test names that named an upstream site-specific launcher are generic
  (`lmeval/src/chat_if.py`, `lmeval/tests/test_chat_if.py`).
- `chat_if.py` is split so IFBench ships in its own family image.

Build the images with `make -C steps/eval images REGISTRY=<registry>`.

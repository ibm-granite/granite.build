# Dependency License Audit

**Project:** granite-build-tools (gbserver + gbcli monorepo)
**License:** Apache License 2.0
**Audit date:** 2026-04-10
**Tool:** [pip-licenses](https://pypi.org/project/pip-licenses/) v5.5.5
**Auditor:** Constantin Adam (issue #45 - gbcli dependency audit)

This document records the licenses of all direct dependencies to verify compatibility
with the project Apache 2.0 license, as part of open-source release preparation.
The step images and run-time downloads are audited separately, in
[Steps: Published Images and Run-time Downloads](#steps-published-images-and-run-time-downloads-2026-12-925).

## Core Dependencies

These packages are installed with a bare pip install (no extras).

| Name             | Version      | License                    | Compatible? | Notes |
|------------------|--------------|----------------------------|-------------|-------|
| GitPython        | 3.0.6        | BSD-3-Clause (*)           | Yes         | pip show UNKNOWN; classifiers confirm BSD-3-Clause |
| Jinja2           | 3.1.6        | BSD License (*)            | Yes         | pip show blank; classifiers confirm BSD |
| PyYAML           | 6.0.3        | MIT License                | Yes         |       |
| SQLAlchemy       | 2.0.49       | MIT                        | Yes         |       |
| aiohttp          | 3.13.5       | Apache-2.0 AND MIT         | Yes         | NOTICE entries added for transitive deps |
| click            | 8.1.8        | BSD-3-Clause (*)           | Yes         | pip show blank; classifiers confirm BSD |
| dateparser       | 1.4.0        | BSD                        | Yes         |       |
| fastapi          | 0.135.3      | MIT                        | Yes         |       |
| filelock         | 3.25.2       | MIT                        | Yes         |       |
| giturlparse      | 0.14.0       | Apache v2                  | Yes         |       |
| huggingface_hub  | 1.10.1       | Apache-2.0                 | Yes         |       |
| humanize         | 4.15.0       | MIT                        | Yes         |       |
| jsonpatch        | 1.33         | Modified BSD License       | Yes         |       |
| jsonschema       | 4.26.0       | MIT                        | Yes         |       |
| openai           | 2.31.0       | Apache-2.0                 | Yes         |       |
| packaging        | 26.0         | Apache-2.0 OR BSD-2-Clause | Yes         |       |
| pandas           | 3.0.2        | BSD License                | Yes         |       |
| portalocker      | 3.2.0        | BSD-3-Clause               | Yes         | [redis] extra pulls in redis (MIT) |
| pyarrow          | 23.0.1       | Apache-2.0                 | Yes         | NOTICE entry present |
| pydantic         | 2.11.10      | MIT                        | Yes         |       |
| python-dotenv    | 1.2.2        | BSD-3-Clause               | Yes         | Verified correct package (not deprecated dotenv) |
| python-multipart | 0.0.22       | Apache-2.0                 | Yes         |       |
| pytz             | 2026.1.post1 | MIT License                | Yes         |       |
| requests         | 2.33.1       | Apache-2.0                 | Yes         | NOTICE entry present |
| rich             | 14.3.3       | MIT                        | Yes         |       |
| sqlite_database  | 0.7.15       | BSD-3-Clause               | Yes         |       |
| tabulate         | 0.10.0       | MIT                        | Yes         |       |
| tenacity         | 9.1.4        | Apache 2.0                 | Yes         |       |
| toml             | 0.10.2       | MIT                        | Yes         |       |
| tqdm             | 4.67.3       | MPL-2.0 AND MIT            | Yes         | Weak copyleft; also MIT; consumers may elect MIT |
| uvicorn          | 0.44.0       | BSD-3-Clause               | Yes         |       |

(*) pip show reports blank or UNKNOWN for the License field; license confirmed via
Classifier: License :: OSI Approved :: BSD License in dist-info metadata.

## Optional Dependencies (Extras)

### Audited

| Extra        | Package             | Version   | License                     | Compatible? | Notes |
|--------------|---------------------|-----------|-----------------------------|-------------|-------|
| rabbitmq     | aio-pika            | 9.6.2     | Apache-2.0                  | Yes         |       |
| rabbitmq     | aiormq              | 6.9.4     | Apache-2.0                  | Yes         |       |
| nats         | nats-py             | 2.14.0    | Apache-2.0                  | Yes         |       |
| postgres     | psycopg[binary]     | >=3.2     | LGPL-3.0                    | Yes*        | LGPL OK as unmodified library dep |
| k8s          | kubernetes_asyncio  | latest    | Apache-2.0                  | Yes         | Via PyPI metadata |
| ssh          | asyncssh            | 2.22.0    | EPL-2.0 OR GPL-2.0-or-later | Yes*        | EPL-2.0 is ASF Category B; users may elect EPL-2.0 over GPL |
| docker       | docker              | >=7.0.0   | Apache-2.0                  | Yes         | Via PyPI metadata |
| skypilot     | skypilot            | >=0.11.2  | Apache 2.0                  | Yes         |       |
| standalone   | nats-py             | 2.14.0    | Apache-2.0                  | Yes         |       |

### Not Fully Audited (IBM-specific packages)

| Extra       | Package                 | Known License | Notes |
|-------------|-------------------------|---------------|-------|
| ibmcloud    | ibm_cloud_sdk_core      | Apache-2.0    | Via PyPI metadata |
| ibmcloud    | ibm_secrets_manager_sdk | Apache-2.0    | Via PyPI metadata |
| ibm        | daft                    | Apache-2.0    | Renamed from getdaft (deprecated stub with no declared license) |

## Changes Made in This Audit

1. **getdaft replaced with daft** in the ibm and all extras (pyproject.toml):
   - getdaft is a deprecated PyPI stub with no declared license that redirects to daft
   - daft (Apache-2.0) is the correct, actively maintained package

2. **NOTICE file updated** (NOTICE): Added attribution for propcache and yarl,
   which are transitive Apache-2.0 dependencies of aiohttp (a core dep) that ship
   NOTICE files of their own per Apache License Section 4(d).

## Summary

**No GPL-only dependencies exist in the core install path.** All core dependencies
use permissive licenses (MIT, BSD, Apache-2.0) or weak copyleft (MPL-2.0) that are
compatible with the project Apache 2.0 license.

### Notable Findings

- **python-dotenv** (1.2.2, BSD-3-Clause): Verified correct package. Deprecated dotenv wrapper (License: UNKNOWN) is not used.
- **tqdm** (MPL-2.0 AND MIT): MPL-2.0 is weak copyleft (file-level); also offered under MIT.
- **psycopg[binary]** ([postgres] extra, LGPL-3.0): Compatible as unmodified library dep; not in core install.
- **asyncssh** ([ssh] extra, EPL-2.0 OR GPL-2.0-or-later): EPL-2.0 is ASF Category B. Users may elect EPL-2.0. Not in core or standalone path.
- **`ibm` extra** (ibm_cloud_sdk_core, ibm_secrets_manager_sdk): IBM Cloud client packages; not in the core or standalone install. (dmf-lib and aspera were dropped with the Lakehouse removal.)
- **getdaft replaced with daft**: getdaft was a deprecated stub with no declared license; daft is Apache-2.0.

## JavaScript Dependencies (NOTICE review, 2026-11-12)

Two JavaScript frontends ship as built bundles:

- `frontend/` (yarn, `frontend/yarn.lock`): a Next.js static export, copied into
  `src/gbserver/static/ui/` and shipped with gbserver.
- `autotunex/src/ux/` (npm, `autotunex/src/ux/package-lock.json`): a SvelteKit app,
  built into the AutoTuneX image.

**NOTICE:** No JavaScript dependency ships a NOTICE file. Every package installed from
both lockfiles was checked, so NOTICE has no JavaScript entries. Apache License
Section 4(d) only requires carrying a dependency's own NOTICE file, and none exists.

Runtime dependencies with licenses worth knowing about. This list leaves out MIT, ISC,
BSD, Apache-2.0, 0BSD and Unlicense.

| Package | Version | License | Where | Notes |
|---|---|---|---|---|
| elkjs | 0.11.1 | EPL-2.0 | `frontend/` | Bundled (lineage graph layout). EPL-2.0 requires telling recipients where to get the source. |
| jszip | 3.10.1 | MIT OR GPL-3.0-or-later | `frontend/` | Used under MIT. |
| dompurify | 3.4.7 (`frontend/`); 3.2.7, 3.4.13 (`autotunex/src/ux/`) | MPL-2.0 OR Apache-2.0 | both | Used under Apache-2.0. |
| @ibm/plex, @ibm/plex-* fonts | 6.4.1, 1.1.0 | OFL-1.1 | both | Pulled in by Carbon. No font files are in the `frontend/` export; `autotunex/src/ux/` not verified. |
| combine-errors | 3.0.3 | MIT (per its README; no `license` field) | `autotunex/src/ux/` | Only reached through `tus-js-client`, which the app does not import. |
| sharp/libvips, caniuse-lite | | LGPL-3.0-or-later, CC-BY-4.0 | `frontend/` | Dependencies of `next` used at build time or server-side; not in the static export. |

**Open gap:** the minified bundles keep no license text. The `frontend/` export has no
license comments and no LICENSE file. MIT/BSD/ISC/Apache-2.0 require the copyright and
license text to go with redistributed copies, and EPL-2.0 also requires a source pointer.
The plan is a third-party licenses file generated at build time and shipped next to each
bundle, together with the automated license check (#672, section C).

## Steps: Published Images and Run-time Downloads (2026-12, #925)

The sections above cover gbserver and gbcli. The steps under `steps/` bring in third-party
content in two ways:

- **Published step images**: built from this repository and pushed to
  `quay.io/granitebuild`, so the project redistributes everything in them.
- **Run-time downloads**: container images, software, models and data that a step
  fetches on the compute node when it runs, from the upstream source, under that
  source's terms. They are not in the published images, except the data listed under
  "Data in the images".

As with the JavaScript section, the tables list only licenses worth knowing about: they
leave out MIT, BSD, Apache-2.0, ISC, PSF, 0BSD, Unlicense, Zlib, CC0, CC-BY and ODC-BY.
Sources: PyPI metadata (license expression, then classifiers, then the wheel's own
license file) for every package in each image's lock or requirements file. That gives
only each package's declared license, so the contents of every binary wheel (bundled
shared libraries, executables and license files) were listed separately; what they
bundle is under "Bundled" below. Also Hugging Face API metadata and model/dataset cards,
upstream LICENSE files, and NVIDIA's license pages. This is an inventory, not legal
advice; the open items at the end need a decision.

### Published Step Images

29 images: the shared eval bases (`steps/eval/images/base` GPU and CPU), the eval
families' 12 GPU images (bfcl, bird, ifbench, judged, lmeval, mcpmark, nemoskills,
officeqa, olmes, swebench, tau, tbench) and 8 CPU images (the same less lmeval, mcpmark,
olmes and tbench); `train/distill` GPU and CPU; `aux/hf-export`; and the
`train/{hf-peft-sft,fms-hf-tuning,openinstruct-sft,openinstruct-rl}` images. The bases
carry the stack every family image installs anyway (the harness venv and, on GPU, vLLM
0.33.0 in its own venv at torch 2.14.0 / transformers 5.20.2 / tokenizers 0.23.3 and its
CUDA stack), so a family image built FROM them inherits those packages; the versions
listed for “every eval GPU/CPU image” are also in the respective base.

**Base images and system content**

| Base or content | Images | License | Notes |
|---|---|---|---|
| `python:3.12-slim-bookworm` (Debian 12) | all eval images | PSF (Python); per-package Debian licenses, GPL and LGPL among them | The eval images copy its root filesystem into `FROM scratch`; Debian's `/usr/share/doc/*/copyright` files come with it. |
| `ubuntu:22.04`, `ubuntu:24.04` | distill CPU; hf-export | per-package Ubuntu licenses, GPL and LGPL among them | |
| `nvcr.io/nvidia/cuda` `13.0.3-devel`, `12.8.1-devel`, `13.2.1-devel`, `12.8.2-base` | distill GPU, openinstruct-sft, openinstruct-rl, hf-peft-sft, fms-hf-tuning | [NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) | As worded, the license allows redistribution as a derived container that adds material functionality and passes on terms at least as protective; not stand-alone, not under a license that requires free redistribution; CUDA only to run on NVIDIA GPUs. NVIDIA publishes the GPL sources of these images at <https://developer.download.nvidia.com/compute/cuda/opensource/image>. See open items. |
| Eclipse Temurin JDK 25, Node.js 26 (binary only), Rust 1.100 (`rustc` + `rust-std`) | olmes | GPL-2.0 with the Classpath Exception (Temurin; its `legal/` directory is kept); MIT plus bundled third-party licenses (Node.js; its `LICENSE` is kept); MIT or Apache-2.0, with LLVM under Apache-2.0 with LLVM exceptions (Rust) | Upstream release builds, sha256-pinned in `steps/eval/olmes/toolchains.sh` (Debian's packages pull in libraries with unfixed CRITICAL advisories). The toolchains the in-job MultiPL-E executor compiles and runs the model's programs with. The image also bakes the upstream OLMES tree (`allenai/olmes`, Apache-2.0, with deepmind_math's data) and javatuples 1.2 (Apache-2.0, from Maven Central). |
| npm | mcpmark | Artistic-2.0 | With Node.js 20 (MIT, bundled third-party licenses), Chromium installed through Playwright (BSD-3-Clause plus bundled third-party licenses, LGPL parts of FFmpeg among them) and PostgreSQL 17 with pgvector (PostgreSQL License). |
| python-build-standalone | distill, hf-export and the train images (Python 3.12); the nemoskills sandbox venv (Python 3.10) | MPL-2.0 and PSF | uv-managed Python builds, with bundled third-party libraries (OpenSSL, zlib, SQLite, ...). |

The Debian and Ubuntu packages include GNU parallel (GPL-3.0-or-later; it prints a
citation notice) in all 22 eval images (the 2 bases and the 20 family images). Also
baked in, and under the licenses this section leaves out: enroot; the IFBench, RULER,
MCPMark and NeMo-Skills checkouts (Apache-2.0; IFBench's data is ODC-BY-1.0); the
tau2-bench data and the ProfBench scripts (MIT). The shared bases are published with
SBOMs like the family images.

**Python packages**

Each image's main venv and its side venvs (bfcl-v3 and bfcl-v4, the nemoskills COMET,
sandbox and BigCodeBench venvs, the mcpmark harness and postgres-mcp venvs). The eval base images
(`steps/eval/images/base/{gpu,cpu}`) are part of the 29 above: they carry the harness
venv and, on GPU, vLLM 0.33.0 at torch 2.14.0. Checked on PyPI for the eval stack
(vLLM 0.33.0, torch 2.14.0): `instanttensor` 0.2.3 (Apache-2.0), `mcp-types` 2.3.0
(MIT), `nccl-extensions` 0.2.0 (Apache-2.0), `oss-harmony` 0.0.12 (no declared
license; the wheel carries an Apache-2.0 LICENSE) — all permissive, so no row; their
wheels bundle only their own `*.so` and a LICENSE or SBOM. The major bumps
(sentry-sdk 3.0.2, huggingface-hub 2.5.0, openai 3.63.0, anthropic 2.17.0,
mcp 2.3.0, protobuf 7.36.2, tokenspeed-mla 2.0.3, torchcodec
1.0.0, cachetools 8.0.5, multidict 7.2.1, flashinfer-python 0.7.2.post1, vllm 0.33.0,
torch 2.14.0) were likewise checked: their declared licenses are permissive (MIT,
Apache-2.0, BSD); torchcodec's and tokenspeed-mla's bundled NVIDIA content, and the
CUDA wheels torch pulls in, are covered by the NVIDIA rows below.

| Category | Package (version) | License | Images |
|---|---|---|---|
| GPL | html2text (2025.4.15) | GPL-3.0-or-later | bfcl GPU and CPU (the bfcl-v4 venv) |
| GPL | pglast (7.21) | GPL-3.0-or-later | mcpmark (the postgres-mcp venv) |
| GPL | Levenshtein (0.27.6) | GPL-2.0-or-later | nemoskills GPU and CPU (the BigCodeBench venv: a library BigCodeBench's tasks import) |
| GPL | nvitop (1.6.1) | Apache-2.0 AND GPL-3.0-only | openinstruct-sft (a direct dependency of open-instruct) |
| GPL | imageio-ffmpeg (0.6.0) | BSD-2-Clause (the wrapper); bundles a static FFmpeg 7.0.2 binary built with `--enable-gpl --enable-version3`, libx264 and libx265, for which the wheel carries no notice | judged GPU and CPU (through stirrup and moviepy) |
| Data license | compute-eval (0.1.0, from git, a dependency of nemo-skills): the problem sets in `compute_eval/releases/` | the code is Apache-2.0; the data is under the NVIDIA Evaluation Dataset License, which as worded grants use for internal evaluation and benchmarking, and bars training on it, distributing or hosting it, and using it in a way that makes it subject to an open-source license | bird, ifbench, nemoskills (GPU and CPU), the code only: the images built in this round delete `compute_eval/releases/` from the venv (#947); no curated benchmark uses it |
| Mixed classifiers | docutils (0.22.4) | classifiers BSD, GPL and Public Domain | openinstruct-sft (through fastmcp, cyclopts and rich-rst). The one GPL-3.0-or-later file upstream is an Emacs mode that is not in the wheel; the wheel carries only the GPL text. |
| NVIDIA proprietary | `nvidia-*` CUDA wheels (cuBLAS, cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, NCCL, nvJitLink, NVSHMEM, CUTLASS DSL, ...) | NVIDIA proprietary (CUDA EULA) | every GPU image; bird, ifbench and nemoskills CPU. Not every `nvidia-*` wheel: nvidia-ml-py is BSD, nvidia-nccl-cu12 (fms-hf-tuning, openinstruct-sft) declares BSD-3-Clause (classifier: proprietary), nvidia-nvtx declares Apache 2.0 in some releases (classifier: proprietary) and no license in others (13.2.86, in hf-peft-sft), and nvidia-cudnn-frontend is Apache-2.0 AND MIT except in openinstruct-sft. |
| NVIDIA proprietary | cuda-bindings, cuda-python (12.9.4, 13.0.3), nvidia-cudnn-frontend (1.17.0) | NVIDIA Software License (cuda-bindings, cuda-python); NVIDIA Proprietary Software (nvidia-cudnn-frontend) | openinstruct-sft only; the newer releases in the other images are Apache-2.0 |
| NVIDIA proprietary (bundled) | triton (ptxas, cuobjdump, nvdisasm, libdevice, the CUPTI libraries, and ptxas-blackwell from 3.6 on); tokenspeed-triton, a triton fork (ptxas, libdevice) | the wheels declare MIT, and their license file covers only Triton | every GPU image; bird, ifbench and nemoskills CPU (triton) |
| NVIDIA proprietary (bundled) | pynvvideocodec (2.0.4): libcuda, libcudart | the wheel declares MIT | every eval GPU image, distill GPU (through vLLM) |
| NVIDIA proprietary (bundled) | torchvision (libcudart, libnvjpeg), torchcodec (libnvjpeg; the wheel carries NVIDIA's CUDA EULA for it) | the wheels declare BSD | torchvision: every eval GPU image, distill GPU, fms-hf-tuning, openinstruct-sft; torchcodec: every eval GPU image, distill GPU |
| Not declared | cuda-toolkit (meta-package) | none in metadata; pulls the NVIDIA wheels above | eval GPU images, bird/ifbench/nemoskills CPU, distill GPU, hf-peft-sft |
| Not declared | ipadic (1.0.0) | none in metadata; the sdist carries the NAIST IPAdic license | ifbench, nemoskills |
| Not declared | beaker-py (2.5.7), sentencepiece (0.2.1) | none in the wheel; both upstream repositories are Apache-2.0 | openinstruct-sft (beaker-py: dev group) |
| Not declared | wordninja (2.0.0) | none in the metadata; the upstream repository is MIT | nemoskills GPU and CPU (the BigCodeBench venv) |
| LGPL | chardet (6.0.0.post1) | LGPL-2.1-or-later | lmeval; swebench GPU and CPU; olmes (the OLMES venv) |
| LGPL | docxtpl (0.20.2), gensim (4.4.0) | LGPL-2.1-only | nemoskills GPU and CPU (the BigCodeBench venv) |
| LGPL | soxr (1.2.0) | LGPL-2.1-or-later | nemoskills GPU and CPU (the BigCodeBench venv, through librosa) |
| LGPL | func-timeout (4.3.5) | LGPLv2 | bird, ifbench, nemoskills (GPU and CPU) |
| LGPL | psycopg, psycopg-binary, psycopg-pool, psycopg2-binary | LGPL-3.0-only (psycopg2-binary: LGPL with exceptions) | mcpmark |
| LGPL | pycountry (26.2.16; 24.6.1) | LGPL-2.1-only | every eval GPU image, distill GPU, openinstruct-sft |
| LGPL | pyxlsb (1.0.10) | LGPLv3+ | bird, ifbench, nemoskills (GPU and CPU) |
| MPL | certifi; tqdm (MPL-2.0 AND MIT) | MPL-2.0 | nearly every image |
| MPL | pathspec | MPL-2.0 | bfcl, tbench, openinstruct-sft |
| MPL (bundled) | grpcio (`etc/roots.pem`), ml-dtypes (vendored Eigen) | MPL-2.0 for those files; the packages are Apache-2.0 | every eval GPU image, distill GPU, openinstruct-sft |
| MPL (bundled) | wandb (0.31.2): the `wandb-core` Go binary statically links HashiCorp's go-retryablehttp, go-cleanhttp and golang-lru | MPL-2.0 for those modules; the wheel declares MIT and carries no notice for them | openinstruct-sft, distill GPU |
| Dual | marisa-trie (1.4.1) | MIT AND (BSD-2-Clause OR LGPL-2.1-or-later) | bird, ifbench, nemoskills. Offered under BSD-2-Clause, among others. |
| Dual | orjson | MPL-2.0 AND (Apache-2.0 OR MIT) | bird, ifbench, nemoskills; distill GPU. Offered under MPL-2.0 with Apache-2.0 or MIT. |
| Dual | tld (0.13.2) | MPL-1.1 OR GPL-2.0-only OR LGPL-2.1-or-later | judged. Offered under MPL-1.1, among others. |
| Bundled libraries | numpy, scipy (libquadmath: LGPL-2.1-or-later; libgfortran: GPL-3.0-or-later WITH GCC-exception-3.1) | the wheels' declared license (BSD-3-Clause) does not cover them; their LICENSE.txt lists them | numpy: every image; scipy: bird, ifbench, judged and nemoskills (GPU and CPU), lmeval; both also in the nemoskills sandbox, COMET and BigCodeBench venvs |
| Bundled libraries | opencv-python-headless (FFmpeg libraries: LGPL-2.1-or-later; also libgfortran, libquadmath, and OpenSSL 1.1) | the wheel's declared license (Apache-2.0) does not cover them; its LICENSE-3RD-PARTY.txt lists them | every eval GPU image (through vLLM), distill GPU, openinstruct-sft; nemoskills GPU and CPU (the BigCodeBench venv) |
| Bundled libraries | scikit-learn (libgomp: GPL-3.0-or-later WITH GCC-exception-3.1) | the wheel's declared license (BSD-3-Clause) does not cover it | bird, ifbench, judged and nemoskills (GPU and CPU), lmeval; the nemoskills BigCodeBench venv |
| Bundled libraries | faiss-cpu (1.15.1) (libgomp: GPL-3.0-or-later WITH GCC-exception-3.1; also libgfortran and libquadmath) | the wheel's declared license (MIT) does not cover them | bird, ifbench, nemoskills (GPU and CPU) |
| Bundled libraries | pynvvideocodec (2.0.4) (FFmpeg 8.1.1 libraries: LGPL; the wheel also ships the FFmpeg source) | its NOTICES.txt carries the LGPL text | every eval GPU image, distill GPU |
| Bundled libraries | soundfile (0.13.1; 0.14.0) (libsndfile: LGPL-2.1) | the wheel declares BSD-3-Clause; it ships libsndfile's COPYING | bfcl GPU and CPU (the bfcl-v3 and bfcl-v4 venvs); nemoskills GPU and CPU (the BigCodeBench venv) |
| Bundled libraries | shapely (2.2.0) (GEOS: LGPL-2.1) | the wheel's declared license (BSD-3-Clause) does not cover it | nemoskills GPU and CPU (the BigCodeBench venv) |
| Bundled libraries | sentencepiece (0.2.3) (libgomp: GPL-3.0-or-later WITH GCC-exception-3.1) | the wheel declares Apache-2.0 | fms-hf-tuning |
| Bundled libraries | mecab-python3 (1.0.12) (libmecab: MeCab is offered under the GPL, the LGPL or the BSD license) | the wheel declares BSD | ifbench, nemoskills (GPU and CPU) |

**Data in the images**

| Data | License | Image and use |
|---|---|---|
| SQuAD v2 `dev-v2.0.json`, HotpotQA `hotpot_dev_distractor_v1.json` | CC-BY-SA-4.0 | nemoskills: RULER (`ruler-*`) source data |
| Paul Graham essays (`PaulGrahamEssays.json`) | no license found; the essays are the author's published writing (49 of them come through an MIT-licensed repo, `gkamradt/LLMTest_NeedleInAHaystack`, and paulgraham.com states no license; whether the repo's MIT license covers the essays is unresolved) | nemoskills: RULER haystack text |
| SciCode `test_data.h5` | none declared (the SciCode project is Apache-2.0) | nemoskills: `scicode`. Fetched at build time from the original Google Drive file, or from unofficial Hugging Face reuploads as fallbacks; sha256-checked either way. |
| NLTK data (punkt, punkt_tab; stopwords, words, averaged_perceptron_tagger_eng) | per-corpus terms, not checked one by one (NLTK data repo: Apache-2.0; nltk_data's index lists words as public domain and the tagger as MIT) | nemoskills: text processing, and the corpora BigCodeBench's tasks read. The ifbench image also has NLTK's stopwords and averaged_perceptron_tagger_eng. The lmeval image has punkt_tab only (ifeval's sentence splitter). The openinstruct-rl image has punkt, punkt_tab and words (upstream's IFEval verifier); the punkt models' README states no license. |
| spaCy `en_core_web_sm` 3.8.0 model | MIT (its `meta.json`); trained on OntoNotes 5 and WordNet 3.0, which carry their own terms | ifbench: a pinned wheel from spaCy's GitHub releases |
| open-instruct's `human_eval/data/` (`eval_instances_tulu_1.jsonl`, `eval_annotations_tulu_1.xlsx`) | none stated; it holds completions from Tulu models and ChatGPT | openinstruct-sft: part of the open-instruct checkout the image keeps (the code is Apache-2.0) |

### Run-time Downloads

Nothing in this table is in this repository or in the published images. A step's
template, script or example names or pins it, and the step downloads it on the compute
node (the user's cluster or cloud account) when it runs, from the upstream source and
under that source's terms. They are listed because the steps choose them by default or
show them in examples.

| Step | Dependency | Version | License | Notes |
|---|---|---|---|---|
| `train/nemo-rl` | `nvcr.io/nvidia/nemo-rl` container | v0.7.0, pinned by digest | [NVIDIA Software License Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/) and [Product-Specific Terms for NVIDIA AI Products](https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/) | Proprietary as a whole (the NeMo-RL source is Apache-2.0). Imported to a squashfs on the user's cluster. |
| `train/nemo-rl` (docs, build test) | `meta-llama/Llama-3.2-1B` model | | Llama 3.2 Community License | Gated, manual approval. The default base model in the examples; users pick their own. |
| `merge/mergekit` | [MergeKit](https://github.com/arcee-ai/mergekit) | 0.1.5 (`mergekit_version`) | LGPL-3.0 | Installed unmodified with uv into the step's own venv and invoked through its `mergekit-yaml` CLI. As of 2026-12, every release on PyPI is LGPL-3.0 (0.0.x are LGPL-3.0-or-later; 0.1.4 and 0.1.5 are LGPL-3.0-only); the v0.1.0 to v0.1.3 GitHub tags are BUSL-1.1 and not on PyPI. No GPL release found. (#238) |
| `eval/nemoskills` (`flores200`, `wmt24pp`) | [XCOMET-XXL](https://huggingface.co/Unbabel/XCOMET-XXL) model | revision `873bac1b` | CC-BY-NC-SA-4.0 | Non-commercial. Gated; downloaded with the user's `HF_TOKEN`. |
| `eval/nemoskills` (`aime26`, `hmmt-feb25`) | `MathArena/aime_2026`, `MathArena/hmmt_feb_2025` datasets | pinned revisions | CC-BY-NC-SA-4.0 | Non-commercial. |
| `eval/nemoskills` (`flores200`) | `openlanguagedata/flores_plus` dataset | pinned revision | CC-BY-SA-4.0 | Gated. |
| `eval/judged` (`profbench`) | `nvidia/ProfBench` dataset | pinned revision | NVIDIA Evaluation Dataset License | Custom terms (the ProfBench scripts in the image are MIT). |
| `eval/officeqa` | `databricks/OfficeQA` dataset | pinned revision | CC-BY-SA-4.0 | Gated. |
| `eval/olmes` (`task=gsm_symbolic::*`) | `apple/GSM-Symbolic` dataset | pinned revision | CC-BY-NC-ND-4.0 | Non-commercial, no derivatives. Read from the HF cache at run time; never redistributed. |
| `eval/bird` (`birdbench`) | BIRD `dev.zip` | sha256-pinned | CC-BY-SA-4.0 | |
| `data/dpk` (USAGE example) | `bigcode/starcoder` tokenizer | | BigCode OpenRAIL-M | Gated; the license carries use restrictions. An example value of the `TOKENIZER` parameter. |
| `train/distill` | `HuggingFaceTB/Countdown-Task-GOLD` dataset | | not declared | Special-cased when a user selects it; not a default. |
| `eval/swebench` | per-instance SWE-bench and SWE-bench Pro images | | MIT harness; each image holds a target repository under its own license (GPL-3.0 among them) | |
| eval benchmarks | `livecodebench/code_generation_lite` | pinned revision | declares only `cc` | `livecodebench-v6` |
| eval benchmarks | `openai/gdpval`, `SWE-bench/SWE-bench_Verified`, `ScaleAI/SWE-bench_Pro`, `li-lab/MMLU-ProX-Lite` datasets; `github.com/ekwinox117/multi-challenge` (pinned commit); MCPMark task state (`storage.mcpmark.ai`) | | not declared | `gdpval`, `swebench-verified`, `swebench-pro` (task content keeps each upstream repository's license), `mmlu-prox-lite` (no license metadata; the card text says MIT), `multi-challenge`, `mcpmark-*` |

The other benchmark datasets pinned in `steps/eval/scripts/prefetch_datasets.py`, the
benchmark files fetched by URL (IMO AnswerBench, MATH-500 from prm800k, IFBench,
BrowseComp from simple-evals), the `OpenSafetyLab/MD-Judge-v0.1` judge model that
`salad-bench` serves (Apache-2.0, like its `OpenSafetyLab/Salad-Data` questions), the
`nuprl/MultiPL-E` dataset the olmes family's MultiPL-E tasks read (MIT; only the
dataset: none of the MultiPL-E repository's evaluation code, whose BSD-3-Clause licence
adds a machine-learning restriction, is used), the `bigcode/bigcodebench` problems the
nemoskills BigCodeBench grader reads (Apache-2.0, like the `bigcodebench` 0.2.5 grader
in the BigCodeBench venv), the Granite, SmolLM2, Qwen2.5 and Mixtral example models,
and the `kernels-community` kernels were checked and are under the licenses this section
leaves out (`Idavidrein/gpqa` and `cais/hle` are gated). `allenai/tulu-3-sft-mixture`
(the openinstruct-sft example) is ODC-BY, but parts of the mixture carry their own
terms, which were not checked sample by sample. The build tests' inputs were checked
too. The distill and hf-export SLURM build tests pull `ibm-granite/granite-4.0-1b` and
`ibm-granite/granite-4.0-350m-base` (Apache-2.0) and the
`HuggingFaceTB/everyday-conversations-llama3.1-2k` dataset (Apache-2.0). The
openinstruct-sft build tests pull `allenai/tulu-3-sft-personas-algebra`. Its own card
declares no license; the Tulu 3 SFT mixture card lists it as ODC-BY-1.0 ("Tulu 3
Persona Algebra"). Like the mixture, it holds output generated by third-party models,
which carry their own terms. arena-hard-auto's data (`arena-hard-v2`)
and the CritPt grading API (a service) were not checked. Not audited one by one: the
repositories fm-tune and byoc clone from URLs the user supplies, the models users pull
through data-designer's Ollama, the packages data-prep-toolkit transforms and unitxt
install, and helper images (`python:3.13-bookworm`, `python:3.12-slim`,
`quay.io/fedora/fedora-minimal:42`; GPL and LGPL packages among their contents).
`nvcr.io/nvidia/pytorch`, used in examples in `docs/steps/` and
`docs/environments/skypilot-aws.md`, is under NVIDIA's container terms. Judge models are
endpoints the user supplies; nothing is downloaded for them.

### Open Items

These are unresolved after the checks described for each: the license texts and upstream
sources were read, and they don't settle the question. Each needs a maintainer decision,
with legal review where the project can get it.

- **Project-level license files in the images.** Images built from now on carry
  `/licenses`: the project LICENSE, a NOTICE (with every package's NOTICE file), a
  generated third-party license list and hand-kept extra notices (see [Licenses in
  images](../steps/README.md#licenses-in-images)), as well as an SPDX SBOM attached to
  their digest (see [SBOMs](../steps/README.md#sboms)). The uv binary is no longer in
  them (its crates' notices were missing; nothing runs it there). Images already on
  quay.io get them when re-published. Still open: whether a generated NOTICE and license
  list are enough as the project's notice (legal review); the license texts
  python-build-standalone's bundled libraries need, which its installs do not carry
  (`EXTRA_NOTICES.md` points at them); the same for the Java libraries in Ray's
  `ray_dist.jar` (openinstruct-sft and openinstruct-rl), whose `META-INF` carries the
  Apache-2.0 text and a few notices but not, for example, javassist's (MPL/LGPL) or
  JAXB's (CDDL/GPL); beaker-py (openinstruct-sft and openinstruct-rl), which declares no
  license (its earlier public repository is Apache-2.0); and an automated license check,
  the plan for the JavaScript bundles (#672 section C).
- **GPL source.** The images include GPL components (Debian and Ubuntu packages, GNU
  parallel among them; html2text, pglast, nvitop; the FFmpeg binary in imageio-ffmpeg;
  and, under the GCC runtime library exception, the libgfortran and libgomp bundled in
  numpy, scipy, scikit-learn, faiss-cpu and sentencepiece), and they carry no source
  offer or written notice for them. Checked: NVIDIA publishes the sources for its CUDA
  bases, and Debian and Ubuntu publish theirs, but the security upgrades applied at
  build time make the exact versions differ from the base image; imageio-ffmpeg's wheel
  carries no notice for its FFmpeg binary. Unresolved: whether the published images need
  a source offer or written notice of their own, and how to provide one.
- **NVIDIA `-devel` images.** Five published images (distill GPU, openinstruct-sft,
  openinstruct-rl, hf-peft-sft, and the autotunex CUDA base on
  `nvidia/cuda:13.0.0-devel`) keep the full CUDA toolkit of a `-devel` base. Checked:
  the Deep Learning Container License allows distributing a derived container that adds
  material functionality and passes on terms at least as protective, and bars
  distributing the container as a stand-alone product. Their
  `/licenses/EXTRA_NOTICES.md` now points at NVIDIA's terms (`/NGC-DL-CONTAINER-LICENSE`
  and the CUDA EULA). Unresolved: whether these images meet those terms, and whether
  that notice is enough; the license text alone doesn't settle it.
- **Restricted, share-alike and unlicensed data in the images.** The bird, ifbench and
  nemoskills images included compute-eval's problem sets, whose NVIDIA Evaluation Dataset
  License bars distributing them; nemo-skills pulls compute-eval in, and no curated
  benchmark uses it. Removed from the images built in this round (#947): every layer
  that syncs those extras deletes `compute_eval/releases/` from the venv, and a
  build-time assert keeps it out. Decision: the eval images published before this round
  that contain the data (the `bird`, `ifbench` and `nemoskills` GPU and CPU images at
  `f866aa72` and earlier tags) are removed from the registry once the recipes pinning
  the new `e0f48662` images are on `main`; the recipes and build tests now pin
  `e0f48662`. The nemoskills image also
  includes the CC-BY-SA-4.0 RULER data, and
  the essays and SciCode file for which no license was found (checked: the upstream
  repositories, Hugging Face cards and source sites); the openinstruct-sft image
  includes open-instruct's human-eval data, with no license stated. Unresolved: whether
  to keep them (and with which notices) or fetch them at run time like the non-commercial
  and undeclared datasets above.
- **Not audited:** the contents of every manylinux x86_64 wheel in the images' locks
  were listed, but not: statically linked third-party code inside the bundled
  executables other than `wandb-core` (for example ray's `gcs_server` and `raylet`, z3,
  ruff, py-spy and tilelang's libraries); packages with no wheel, built from source at
  image build (for example func-timeout and ipadic); the mcpmark harness venv, installed
  without a lock; the transitive dependencies of packages installed at run time without
  a lock (data-prep-toolkit transforms, unitxt, the judged sandbox's document
  libraries); the contents of the SWE-bench, terminal-bench and MCP-Atlas task images;
  RULER's `english_words.json` word list in the nemoskills image; the third-party
  JavaScript in harbor's viewer bundle (tbench), the same gap as the JavaScript bundles
  above; the exact Debian/Ubuntu package lists (listed in each digest's SBOM once it has
  one).

## License Compatibility Reference

| License                 | Compatible? | Notes |
|-------------------------|-------------|-------|
| MIT                     | Yes         | Permissive |
| BSD (2-Clause/3-Clause) | Yes         | Permissive |
| Apache-2.0              | Yes         | Same license |
| MPL-2.0                 | Yes         | Weak copyleft, file-level; permits combination with Apache 2.0 |
| LGPL                    | Yes*        | Compatible as unmodified library dep |
| EPL-2.0                 | Yes*        | ASF Category B; users may elect EPL-2.0 over GPL secondary |
| BUSL-1.1                | No          | Not open-source; not in any public-PyPI install path |
| GPL-2.0/3.0             | No          | Strong copyleft; not in any gbserver/gbcli install path (published step images: see Open Items) |

\* With conditions noted above.

## Source File License Notes

- Project source files carry the one-line `SPDX-License-Identifier: Apache-2.0` header; the "Granite.Build Authors" copyright statement lives in `NOTICE` (convention and check: "License headers" in CONTRIBUTING.md). Files ported from third-party projects keep their upstream notices.
- No source files contain proprietary, confidential, or All Rights Reserved headers.

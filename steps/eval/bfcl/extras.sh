# SPDX-License-Identifier: Apache-2.0

# bfcl family image setup (runs as root during the build; README.md).
#
# BFCL runs in its own venvs, beside the job venv: bfcl-eval's pins clash with the
# shared lock's (2026.3.23 pins filelock==3.20.0, networkx==3.3 and tree-sitter==0.21.3,
# where the other families resolve 4.2.1, 3.7 and 0.26.0; tbench's harbor needs
# filelock>=3.29.4), so the bfcl extra is gone from src/core/pyproject.toml and the
# job venv carries none of it. granite_evals.benchmarks.bfcl (v4) and bfcl_v3 (v3, the
# release before BFCL V4) each run their harness as a child process (python -I).
#
# /opt/bfcl-v3: bfcl-eval 2025.8.6.2, the last v3 release (same distribution, import
# name bfcl_eval, as v4's, so the two cannot share one environment either). Hash-locked
# in bfcl-v3-requirements.txt; the bfcl-eval wheel itself (whose sha256 bfcl_v3.py
# records as the dataset pin: BFCL's data ship inside it) must come as that wheel,
# never the sdist. --no-deps: the file is the complete compiled set, and it overrides
# bfcl-eval's datamodel-code-generator==0.25.7 pin (bfcl-v3-overrides.txt), which a
# resolving install would refuse. The import below loads every handler module,
# MiniCPM's too.
#
# /opt/bfcl-v4: bfcl-eval 2026.3.23, the versions the job venv's bfcl fork resolved
# before the extra left the shared lock (bfcl-v4-requirements.txt, seeded from it).
# sentence-transformers and faiss-cpu, only the memory_vector category's embedding
# backend, are dropped with torch and transformers (bfcl-v4-overrides.txt): the
# category is refused at selection, and every other category's backend is imported
# below (the whole func_source_code package except memory_vector, which the list
# comprehension skips), together with every handler module and the generation and
# evaluation entry points, so an import the venv cannot serve fails the build.
uv venv --python /usr/local/bin/python3 /opt/bfcl-v3
uv pip install --no-cache --python /opt/bfcl-v3/bin/python --require-hashes --only-binary bfcl-eval \
    --no-deps -r /tmp/extras/bfcl-v3-requirements.txt
/opt/bfcl-v3/bin/python -I -c "import bfcl_eval.constants.model_config, bfcl_eval.eval_checker.eval_runner; \
from importlib.metadata import version; \
print('bfcl-v3 env', version('bfcl-eval'), 'datamodel-code-generator', version('datamodel-code-generator'))"
uv pip freeze --python /opt/bfcl-v3/bin/python > /opt/bfcl-v3/granite-freeze.txt
uv venv --python /usr/local/bin/python3 /opt/bfcl-v4
uv pip install --no-cache --python /opt/bfcl-v4/bin/python --require-hashes --only-binary bfcl-eval \
    --no-deps -r /tmp/extras/bfcl-v4-requirements.txt
/opt/bfcl-v4/bin/python -I -c "import importlib, pkgutil; \
import bfcl_eval._llm_response_generation, bfcl_eval.constants.model_config, bfcl_eval.eval_checker.eval_runner; \
import bfcl_eval.eval_checker.multi_turn_eval.func_source_code as fsc; \
[importlib.import_module(f'{fsc.__name__}.{m.name}') for m in pkgutil.iter_modules(fsc.__path__) if m.name != 'memory_vector']; \
from importlib.metadata import version; \
print('bfcl-v4 env', version('bfcl-eval'), 'datamodel-code-generator', version('datamodel-code-generator'), \
      'without sentence-transformers/faiss-cpu (memory_vector is refused at selection)')"
uv pip freeze --python /opt/bfcl-v4/bin/python > /opt/bfcl-v4/granite-freeze.txt
chmod -R a+rX /opt/bfcl-v3 /opt/bfcl-v4

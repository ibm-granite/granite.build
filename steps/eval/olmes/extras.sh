# SPDX-License-Identifier: Apache-2.0

# Image setup for the `olmes` family: upstream OLMES (allenai/olmes,
# Apache-2.0) in its own side venv, reached by granite_evals.benchmarks.olmes
# as a subprocess. The Dockerfile bind-mounts the family directory at
# $FAMILY (olmes.in, olmes-requirements.txt, patches/, harness/). No dataset
# is baked: the tasks read the HF cache (prefetch_datasets.py) or, for
# deepmind_math, the data OLMES ships in its own tree.
FAMILY=${FAMILY:-/tmp/extras/olmes}

# OLMES at the pinned commit. The codeload tarball's sha256 is provenance only
# (GitHub regenerates tarball bytes); the enforced pin is the digest of the
# extracted tree BEFORE the patches, the same scheme as tree_digest() in
# olmes/src/olmes.py, whose tests check these pins agree with the module's.
COMMIT=5a51f502d463b8cdc4a2dcad7d7096c41ff1197e
TARBALL_SHA256=3c715ec4e38602735a6e2cd690f2d6a0fc8030da744e2923663c53684517bc47
TREE_SHA256=6b95e7e94bd932b5f461be96ea075c4be80993f70138b20b8d983ee2e1e4ae16

DEST=/opt/olmes/$COMMIT
mkdir -p "$DEST"
curl -fsSL --retry 5 -o /tmp/olmes.tar.gz \
    "https://codeload.github.com/allenai/olmes/tar.gz/$COMMIT"
echo "$TARBALL_SHA256  /tmp/olmes.tar.gz" | sha256sum -c -
tar -xzf /tmp/olmes.tar.gz -C "$DEST" --strip-components=1
rm -f /tmp/olmes.tar.gz

GOT=$(python3 - "$DEST" <<'EOF'
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
h = hashlib.sha256()
for p in sorted(root.rglob("*")):
    if p.is_file():
        h.update(p.relative_to(root).as_posix().encode())
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
print(h.hexdigest())
EOF
)
[ "$GOT" = "$TREE_SHA256" ] || { echo "olmes tree digest $GOT != $TREE_SHA256" >&2; exit 1; }

# granite.build's patches (each one's header says why), then the in-job
# MultiPL-E executor patch 0003 routes to. The marker's first line is the
# commit (the module checks it); the rest records the sha256 of every patch
# and harness file applied.
for p in "$FAMILY"/patches/*.patch; do
    patch -d "$DEST" -p1 --forward --no-backup-if-mismatch < "$p"
done
install -m 644 "$FAMILY/harness/multiple_exec.py" \
    "$DEST/oe_eval/metrics/code_evals/code_execution_granite.py"
# The bridge's entry point (run by the venv's interpreter, outside the package).
install -m 644 "$FAMILY/harness/granite_driver.py" "$DEST/granite_driver.py"
{
    echo "$COMMIT"
    (cd "$FAMILY" && sha256sum patches/*.patch harness/*.py)
} > "$DEST/.granite-commit"

# The side venv: the compiled, hash-pinned set, --no-deps (olmes.in says why
# OLMES's own metadata is not used); --index-strategy unsafe-best-match lets
# torch==2.14.0+cpu come from the PyTorch CPU index the file names. OLMES
# itself goes in editable, --no-deps: the patched tree IS the code that runs.
# UV_NO_CONFIG is set by the Dockerfile.
uv venv --python python3.12 "$DEST/.venv"
uv pip install --python "$DEST/.venv/bin/python" --require-hashes --no-deps \
    --index-strategy unsafe-best-match -r "$FAMILY/olmes-requirements.txt"
uv pip install --python "$DEST/.venv/bin/python" --no-deps -e "$DEST"
uv pip freeze --python "$DEST/.venv/bin/python" > "$DEST/granite-freeze.txt"

# javatuples for MultiPL-E Java: every humaneval-java prompt imports
# org.javatuples (Apache-2.0; Maven Central, sha256-pinned).
JAVATUPLES_SHA256=2eda5b19d9820e1cc2f69fcd01639a715a673c11f8507e3d1ed593cf765d5e0a
mkdir -p /opt/olmes/lib
curl -fsSL --retry 5 -o /opt/olmes/lib/javatuples-1.2.jar \
    https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar
echo "$JAVATUPLES_SHA256  /opt/olmes/lib/javatuples-1.2.jar" | sha256sum -c -

# Smoke: the task registry loads (no model, no network), and the executor
# grades one program per MultiPL-E language with the image's toolchains.
(cd /tmp && HF_HUB_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True "$DEST/.venv/bin/python" -I -c '
from oe_eval.tasks.oe_eval_tasks import TASK_REGISTRY
from oe_eval.metrics.code_evals.code_execution_granite import missing_toolchains, LANGUAGES
assert len(TASK_REGISTRY) > 800, len(TASK_REGISTRY)
assert not missing_toolchains(sorted(LANGUAGES)), missing_toolchains(sorted(LANGUAGES))
print("olmes tasks:", len(TASK_REGISTRY))
')

chmod -R a+rX /opt/olmes
du -sh "$DEST" "$DEST/.venv"

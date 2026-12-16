# SPDX-License-Identifier: Apache-2.0

# NeMo-Skills family image setup (runs as root during the build; README.md).
# Everything fetched here is pinned by commit and/or sha256 and verified.

fetch() {  # fetch <out> <sha256> <url>...: the first URL whose content matches
    local out=$1 sha=$2 url
    shift 2
    for url in "$@"; do
        rm -f "$out.part"
        if curl -fL --retry 3 --retry-delay 5 -o "$out.part" "$url" \
            && echo "$sha  $out.part" | sha256sum -c -; then
            mv "$out.part" "$out"
            return 0
        fi
        echo "fetch: $url did not give $sha, trying the next source" >&2
    done
    rm -f "$out.part"
    echo "fetch: no source gave $out with sha256 $sha" >&2
    return 1
}

# ns's RULER prepare checks for git-lfs; unzip for the nltk data.
apt-get update
apt-get install -y --no-install-recommends git-lfs unzip

# --- SciCode (scicode): ns's sandbox server env and test data ---------------------
# ns's sandbox image (dockerfiles/Dockerfile.sandbox @ ns bcf059af) runs Python 3.10
# with requirements/sandbox.lock, and its SciCode evaluator then force-installs
# scipy==1.10.1 (which takes numpy to 1.26.4). This env is that end state for the
# packages SciCode and the server use, at the lock's versions. `pip` in it is a
# no-op, so the evaluator's own pip calls cannot change it at run time.
export UV_PYTHON_INSTALL_DIR=/opt/uv-python
# The build runs this from /opt/granite-evals, whose pyproject.toml overrides numpy>=2
# ([tool.uv] override-dependencies): uv pip would apply that here too, and
# scipy 1.10.1 cannot load under numpy 2. These envs take no project config.
export UV_NO_CONFIG=1
uv venv --python 3.10 /opt/ns-sandbox
uv pip install --python /opt/ns-sandbox/bin/python \
    flask==3.1.3 werkzeug==3.1.8 ipython==8.39.0 traitlets==5.14.3 psutil==7.2.2 \
    numpy==1.26.4 scipy==1.10.1 sympy==1.14.0 mpmath==1.3.0 h5py==3.16.0 matplotlib==3.10.8
cat > /opt/ns-sandbox/bin/pip <<'EOF'
#!/bin/sh
echo "granite: pip is disabled in the SciCode sandbox (its packages are pinned in the image): pip $*" >&2
exit 0
EOF
chmod 755 /opt/ns-sandbox/bin/pip
uv pip freeze --python /opt/ns-sandbox/bin/python > /opt/ns-sandbox/granite-freeze.txt
# The uv-managed CPython's own pip vendors a certifi the image scan flags
# (GHSA-6q48-6c7w-9gw2). Nothing uses that pip -- uv built and populated the
# venv, and the venv's pip is the no-op stub below -- so it leaves the image.
rm -rf /opt/uv-python/*/lib/python3.10/site-packages/pip /opt/uv-python/*/lib/python3.10/site-packages/pip-*.dist-info
chmod -R a+rX /opt/uv-python /opt/ns-sandbox

# SciCode's test targets, where ns's evaluator reads them. The Google Drive file ns's
# sandbox image downloads; two HF copies (same sha256) as fallbacks.
mkdir -p /data
fetch /data/test_data.h5 48b0272a88b17dbd29777c217e1b4fb2b019b92e11cc2add847409db9541b890 \
    "https://drive.usercontent.google.com/download?id=17G_k65N_6yFFZ2O-jQH00Lh6iaw3z-AW&export=download&confirm=t" \
    "https://huggingface.co/datasets/Srimadh/Scicode-test-data-h5/resolve/72c247d3a8410921b2e848e046d71ed63d9a0ddb/test_data.h5" \
    "https://huggingface.co/datasets/Innovator-Evaluation/scicode_h5py_file/resolve/dca99b73bea8d63a41b11446f29e3e82db7d948c/test_data.h5"
chmod 644 /data/test_data.h5

# --- RULER (ruler-*): the generator scripts and their source data -----------------
RULER_COMMIT=c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
git init -q /opt/ruler
git -C /opt/ruler fetch -q --depth 1 https://github.com/NVIDIA/RULER "$RULER_COMMIT"
GIT_LFS_SKIP_SMUDGE=1 git -C /opt/ruler checkout -q FETCH_HEAD
rm -rf /opt/ruler/.git
echo "$RULER_COMMIT" > /opt/ruler/GRANITE_EVALS_COMMIT
J=/opt/ruler/scripts/data/synthetic/json
fetch "$J/english_words.json" affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca \
    "https://media.githubusercontent.com/media/NVIDIA/RULER/$RULER_COMMIT/scripts/data/synthetic/json/english_words.json"
fetch "$J/squad.json" 80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8 \
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
fetch "$J/hotpotqa.json" e3da074df24e8369009918aa5cdbdd254dadcde4c63f7569d36afd6f2268caa8 \
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json" \
    "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json"
# The essays: RULER's own download script (49 from gkamradt's repo, the rest from
# paulgraham.com), checked against the sha256 of the pinned result.
uv venv --python /usr/local/bin/python3 /tmp/pg-venv
uv pip install --python /tmp/pg-venv/bin/python html2text==2025.4.15 beautifulsoup4==4.15.0 tqdm==4.67.1
(cd "$J" && /tmp/pg-venv/bin/python download_paulgraham_essay.py | tail -3)
echo "8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd  $J/PaulGrahamEssays.json" | sha256sum -c -
rm -rf /tmp/pg-venv "$J/essay_repo" "$J/essay_html"
chmod -R a+rX /opt/ruler

# nltk data from a pinned nltk_data commit (checked by git blob id, then recorded by
# sha256): the sentence tokenizer for RULER's generators, and the three packages
# BigCodeBench's tasks read (stopwords, as in the ifbench image; words: public
# domain and averaged_perceptron_tagger_eng: MIT, per nltk_data's index.xml).
# /usr/local/share/nltk_data is on nltk's default path for every env in the
# image, /opt/bigcodebench included.
NLTK_DATA_COMMIT=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
for z in tokenizers/punkt:da7ffbd1e6fd6cc5c2f6879c2d4da23c7691944c \
    tokenizers/punkt_tab:5e5ff6137d5ee6025e400d1c3a7b21914c48b635 \
    corpora/stopwords:56d35b5d204d64480f71edc0f5f82aebce6730b6 \
    corpora/words:d1a5a834a19fc3bf77f5dd663e1779fe8f7a2c50 \
    taggers/averaged_perceptron_tagger_eng:b792e19546a5711218a05f4029ef17c8d62cd839; do
    pkg=${z%%:*} blob=${z#*:}
    name=${pkg#*/} D=/usr/local/share/nltk_data/${pkg%%/*}
    mkdir -p "$D"
    curl -fL --retry 3 -o "$D/$name.zip" \
        "https://raw.githubusercontent.com/nltk/nltk_data/$NLTK_DATA_COMMIT/packages/$pkg.zip"
    got=$( (printf 'blob %s\0' "$(stat -c %s "$D/$name.zip")"; cat "$D/$name.zip") | sha1sum | cut -d' ' -f1)
    [ "$got" = "$blob" ] || { echo "nltk $name.zip: git blob $got != $blob" >&2; exit 1; }
    sha256sum "$D/$name.zip" >> /usr/local/share/nltk_data/GRANITE_EVALS_SHA256
    unzip -q -o "$D/$name.zip" -d "$D"
done
# go-w: nltk (3.10.4 on) reads no data from a directory or file that is group- or
# world-writable, and unzip keeps the zips' own 0775 directory modes.
chmod -R a+rX,go-w /usr/local/share/nltk_data

# --- WMT24++ (wmt24pp): the COMET scorer's env -------------------------------------
# ns scores translations with unbabel-comet (XCOMET-XXL), which it pip-installs
# unpinned at run time. unbabel-comet needs transformers<5, numpy<2 and protobuf<5,
# which the job venv's torch stack (transformers 5.20.2, numpy 2.x) cannot share,
# so it gets its own env, hash-locked in
# comet-requirements.txt (setuptools<81: comet imports pkg_resources). The model is
# not baked in: it is gated (CC-BY-NC-SA-4.0); the run downloads it at a pinned
# revision (granite_evals.benchmarks.nemo_skills_extended.WMT24pp).
uv venv --python /usr/local/bin/python3 /opt/comet
uv pip install --python /opt/comet/bin/python --require-hashes -r /tmp/extras/comet-requirements.txt
/opt/comet/bin/python -c "import comet, torch, transformers; print('comet env', torch.__version__, transformers.__version__)"
uv pip freeze --python /opt/comet/bin/python > /opt/comet/granite-freeze.txt
chmod -R a+rX /opt/comet

# --- BigCodeBench (nemoskills benchmark=bigcodebench): the grading env ------------
# ns grades with bigcodebench's own evaluator, which it pip-installs (with
# BigCodeBench's eval requirements, unpinned, from GitHub main) at run time. Its
# ~70 libraries cannot share the job venv, so they get their own env, hash-locked
# in bigcodebench-requirements.txt (compiled from bigcodebench.in, at current
# versions). bigcodebench itself goes in --no-deps: its declared dependencies are
# its generation stack (vllm, provider SDKs), which local grading never imports
# (bigcodebench_runner.py stubs those modules). The job venv's `bigcodebench` is a
# stand-in (nemoskills/harness/bigcodebench, granite_evals.benchmarks.bigcodebench_grader).
BIGCODEBENCH_WHEEL=bigcodebench-0.2.5-py3-none-any.whl
BIGCODEBENCH_WHEEL_SHA256=7adda739687317102db71b3088d2b6e8350c887a16245a7e7c5272f893c11ae3
# The lock's setuptools goes in first and everything is built against it
# (--no-build-isolation): tempdir, wget, wikipedia and wordninja publish only
# sdists, and an isolated build would fetch an unpinned, unhashed backend.
uv venv --python /usr/local/bin/python3 /opt/bigcodebench
awk '/^setuptools==/ {p = 1; print; next} p && /^    --hash=/ {print; next} {p = 0}' \
    /tmp/extras/bigcodebench-requirements.txt > /tmp/bcb-build-requirements.txt
grep -q -- '--hash=' /tmp/bcb-build-requirements.txt || { echo "no hashed setuptools in bigcodebench-requirements.txt" >&2; exit 1; }
uv pip install --python /opt/bigcodebench/bin/python --require-hashes --no-deps -r /tmp/bcb-build-requirements.txt
rm -f /tmp/bcb-build-requirements.txt
uv pip install --python /opt/bigcodebench/bin/python --require-hashes --no-build-isolation \
    -r /tmp/extras/bigcodebench-requirements.txt
mkdir -p /tmp/bcb-wheel
fetch "/tmp/bcb-wheel/$BIGCODEBENCH_WHEEL" "$BIGCODEBENCH_WHEEL_SHA256" \
    "https://files.pythonhosted.org/packages/py3/b/bigcodebench/$BIGCODEBENCH_WHEEL"
uv pip install --python /opt/bigcodebench/bin/python --no-deps "/tmp/bcb-wheel/$BIGCODEBENCH_WHEEL"
rm -rf /tmp/bcb-wheel
# The wheel went in --no-deps: import its evaluator through the runner's own
# stubs, so a module it loads that is neither locked nor stubbed fails the build
# here, not in an offline grading job.
(cd /tmp && /opt/bigcodebench/bin/python -I -c '
import sys
sys.path.insert(0, "/tmp/extras")
import bigcodebench_runner as r
r.install_stubs()
import bigcodebench
from bigcodebench.evaluate import evaluate
from bigcodebench.eval import untrusted_check
from bigcodebench.gen.util import trusted_check
print("bigcodebench env", bigcodebench.__version__)
')
uv pip freeze --python /opt/bigcodebench/bin/python > /opt/bigcodebench/granite-freeze.txt
chmod -R a+rX /opt/bigcodebench

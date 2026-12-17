# SPDX-License-Identifier: Apache-2.0

# NLTK's punkt_tab sentence tokenizer for lm-eval's ifeval task. Its instruction
# checkers (lm_eval/tasks/ifeval/instructions_util.py) nltk.download() punkt_tab at
# import when nltk cannot find it, which fails in an offline job. Baked here, at a
# default nltk search path, from the nltk_data commit ifbench/extras.sh pins, and
# checked against the archive's sha256 (the one nltk_data's index.xml lists).
NLTK_DATA_COMMIT=550b6625bcef1f2abff2ff770a5a0d272c9c6b2a
PUNKT_TAB_SHA256=e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106

nltk=/usr/local/share/nltk_data
mkdir -p "$nltk/tokenizers"
curl -fsSL --retry 5 -o /tmp/punkt_tab.zip \
    "https://raw.githubusercontent.com/nltk/nltk_data/${NLTK_DATA_COMMIT}/packages/tokenizers/punkt_tab.zip"
echo "${PUNKT_TAB_SHA256}  /tmp/punkt_tab.zip" | sha256sum -c -
python3 -m zipfile -e /tmp/punkt_tab.zip "$nltk/tokenizers"
rm /tmp/punkt_tab.zip
# go-w: nltk (3.10.4 on) reads no data from a directory or file that is group- or
# world-writable.
chmod -R a+rX,go-w "$nltk"

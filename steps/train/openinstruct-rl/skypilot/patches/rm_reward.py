# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct ground_truth_utils.py (pinned commit).

Adds two verifiers that score a reply with a reward model served over HTTP (the
rm-server step, steps/serve/rm-server), the reward the IBM fork of grpo_fast
called the "general" reward:

``general_rm``
    The label is a JSON object ``{"messages": [<prompt messages>]}``. The verifier
    POSTs ``{"chats": [<prompt messages> + {"role": "assistant", "content":
    <reply>}]}`` to ``$RM_API_URL/get_scores`` and takes ``scores[0]``.

``general_identity_rm``
    The same, with ``"keywords"`` (a list) and ``"keyword_bonus"`` (a number) in the
    label as well: the reply earns ``keyword_bonus * <keywords found> /
    <keywords>`` on top of the reward model's score (case-insensitive substring
    match). The identity system prompt is already in the label's messages (the
    step's data converter puts it there).

Upstream multiplies every verifier score by ``--verification_reward`` (default
10) and the verifier's weight. These verifiers take ``1 / verification_reward`` as
their weight, so the reward model's score enters the reward unscaled, as it did in
the fork. A reward model that cannot be reached, or answers with anything but one
finite score, is retried and then RAISES: a silent 0 would train on a wrong
reward. Environment: ``RM_API_URL`` (required when a row uses these verifiers),
``RM_API_TOKEN_FILE`` (the rm-server step's 0600 token file; its token is sent as
``Authorization: Bearer <token>``), ``RM_API_TIMEOUT`` seconds per request
(default 120), ``RM_API_RETRIES`` (default 5). The token file is read when the
verifiers are built, so an unreadable or empty one fails the trainer at start-up.

``build_all_verifiers`` registers every direct ``VerifierFunction`` subclass, so
the classes only need to be defined before it. Exits non-zero if the anchor is not
found exactly once, or if the module already defines either name, so an upstream
change fails the image build.
"""

import pathlib
import sys

ANCHOR = "\ndef build_all_verifiers(args, streaming_config=None) -> dict[str, VerifierFunction]:\n"

BLOCK = '''
# ---- openinstruct-rl: reward-model verifiers (patches/rm_reward.py) ----------------
import math as _rm_math
import threading as _rm_threading
import time as _rm_time


@dataclasses.dataclass
class RewardModelVerifierConfig(VerifierConfig):
    """The one setting the reward-model verifiers read: the scale they undo."""

    verification_reward: float = 10.0


_RM_SESSION = None
_RM_SESSION_LOCK = _rm_threading.Lock()


def _rm_session() -> requests.Session:
    global _RM_SESSION
    with _RM_SESSION_LOCK:
        if _RM_SESSION is None:
            session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64)
            session.mount("http://", adapter)
            session.mount("https://", adapter)
            _RM_SESSION = session
        return _RM_SESSION


def _rm_auth_headers() -> dict[str, str]:
    """The rm-server's bearer-token header, from the file RM_API_TOKEN_FILE names.

    No header when the variable is unset or empty.

    :raises RuntimeError: If the file cannot be read or holds no token.
    """
    path = os.environ.get("RM_API_TOKEN_FILE", "")
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError as e:
        raise RuntimeError(f"openinstruct-rl: cannot read the reward model's token file {path}: {e}") from e
    if not token:
        raise RuntimeError(f"openinstruct-rl: the reward model's token file {path} is empty")
    return {"Authorization": f"Bearer {token}"}


def _rm_label(label: Any) -> dict:
    """The label as a dict: a JSON object, or a one-item list holding one."""
    value = label
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
        if isinstance(value, str):
            value = json.loads(value)
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
        raise ValueError(f"reward-model label must be a JSON object with a messages list, got {str(label)[:200]!r}")
    return value


def rm_score(messages: list, reply: str, headers: dict[str, str] | None = None) -> float:
    """Score ``messages`` + the reply with the reward model at $RM_API_URL."""
    url = os.environ.get("RM_API_URL", "").strip().rstrip("/")
    if not url:
        raise RuntimeError("a row uses a reward-model verifier but RM_API_URL is not set")
    timeout = float(os.environ.get("RM_API_TIMEOUT", "120"))
    retries = max(1, int(os.environ.get("RM_API_RETRIES", "5")))
    chat = list(messages) + [{"role": "assistant", "content": reply}]
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = _rm_session().post(url + "/get_scores", json={"chats": [chat]}, headers=headers or {}, timeout=timeout)
            response.raise_for_status()
            scores = response.json()["scores"]
            if not isinstance(scores, list) or len(scores) != 1:
                raise ValueError(f"expected one score, got {str(scores)[:200]}")
            score = float(scores[0])
            if not _rm_math.isfinite(score):
                raise ValueError(f"score is not finite: {score}")
            return score
        except Exception as e:  # retried, then raised below
            last_error = e
            logger.warning("reward model %s, attempt %d/%d: %s", url, attempt + 1, retries, e)
            if attempt + 1 < retries:
                _rm_time.sleep(min(30.0, 2.0**attempt))
    raise RuntimeError(f"reward model at {url} failed {retries} times; last error: {last_error}")


def _rm_weight(verifier_config: VerifierConfig | None) -> float:
    scale = getattr(verifier_config, "verification_reward", 10.0) or 0.0
    # With verification_reward 0 every verifier reward is 0 whatever the weight.
    return 1.0 / scale if scale else 1.0


class GeneralRMVerifier(VerifierFunction):
    """The reward model's score for the reply, unscaled (see patches/rm_reward.py)."""

    def __init__(self, verifier_config: VerifierConfig | None = None) -> None:
        super().__init__("general_rm", weight=_rm_weight(verifier_config), verifier_config=verifier_config)
        self._auth_headers = _rm_auth_headers()

    @classmethod
    def get_config_class(cls) -> type:
        return RewardModelVerifierConfig

    def __call__(
        self,
        tokenized_prediction: list[int],
        prediction: str,
        label: Any,
        query: str | None = None,
        rollout_state: dict | None = None,
    ) -> VerificationResult:
        return VerificationResult(score=rm_score(_rm_label(label)["messages"], prediction, self._auth_headers))


class GeneralIdentityRMVerifier(VerifierFunction):
    """The reward model's score plus a keyword bonus (see patches/rm_reward.py)."""

    def __init__(self, verifier_config: VerifierConfig | None = None) -> None:
        super().__init__("general_identity_rm", weight=_rm_weight(verifier_config), verifier_config=verifier_config)
        self._auth_headers = _rm_auth_headers()

    @classmethod
    def get_config_class(cls) -> type:
        return RewardModelVerifierConfig

    def __call__(
        self,
        tokenized_prediction: list[int],
        prediction: str,
        label: Any,
        query: str | None = None,
        rollout_state: dict | None = None,
    ) -> VerificationResult:
        spec = _rm_label(label)
        score = rm_score(spec["messages"], prediction, self._auth_headers)
        keywords = [str(k).lower() for k in spec.get("keywords") or []]
        if keywords:
            text = prediction.lower()
            found = sum(1 for k in keywords if k in text)
            score += float(spec.get("keyword_bonus", 0.0)) * found / len(keywords)
        return VerificationResult(score=score)

'''


def patch(path: pathlib.Path) -> None:
    """Insert the reward-model verifiers before ``build_all_verifiers`` in ``path``.

    :param path: open_instruct/ground_truth_utils.py.
    :raises SystemExit: If the anchor is not found exactly once, or a name the
        block defines already exists.
    """
    text = path.read_text()
    if text.count(ANCHOR) != 1:
        sys.exit(
            f"openinstruct-rl: rm_reward patch anchor not found exactly once in {path}"
        )
    for name in (
        "class GeneralRMVerifier",
        "class GeneralIdentityRMVerifier",
        "def rm_score(",
    ):
        if name in text:
            sys.exit(
                f"openinstruct-rl: rm_reward patch: {path} already defines '{name}'"
            )
    for needed in (
        "import dataclasses\n",
        "import json\n",
        "import os\n",
        "import requests\n",
    ):
        if needed not in text:
            sys.exit(
                f"openinstruct-rl: rm_reward patch: {path} no longer has '{needed.strip()}'"
            )
    path.write_text(text.replace(ANCHOR, BLOCK + ANCHOR))


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))

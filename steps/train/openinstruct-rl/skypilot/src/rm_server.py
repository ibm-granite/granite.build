# SPDX-License-Identifier: Apache-2.0

"""Serve a sequence-classification reward model over HTTP for GRPO's reward.

The rm-server step (steps/serve/rm-server) runs this from the openinstruct-rl
image; the openinstruct-rl trainer's ``general_rm`` / ``general_identity_rm``
verifiers (patches/rm_reward.py) call it.

``POST /get_scores`` ``{"chats": [[{"role": ..., "content": ...}, ...], ...]}``
    returns ``{"scores": [<float>, ...]}``, one per chat: the model's single logit
    for the chat formatted with the model's own chat template. A chat longer
    than ``--max-length`` tokens is cut from the LEFT, so the reply being scored
    is kept.
``GET /health``
    ``{"status": "ok", "model": <dir>}`` once the model is loaded (the port opens
    only then).

Every request but ``GET /health`` must carry ``Authorization: Bearer <token>``,
the token in ``--token-file`` (written 0600 by the rm-server step, which publishes
the file's path for the trainer); any other request is answered 401.

The model must be an ``AutoModelForSequenceClassification`` checkpoint with one
label (a scalar reward). Requests are scored in batches of ``--batch-size``, one
batch on the GPU at a time.

CONTRACT
  rm_server.py --model <dir> --token-file <file> [--host 0.0.0.0] [--port 8000]
      [--batch-size 8] [--max-length 4096] [--dtype bfloat16|float16|float32]
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations
# at runtime, and `Request` is imported inside build_app, so a string annotation
# would not resolve and the request would be read as a query parameter (HTTP 422).
import argparse
import hmac
import math
import sys
import threading
from typing import Any, Callable

Scorer = Callable[[list[list[dict[str, str]]]], list[float]]


_UNAUTHORIZED = b'{"detail":"missing or wrong bearer token"}'


class BadRequest(ValueError):
    """A request the server answers with HTTP 400."""


def read_token(path: str) -> bytes:
    """Return the token in ``path``, stripped, as bytes.

    :raises SystemExit: If the file is unreadable or holds no token, so the server
        never starts without one.
    """
    try:
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError as e:
        raise SystemExit(f"rm-server: ERROR cannot read the token file {path}: {e}")
    if not token:
        raise SystemExit(f"rm-server: ERROR the token file {path} holds no token")
    return token.encode()


class BearerTokenMiddleware:
    """Refuse HTTP requests without the bearer token, except GET /health."""

    def __init__(self, app: Any, token: bytes) -> None:
        """Wrap ``app``; a request must present ``token``."""
        if not token:
            raise ValueError("an empty token would let every request through")
        self.app = app
        self.expected = b"Bearer " + token

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Pass an authorised request (or a non-HTTP event) on; answer 401 otherwise."""
        if scope["type"] == "http" and not (
            scope.get("method") == "GET" and scope.get("path") == "/health"
        ):
            got = b""
            for name, value in scope.get("headers", []):
                if name.lower() == b"authorization":
                    got = value
                    break
            if not hmac.compare_digest(got, self.expected):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(_UNAUTHORIZED)).encode()),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": _UNAUTHORIZED})
                return
        await self.app(scope, receive, send)


def check_chats(payload: Any) -> list[list[dict[str, str]]]:
    """The ``chats`` of a request body, checked.

    :raises BadRequest: Unless it is a non-empty list of non-empty lists of
        ``{role, content}`` string messages.
    """
    chats = payload.get("chats") if isinstance(payload, dict) else None
    if not isinstance(chats, list) or not chats:
        raise BadRequest(
            'body must be {"chats": [[{"role": ..., "content": ...}, ...], ...]}'
        )
    out = []
    for i, chat in enumerate(chats):
        if not isinstance(chat, list) or not chat:
            raise BadRequest(f"chats[{i}] must be a non-empty list of messages")
        msgs = []
        for j, m in enumerate(chat):
            if (
                not isinstance(m, dict)
                or not isinstance(m.get("role"), str)
                or not isinstance(m.get("content"), str)
            ):
                raise BadRequest(f"chats[{i}][{j}] must be {{role: str, content: str}}")
            msgs.append({"role": m["role"], "content": m["content"]})
        out.append(msgs)
    return out


def pads_with_eos(pad_token_id: int | None, eos_token_id: int | None) -> bool:
    """Whether padding would reuse EOS, so a batch must not be padded.

    A sequence-classification head pools the last token that is not
    ``config.pad_token_id``. With pad == EOS, a chat whose template ends on EOS
    would be pooled one token early (on the token before its EOS), shifting its
    score. Unpadded, with ``pad_token_id`` None, the head pools the true last
    token, which is what an unpadded forward at training time sees.
    """
    return pad_token_id is None or pad_token_id == eos_token_id


def make_scorer(
    model_dir: str, *, batch_size: int, max_length: int, dtype: str
) -> Scorer:
    """Load the reward model and return a function scoring a list of chats."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "right"
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit(
            f"rm-server: ERROR {model_dir} has no chat template; the reward model needs its own."
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=getattr(torch, dtype)
    )
    if model.config.num_labels != 1:
        raise SystemExit(
            f"rm-server: ERROR {model_dir} has {model.config.num_labels} labels; a reward model has one."
        )
    unpadded = pads_with_eos(tokenizer.pad_token_id, tokenizer.eos_token_id)
    if unpadded:
        # One chat per forward, so no padding and nothing to mistake for it.
        print(
            f"rm-server: {model_dir} has no pad token distinct from EOS; "
            "scoring one chat per forward pass",
            flush=True,
        )
        model.config.pad_token_id = None
        batch_size = 1
    else:
        # The head must look for the id the tokenizer pads with.
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device).eval()
    lock = threading.Lock()

    def score(chats: list[list[dict[str, str]]]) -> list[float]:
        texts = [tokenizer.apply_chat_template(c, tokenize=False) for c in chats]
        scores: list[float] = []
        with lock, torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                enc = tokenizer(
                    texts[start : start + batch_size],
                    add_special_tokens=False,
                    padding=not unpadded,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits
                scores.extend(float(x) for x in logits[:, 0].float().cpu())
        return scores

    return score


def build_app(scorer: Scorer, model_dir: str, token: bytes):
    """The FastAPI app around ``scorer``, behind ``token``."""
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI(title="rm-server")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model": model_dir}

    @app.post("/get_scores")
    async def get_scores(request: Request) -> dict[str, list[float]]:
        try:
            chats = check_chats(await request.json())
        except BadRequest as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        except ValueError:
            raise HTTPException(status_code=400, detail="body is not JSON") from None
        # The GPU work runs in a worker thread, so /health stays responsive.
        import anyio

        scores = await anyio.to_thread.run_sync(scorer, chats)
        if len(scores) != len(chats) or not all(math.isfinite(s) for s in scores):
            raise HTTPException(
                status_code=500, detail="the reward model returned a non-finite score"
            )
        return {"scores": scores}

    return BearerTokenMiddleware(app, token)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Serve a reward model for GRPO.", allow_abbrev=False
    )
    p.add_argument("--model", required=True)
    p.add_argument("--token-file", required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument(
        "--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16"
    )
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.max_length < 1:
        p.error("--batch-size and --max-length must be positive")
    token = read_token(args.token_file)
    print(f"rm-server: loading {args.model}", flush=True)
    scorer = make_scorer(
        args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        dtype=args.dtype,
    )
    import uvicorn

    print(f"rm-server: serving on {args.host}:{args.port}", flush=True)
    uvicorn.run(
        build_app(scorer, args.model, token),
        host=args.host,
        port=args.port,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

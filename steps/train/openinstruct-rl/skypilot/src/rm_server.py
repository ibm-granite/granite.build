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

The model must be an ``AutoModelForSequenceClassification`` checkpoint with one
label (a scalar reward). Requests are scored in batches of ``--batch-size``, one
batch on the GPU at a time.

CONTRACT
  rm_server.py --model <dir> [--host 0.0.0.0] [--port 8000] [--batch-size 8]
      [--max-length 4096] [--dtype bfloat16|float16|float32]
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations
# at runtime, and `Request` is imported inside build_app, so a string annotation
# would not resolve and the request would be read as a query parameter (HTTP 422).
import argparse
import math
import sys
import threading
from typing import Any, Callable

Scorer = Callable[[list[list[dict[str, str]]]], list[float]]


class BadRequest(ValueError):
    """A request the server answers with HTTP 400."""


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


def make_scorer(
    model_dir: str, *, batch_size: int, max_length: int, dtype: str
) -> Scorer:
    """Load the reward model and return a function scoring a list of chats."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.truncation_side = "left"
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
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
    if model.config.pad_token_id is None:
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
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(device)
                logits = model(**enc).logits
                scores.extend(float(x) for x in logits[:, 0].float().cpu())
        return scores

    return score


def build_app(scorer: Scorer, model_dir: str):
    """The FastAPI app around ``scorer``."""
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

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Serve a reward model for GRPO.", allow_abbrev=False
    )
    p.add_argument("--model", required=True)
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
        build_app(scorer, args.model),
        host=args.host,
        port=args.port,
        log_level="warning",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0

"""#869: the trainer restores the default CUDA stream after vLLM switches it, and
refuses a non-finite optimizer step.

With use_vllm in server mode, trl's VLLMClient.init_communicator builds vLLM's
PyNcclCommunicator, whose first current_stream() per thread creates a dedicated CUDA
stream and switches the thread to it, and nothing switches back. DeepSpeed ZeRO-3 orders
its gradient bucket copy against default_stream(), so the copy races the backward, reads
unwritten bf16 memory, and the gradient comes out non-finite -- which AdamW turns into
NaN weights even at learning rate 0. The trainer now restores the default stream after
init, after the multi-server init, and after every weight sync, and _get_grad_norm raises
FloatingPointError on a non-finite norm before optimizer.step().

The trainer module imports torch, trl and transformers at module scope, none of which the
granite.build venv carries, so the unit tests below lift each function under test out of
the vendored source with ``ast`` and run it against stubs (the test_vendored_lmbda.py
pattern): the real code the image bakes in, without the heavy stack. The integration
tests at the end import the real trainer and need torch/trl, so they run in the GPU image
(``make test-in-image``) and are skipped here.
"""

import ast
import logging
import math
import os
import time
import types
from pathlib import Path

import pytest

_PKG = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "gb_steps_post_training"
    / "distillation"
)
_TRAINER = _PKG / "custom_gold_trainer.py"


def _tree() -> ast.Module:
    return ast.parse(_TRAINER.read_text(), filename=str(_TRAINER))


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _method(cls: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {cls.name}.{name} not found")


def _module_function(name: str) -> ast.FunctionDef:
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"module function {name} not found")


def _compile(node: ast.stmt, namespace: dict) -> dict:
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(_TRAINER), "exec"), namespace)  # noqa: S102
    return namespace


def _trainer_method(name: str, namespace: dict) -> types.FunctionType:
    return _compile(_method(_class(_tree(), "CustomGOLDTrainer"), name), namespace)[
        name
    ]


# ── The restore helper ─────────────────────────────────────────────────────────


class _Stream:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<stream {self.name}>"


class _FakeCuda:
    """torch.cuda as the helper sees it: a stateful current stream, recorded switches."""

    def __init__(self, current, default, available=True):
        self._current, self._default = current, default
        self._available = available
        self.set_stream_calls = []
        self.read_current = 0

    def is_available(self):
        return self._available

    def current_device(self):
        return 0

    def current_stream(self, device=None):
        self.read_current += 1
        return self._current

    def default_stream(self, device=None):
        return self._default

    def set_stream(self, stream):
        self.set_stream_calls.append(stream)
        self._current = stream


def _restore_fn(cuda, logged=None):
    """The real _restore_default_cuda_stream, lifted, against a fake torch.cuda."""
    namespace = {
        "torch": types.SimpleNamespace(cuda=cuda),
        "_LOGGER": logging.getLogger("test869.restore"),
        "_STREAM_RESTORE_LOGGED": logged if logged is not None else set(),
    }
    fn = _compile(_module_function("_restore_default_cuda_stream"), namespace)
    return fn["_restore_default_cuda_stream"]


def test_a_switched_stream_is_restored(caplog):
    vllm, default = _Stream("vllm"), _Stream("default")
    cuda = _FakeCuda(current=vllm, default=default)
    with caplog.at_level(logging.INFO, logger="test869.restore"):
        _restore_fn(cuda)("trainer init")
    assert cuda.set_stream_calls == [default]
    assert cuda._current is default
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    assert "trainer init" in record.getMessage()
    assert "restored the default CUDA stream" in record.getMessage()


def test_the_default_stream_is_left_alone(caplog):
    default = _Stream("default")
    cuda = _FakeCuda(current=default, default=default)
    with caplog.at_level(logging.INFO, logger="test869.restore"):
        _restore_fn(cuda)("trainer init")
    assert cuda.set_stream_calls == []
    assert cuda.read_current == 1  # it looked, found nothing to do
    assert caplog.records == []


def test_without_cuda_it_is_a_noop():
    cuda = _FakeCuda(
        current=_Stream("vllm"), default=_Stream("default"), available=False
    )
    _restore_fn(cuda)("trainer init")
    assert cuda.set_stream_calls == []
    assert cuda.read_current == 0  # never touched the streams at all


def test_each_site_logs_once_per_process(caplog):
    default = _Stream("default")
    cuda = _FakeCuda(current=_Stream("vllm"), default=default)
    fn = _restore_fn(cuda)
    with caplog.at_level(logging.INFO, logger="test869.restore"):
        fn("weight sync")
        cuda._current = _Stream("vllm")  # the next sync can re-leak it
        fn("weight sync")
        cuda._current = _Stream("vllm")
        fn("trainer init")
    assert len(cuda.set_stream_calls) == 3  # the restore itself always runs
    assert [r.getMessage() for r in caplog.records].count(
        "restored the default CUDA stream after weight sync (was <stream vllm>)"
    ) == 1
    assert len(caplog.records) == 2  # one per site, not one per call


# ── The call sites ─────────────────────────────────────────────────────────────


def test_init_restores_right_after_super_init():
    """The first thing __init__ does after GOLDTrainer's own init (which built trl's
    VLLMGeneration and called init_communicator) is put the default stream back."""
    body = _method(_class(_tree(), "CustomGOLDTrainer"), "__init__").body
    assert ast.unparse(body[0]) == "super().__init__(*args, **kwargs)"
    second = ast.unparse(body[1])
    assert "_restore_default_cuda_stream(" in second
    assert "trainer init" in second


def test_the_weight_sync_restores_after_sync_weights():
    events = []

    def restore(where):
        events.append(("restore", where))

    generation = types.SimpleNamespace(
        sync_weights=lambda: events.append(("sync",)),
        _weight_metadata=[("a", "bfloat16", [1])] * 3,
    )
    stub = types.SimpleNamespace(
        vllm_generation=generation,
        _timing_weight_sync=0.0,
        _timing_weight_sync_params=0,
    )
    namespace = {"time": time, "_restore_default_cuda_stream": restore}
    _trainer_method("_move_model_to_vllm", namespace)(stub)
    assert events == [("sync",), ("restore", "weight sync")]
    assert stub._timing_weight_sync_params == 3
    assert stub._timing_weight_sync >= 0.0


def test_the_multi_server_init_restores_after_every_client(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_HOSTS", "h0,h1,h2")
    monkeypatch.setenv("VLLM_SERVER_PORTS", "8000,8001,8002")
    monkeypatch.setenv("VLLM_NCCL_COORDINATOR_PORTS", "29500,29501,29502")
    events, made = [], []

    class FakeVLLMClient:
        def __init__(self, host, server_port, group_port, connection_timeout):
            self.host = host
            self.base_url = f"http://{host}:{server_port}"
            made.append(self)

        def init_communicator(self, device):
            events.append(("init", self.host, device))

    class FakeMultiVLLMClient:
        def __init__(self, clients):
            self.clients = clients

    first = types.SimpleNamespace(base_url="http://h0:8000/")
    stub = types.SimpleNamespace(
        use_vllm=True,
        vllm_mode="server",
        accelerator=types.SimpleNamespace(is_main_process=True, device="cuda:1"),
        args=types.SimpleNamespace(
            vllm_num_servers=3, vllm_server_timeout=7, vllm_group_port=29500
        ),
        vllm_client=first,
        vllm_generation=types.SimpleNamespace(vllm_client=None),
    )
    namespace = {
        "os": os,
        "VLLMClient": FakeVLLMClient,
        "MultiVLLMClient": FakeMultiVLLMClient,
        "_restore_default_cuda_stream": lambda where: events.append(("restore", where)),
    }
    _trainer_method("_init_multi_server_vllm_clients", namespace)(stub)
    assert [c.host for c in made] == ["h1", "h2"]
    assert events == [
        ("init", "h1", "cuda:1"),
        ("init", "h2", "cuda:1"),
        ("restore", "multi-server vllm init"),
    ]
    assert stub.vllm_client.clients == [first] + made
    assert stub.vllm_generation.vllm_client is stub.vllm_client


@pytest.mark.parametrize(
    "field, value",
    [
        ("use_vllm", False),
        ("vllm_mode", "colocate"),
        ("vllm_num_servers", 1),
    ],
    ids=["no-vllm", "colocate", "one-server"],
)
def test_the_multi_server_init_does_nothing_when_it_does_not_apply(field, value):
    """And in particular never restores a stream it did not switch."""
    called = []
    args = types.SimpleNamespace(
        vllm_num_servers=3, vllm_server_timeout=7, vllm_group_port=29500
    )
    stub = types.SimpleNamespace(
        use_vllm=True,
        vllm_mode="server",
        accelerator=types.SimpleNamespace(is_main_process=True, device="cuda:0"),
        args=args,
        vllm_client=types.SimpleNamespace(base_url="http://h0:8000/"),
        vllm_generation=types.SimpleNamespace(vllm_client=None),
    )
    setattr(stub if field != "vllm_num_servers" else args, field, value)
    namespace = {
        "os": os,
        "VLLMClient": None,  # would raise if built: nothing may be constructed
        "MultiVLLMClient": None,
        "_restore_default_cuda_stream": lambda where: called.append(where),
    }
    _trainer_method("_init_multi_server_vllm_clients", namespace)(stub)
    assert called == []
    assert stub.vllm_generation.vllm_client is None


def test_every_trainer_side_call_into_vllms_pyncml_is_followed_by_a_restore():
    """A tripwire: every init_communicator / update_named_params / sync_weights call in
    the trainer source sits in a method that either restores the default stream
    afterwards or is listed here with the reason it cannot leak the main thread."""
    # MultiVLLMClient.update_named_params streams on pool threads that die with the
    # executor (each pinned to its own torch.cuda.Stream first), so the main thread's
    # stream is untouched; MultiVLLMClient.init_communicator is interface completeness,
    # the trainer inits each client itself in _init_multi_server_vllm_clients.
    exempt = {
        ("MultiVLLMClient", "init_communicator"),
        ("MultiVLLMClient", "update_named_params"),
    }
    tree = _tree()
    restored = {"_init_multi_server_vllm_clients", "_move_model_to_vllm"}
    found = set()
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for fn in (n for n in cls.body if isinstance(n, ast.FunctionDef)):
            calls = {
                n.func.attr
                for n in ast.walk(fn)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr
                in ("init_communicator", "update_named_params", "sync_weights")
            }
            if not calls:
                continue
            if (cls.name, fn.name) in exempt:
                found.add((cls.name, fn.name))
                continue
            assert fn.name in restored, (cls.name, fn.name, calls)
            assert (
                len(
                    [
                        n
                        for n in ast.walk(fn)
                        if isinstance(n, ast.Call)
                        and ast.unparse(n.func) == "_restore_default_cuda_stream"
                    ]
                )
                == 1
            ), (cls.name, fn.name)
            found.add((cls.name, fn.name))
    assert ("MultiVLLMClient", "init_communicator") in found
    assert ("CustomGOLDTrainer", "_init_multi_server_vllm_clients") in found
    assert ("CustomGOLDTrainer", "_move_model_to_vllm") in found


# ── The guard ──────────────────────────────────────────────────────────────────


def _as_float_or_none():
    return _compile(_module_function("_as_float_or_none"), {})["_as_float_or_none"]


@pytest.mark.parametrize(
    "value, expected",
    [
        (6.34, 6.34),
        (float("inf"), float("inf")),
        (float("nan"), float("nan")),
        (0, 0.0),
        (None, None),
        ("not a number", None),
        (object(), None),
    ],
    ids=["float", "inf", "nan", "int", "none", "string", "object"],
)
def test_as_float_or_none(value, expected):
    got = _as_float_or_none()(value)
    if expected is None:
        assert got is None
    elif isinstance(expected, float) and math.isnan(expected):
        assert got is not None and math.isnan(got)
    else:
        assert got == expected


def _guard(super_value):
    """The real _get_grad_norm, lifted, with super()'s answer fixed to ``super_value``.

    ``super`` is shadowed in the exec namespace, which is why a lifted zero-arg super()
    works at all; ``_as_float_or_none`` and ``math`` are the real ones, as in production.
    """
    seen = {}

    class _Super:
        def _get_grad_norm(self, model, grad_norm=None):
            seen["model"], seen["grad_norm"] = model, grad_norm
            return super_value

    namespace = {
        "super": _Super,
        "_as_float_or_none": _as_float_or_none(),
        "math": math,
    }
    return _trainer_method("_get_grad_norm", namespace), seen


class _TensorLike:
    """What DeepSpeed's .item() would hand over if the norm were still a tensor."""

    def __float__(self):
        return float("inf")


@pytest.mark.parametrize("bad", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_nonfinite_norm_raises_with_the_step_and_the_reason(bad):
    fn, seen = _guard(bad)
    stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=0))
    with pytest.raises(FloatingPointError, match="step 1") as err:
        fn(stub, "THE-MODEL", grad_norm=None)
    assert "gradient norm" in str(err.value)
    assert "learning rate 0" in str(err.value)
    # HF's own method ran first, unchanged, with exactly what HF passed in.
    assert seen == {"model": "THE-MODEL", "grad_norm": None}


def test_a_resumed_run_names_the_step_it_was_on():
    fn, _ = _guard(float("inf"))
    stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=41))
    with pytest.raises(FloatingPointError, match="step 42"):
        fn(stub, None, grad_norm=None)


def test_a_trainer_without_a_step_number_says_unknown():
    fn, _ = _guard(float("nan"))
    with pytest.raises(FloatingPointError, match="step unknown"):
        fn(types.SimpleNamespace(), None, grad_norm=None)


def test_a_finite_norm_passes_through_untouched():
    fn, _ = _guard(6.34)
    stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=0))
    assert fn(stub, None, grad_norm=6.34) == 6.34


def test_a_none_norm_passes_through():
    """None is what get_global_grad_norm returns when DeepSpeed's own clipping is off:
    a value the guard cannot judge is let through, never rejected."""
    fn, _ = _guard(None)
    stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=0))
    assert fn(stub, None, grad_norm=None) is None


def test_a_tensor_valued_norm_is_judged_by_its_float():
    fn, _ = _guard(_TensorLike())
    stub = types.SimpleNamespace(state=types.SimpleNamespace(global_step=0))
    with pytest.raises(FloatingPointError, match="step 1"):
        fn(stub, None, grad_norm=None)


# ── Integration: the real trainer (torch/trl; the GPU image's make test-in-image) ─


def _gated_stack():
    """The real trainer module and the CPU scaffolding, behind the stack's gates so this
    module's source-lifted tests above still run where torch is absent."""
    pytest.importorskip("torch")
    pytest.importorskip("trl")
    pytest.importorskip("datasets")
    import test_uld_guard_wiring as wiring
    from gb_steps_post_training.distillation import custom_gold_trainer as cgt

    return wiring, cgt


def test_a_real_trainer_calls_the_restore_at_init(tmp_path, monkeypatch):
    wiring, cgt = _gated_stack()
    calls = []
    monkeypatch.setattr(
        cgt, "_restore_default_cuda_stream", lambda where: calls.append(where)
    )
    wiring._trainer(tmp_path, max_steps=1)
    assert calls == ["trainer init"]


def test_a_real_trainer_calls_the_restore_after_a_weight_sync(tmp_path, monkeypatch):
    wiring, cgt = _gated_stack()
    trainer = wiring._trainer(tmp_path, max_steps=1)
    calls = []
    monkeypatch.setattr(
        cgt, "_restore_default_cuda_stream", lambda where: calls.append(where)
    )
    trainer.vllm_generation = types.SimpleNamespace(
        sync_weights=lambda: None,
        _weight_metadata=[("w", "bfloat16", [2])] * 2,
    )
    trainer._move_model_to_vllm()
    assert calls == ["weight sync"]
    assert trainer._timing_weight_sync_params == 2


def test_a_poisoned_gradient_fails_the_run_before_the_optimizer_step(tmp_path):
    """The wiring end to end: every gradient is made infinite during backward, so the
    norm HF computes after clipping is infinite, and the run must stop at step 1 with
    the weights unstepped (global_step still 0) rather than train on NaN weights."""
    torch = pytest.importorskip("torch")
    wiring, _ = _gated_stack()
    trainer = wiring._trainer(tmp_path, max_steps=1)
    for p in trainer.model.parameters():
        p.register_hook(lambda grad: grad * float("inf"))
    with pytest.raises(FloatingPointError, match="step 1"):
        trainer.train()
    assert trainer.state.global_step == 0
    for p in trainer.model.parameters():
        assert torch.isfinite(p.detach()).all()


def test_a_clean_run_still_trains_with_the_guard(tmp_path):
    wiring, _ = _gated_stack()
    trainer = wiring._trainer(tmp_path, max_steps=1)
    trainer.train()
    (line,) = [h for h in trainer.state.log_history if "grad_norm" in h]
    assert math.isfinite(line["grad_norm"])


def test_installed_transformers_places_the_guard_before_the_step():
    """The no-hang argument, against the installed transformers (5.20.2 in the GPU
    image): Trainer._run_epoch calls _get_grad_norm after clipping and before
    optimizer.step(), so a raise stops every rank before the ZeRO collectives. A
    transformers that moves the call is a transformers this guard must be re-checked
    against."""
    pytest.importorskip("transformers")
    import inspect

    from transformers import Trainer

    src = inspect.getsource(Trainer._run_epoch)
    clip = src.index("self._clip_grad_norm(model)")
    norm = src.index("self._get_grad_norm(model, grad_norm=grad_norm)")
    step = src.index("self.optimizer.step()")
    assert clip < norm < step

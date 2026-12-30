import logging
import os
import threading
import weakref
from collections.abc import Callable
from typing import Any, Literal, Protocol, cast

import torch

__all__ = [
    "GraphCallable",
    "Resettable",
    "capture_lock",
    "cudagraphify",
    "parameterized_cudagraph",
    "reset_all_cudagraphs",
    "set_thread_device_affinity",
]

logger = logging.getLogger(__name__)

_tls = threading.local()
_registry: weakref.WeakSet[Any] = weakref.WeakSet()
capture_lock = threading.Lock()
_recapture_happened = False

# Capture streams shared per pool/device so the caching allocator reuses blocks.
_pool_streams: dict[Any, dict[torch.device | None, torch.cuda.Stream]] = {}
_sized_pools: set[Any] = set()


def set_thread_device_affinity(device: torch.device | None) -> None:
    assert not getattr(_tls, "active", False), (
        "Cannot set device affinity while cudagraph is active"
    )
    _tls.device = device


def reset_all_cudagraphs() -> None:
    assert not getattr(_tls, "active", False), (
        "Cannot reset cudagraphs while one is active"
    )
    for func in list(_registry):
        func.reset()


def _graphs_enabled() -> bool:
    return (
        os.environ.get("CUDAGRAPH_DISABLE", "0") != "1"
        and not getattr(_tls, "active", False)
        and getattr(_tls, "device", None) is not None
    )


def _merge_arg(captured: Any, incoming: Any, name: str, label: str = "") -> bool:
    if isinstance(captured, torch.Tensor) and isinstance(incoming, torch.Tensor):
        if captured.shape != incoming.shape:
            return True
        if captured.device != incoming.device:
            logger.warning(
                f"[CUDAGRAPH] {name}: Copying tensor{label} from {incoming.device} to {captured.device}."
            )
        captured.copy_(incoming)
        return False
    if isinstance(captured, (int, float, bool, str)) and isinstance(
        incoming, (int, float, bool, str)
    ):
        return captured != incoming
    return captured is not incoming


def _is_valid_output(output: Any) -> bool:
    return (
        output is None
        or isinstance(output, torch.Tensor)
        or (
            isinstance(output, tuple)
            and all(isinstance(t, torch.Tensor) for t in output)
        )
    )


class _GraphState:
    __slots__ = (
        "captured_args",
        "captured_kwargs",
        "device",
        "graph",
        "output",
        "state",
        "stream",
    )

    def __init__(self, device: torch.device | None) -> None:
        self.reset(device)

    def reset(self, device: torch.device | None) -> None:
        self.state: Literal["warmup", "capture", "replay"] = "warmup"
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: Any = None
        self.captured_args: list[Any] = []
        self.captured_kwargs: dict[str, Any] = {}
        self.device: torch.device | None = device
        self.stream: torch.cuda.Stream | None = None


class Resettable[**P, R](Protocol):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

    reset: Callable[[], None]


class GraphCallable[**P, R](Resettable[P, R], Protocol):
    record: Callable[P, None]
    skip_warmup: Callable[[], None]
    share: Callable[[Any], None]
    next_step: Callable[[], Literal["warmup", "capture", "replay"]]
    pool: Callable[[], tuple[int, int] | None]
    get_captured_buffers: Callable[[], tuple[list[Any], dict[str, Any]]]


def cudagraphify[**P, R](
    fn: Callable[P, R],
    pool: Any = None,
    shared_buffers: tuple[list[Any], dict[str, Any]] | None = None,
    streams: dict[torch.device | None, torch.cuda.Stream] | None = None,
) -> GraphCallable[P, R]:
    name = getattr(fn, "__name__", type(fn).__name__)
    thread_local = threading.local()

    def get_state() -> _GraphState:
        st = getattr(thread_local, "state", None)
        if st is None:
            st = thread_local.state = _GraphState(getattr(_tls, "device", None))
        return st

    def merge(tl: _GraphState, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        if (
            getattr(_tls, "device", None) != tl.device
            or len(args) != len(tl.captured_args)
            or kwargs.keys() != tl.captured_kwargs.keys()
        ):
            return True
        if any(_merge_arg(a, b, name) for a, b in zip(tl.captured_args, args)):
            return True
        return any(
            _merge_arg(v, kwargs[k], name, f" '{k}'")
            for k, v in tl.captured_kwargs.items()
        )

    def reset(warn: bool = False) -> None:
        global _recapture_happened
        if warn:
            _recapture_happened = True
            logger.warning(
                f"[CUDAGRAPH] {name}: Recapture triggered - arguments changed between calls."
            )
        get_state().reset(getattr(_tls, "device", None))

    def use_stream(tl: _GraphState) -> None:
        torch.cuda.default_stream(tl.device).synchronize()
        tl.device = getattr(_tls, "device", None)
        if streams is None:
            tl.stream = torch.cuda.Stream(device=tl.device)
        else:
            if tl.device not in streams:
                streams[tl.device] = torch.cuda.Stream(device=tl.device)
            tl.stream = streams[tl.device]

    def warmup(tl: _GraphState, args: tuple[Any, ...], kwargs: dict[str, Any]) -> R:
        use_stream(tl)
        assert tl.stream is not None
        with torch.cuda.stream(tl.stream):
            output = fn(*args, **kwargs)
        tl.stream.synchronize()
        tl.state = "capture"
        return output

    def capture(
        tl: _GraphState,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        replay: bool = True,
    ) -> R:
        if not capture_lock.acquire(blocking=not replay):
            return fn(*args, **kwargs)
        try:
            if shared_buffers is not None:
                sb_args, sb_kwargs = shared_buffers
                tl.captured_args = [
                    sb.copy_(a) if isinstance(a, torch.Tensor) else a
                    for sb, a in zip(sb_args, args)
                ]
                tl.captured_kwargs = {
                    k: sb_kwargs[k].copy_(v) if isinstance(v, torch.Tensor) else v
                    for k, v in kwargs.items()
                }
            else:
                tl.captured_args = [
                    a.clone() if isinstance(a, torch.Tensor) else a for a in args
                ]
                tl.captured_kwargs = {
                    k: v.clone() if isinstance(v, torch.Tensor) else v
                    for k, v in kwargs.items()
                }
            tl.graph = torch.cuda.CUDAGraph()
            assert tl.stream is not None
            # cuBLAS cannot initialize its handle during graph capture.
            with torch.cuda.stream(tl.stream):
                torch.cuda.current_blas_handle()
            with torch.cuda.graph(
                tl.graph, stream=tl.stream, capture_error_mode="thread_local", pool=pool
            ):
                tl.output = fn(*tl.captured_args, **tl.captured_kwargs)
            assert _is_valid_output(tl.output), (
                f"[CUDAGRAPH] Unsupported output type {type(tl.output)} for cudagraph replay"
            )
        except Exception:
            reset()
            raise
        finally:
            capture_lock.release()
        tl.state = "replay"
        if replay:
            with torch.cuda.stream(tl.stream):
                tl.graph.replay()
            tl.stream.synchronize()
        return tl.output

    def replay(tl: _GraphState, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        if merge(tl, args, kwargs):
            reset(warn=True)
            return False
        assert tl.graph is not None and tl.device is not None
        if tl.device.index == torch.cuda.current_device():
            tl.graph.replay()
        else:
            with torch.cuda.stream(torch.cuda.current_stream(tl.device)):
                tl.graph.replay()
        return True

    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        if not _graphs_enabled():
            return fn(*args, **kwargs)
        _tls.active = True
        try:
            tl = get_state()
            if tl.state == "replay" and replay(tl, args, kwargs):
                return tl.output
            if tl.state == "capture":
                return capture(tl, args, kwargs)
            return warmup(tl, args, kwargs)
        finally:
            _tls.active = False

    def record(*args: P.args, **kwargs: P.kwargs) -> None:
        _tls.active = True
        try:
            tl = get_state()
            assert tl.state != "replay", f"{name} already has a graph"
            if tl.state == "warmup":
                use_stream(tl)
            capture(tl, args, kwargs, replay=False)
        finally:
            _tls.active = False

    def skip_warmup() -> None:
        tl = get_state()
        assert tl.state == "warmup", f"{name} already has a graph"
        use_stream(tl)
        tl.state = "capture"

    def share(buffers: tuple[list[Any], dict[str, Any]]) -> None:
        nonlocal shared_buffers
        shared_buffers = buffers

    graph_call = cast(GraphCallable[P, R], call)
    graph_call.reset = reset
    graph_call.record = record
    graph_call.skip_warmup = skip_warmup
    graph_call.share = share
    graph_call.next_step = lambda: get_state().state
    graph_call.pool = lambda: g.pool() if (g := get_state().graph) else None
    graph_call.get_captured_buffers = lambda: (
        (tl := get_state()).captured_args,
        tl.captured_kwargs,
    )

    _registry.add(call)
    return graph_call


def parameterized_cudagraph(
    params: dict[str, int], pool: torch.cuda.MemPool | None = None
):
    if pool is None:
        pool = torch.cuda.MemPool()
    streams = _pool_streams.setdefault(pool.id, {})
    largest = tuple(params.values())

    def decorator[**P, R](fn: Callable[P, R]) -> Resettable[P, R]:
        graphs: dict[tuple[int, ...], GraphCallable[..., R]] = {}
        shared_buffers: tuple[list[Any], dict[str, Any]] | None = None
        warmed = False

        def graph_for(key: tuple[int, ...]) -> GraphCallable[..., R]:
            if key not in graphs:
                graphs[key] = cudagraphify(
                    fn, pool=pool.id, shared_buffers=shared_buffers, streams=streams
                )
            return graphs[key]

        def share(graph: GraphCallable[..., R]) -> None:
            nonlocal shared_buffers
            if shared_buffers is None and graph.pool() is not None:
                shared_buffers = graph.get_captured_buffers()

        def wrapper(*args: Any, **kwargs: Any) -> R:
            nonlocal warmed
            for name, most in params.items():
                if kwargs[name] > most:
                    raise ValueError(f"{name}={kwargs[name]} is over {most}")
            key = tuple(kwargs[name] for name in params)
            graph = graph_for(key)
            if _graphs_enabled():
                if graph.next_step() == "warmup":
                    if warmed:
                        graph.skip_warmup()
                    warmed = True
                if graph.next_step() == "capture":
                    if pool.id not in _sized_pools:
                        _sized_pools.add(pool.id)
                        if key != largest:
                            graph_for(largest).record(*args, **{**kwargs, **params})
                            share(graphs[largest])
                    if shared_buffers is not None:
                        graph.share(shared_buffers)
            result = graph(*args, **kwargs)
            share(graph)
            return result

        def reset() -> None:
            nonlocal shared_buffers, warmed
            for graph_fn in graphs.values():
                graph_fn.reset()
            graphs.clear()
            shared_buffers = None
            warmed = False
            _sized_pools.discard(pool.id)

        wrapped = cast(Resettable[P, R], wrapper)
        wrapped.reset = reset
        _registry.add(wrapper)
        return wrapped

    return decorator

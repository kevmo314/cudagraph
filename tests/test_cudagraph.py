import gc
import os
import random
import threading
import time
import traceback
from collections.abc import Callable
from typing import TypedDict, cast
from unittest.mock import patch

import pytest
import torch
from torch import nn

import cudagraph
from cudagraph import (
    _is_valid_output,
    _merge_arg,
    capture_lock,
    cudagraphify,
    parameterized_cudagraph,
    reset_all_cudagraphs,
    set_thread_device_affinity,
)
from cudagraph.testing import assert_no_recapture, assert_recapture, pool_bytes

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


class TestCoreCPU:
    def test_eager_without_device_affinity(self):
        calls = 0

        @cudagraphify
        def fn(x):
            nonlocal calls
            calls += 1
            return x + 1

        out = fn(torch.tensor([1, 2, 3]))
        assert torch.equal(out, torch.tensor([2, 3, 4]))
        assert calls == 1
        assert fn.next_step() == "warmup"

    def test_disable_env_var(self):
        @cudagraphify
        def fn(x):
            return x * 2

        with patch.dict(os.environ, {"CUDAGRAPH_DISABLE": "1"}):
            set_thread_device_affinity(torch.device("cuda"))
            assert torch.equal(fn(torch.tensor([1, 2])), torch.tensor([2, 4]))
            assert fn.next_step() == "warmup"

    def test_recapture_assertions(self):
        assert_no_recapture()
        cudagraph._recapture_happened = True
        assert_recapture()
        assert_no_recapture()

        cudagraph._recapture_happened = True
        with pytest.raises(AssertionError, match="Unexpected graph recapture"):
            assert_no_recapture()

        with pytest.raises(AssertionError, match="Expected a graph recapture"):
            assert_recapture()

    def test_merge_arg(self):
        dst = torch.tensor([1, 2])
        assert not _merge_arg(dst, torch.tensor([3, 4]), "fn")
        assert torch.equal(dst, torch.tensor([3, 4]))
        assert _merge_arg(dst, torch.tensor([1, 2, 3]), "fn")

        assert not _merge_arg(163840, 163840, "fn")
        assert _merge_arg(163840, 163841, "fn")
        assert not _merge_arg("abc", "abc", "fn")
        assert _merge_arg("abc", "def", "fn")

        obj = object()
        assert not _merge_arg(obj, obj, "fn")
        assert _merge_arg(obj, object(), "fn")

    def test_is_valid_output(self):
        t = torch.tensor([1])
        assert _is_valid_output(None)
        assert _is_valid_output(t)
        assert _is_valid_output((t, t))
        assert not _is_valid_output(42)
        assert not _is_valid_output((t, 42))

    def test_reset_all_cudagraphs(self):
        fn = cudagraphify(lambda x: x + 1)
        fn(torch.tensor([1]))
        reset_all_cudagraphs()
        assert fn.next_step() == "warmup"

    def test_state_machine_and_parameterized_with_fake_cuda(self, monkeypatch):
        from contextlib import nullcontext

        class FakeStream:
            def __init__(self, device=None):
                self.device = device
                self.syncs = 0

            def synchronize(self):
                self.syncs += 1

        class FakeGraph:
            def __init__(self):
                self.replays = 0
                self.pool_id = (0, 1)

            def replay(self):
                self.replays += 1

            def pool(self):
                return self.pool_id

        class FakeMemPool:
            def __init__(self):
                self.id = (0, 42)

        monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
        monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
        monkeypatch.setattr(torch.cuda, "MemPool", FakeMemPool)
        monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
        monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(torch.cuda, "default_stream", lambda d=None: FakeStream(d))
        monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: FakeStream(d))
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "current_blas_handle", lambda: 0)

        set_thread_device_affinity(torch.device("cuda:0"))

        calls = 0

        @cudagraphify
        def add_one(x):
            nonlocal calls
            calls += 1
            return x + 1

        # warmup -> capture -> replay
        assert torch.equal(add_one(torch.tensor([1, 2])), torch.tensor([2, 3]))
        assert add_one.next_step() == "capture"
        with capture_lock:
            # Contended capture runs eagerly and remains in capture state.
            assert torch.equal(add_one(torch.tensor([3, 4])), torch.tensor([4, 5]))
            assert add_one.next_step() == "capture"
        assert torch.equal(add_one(torch.tensor([5, 6])), torch.tensor([6, 7]))
        assert add_one.next_step() == "replay"
        assert calls == 3

        # Replay with same shape does not call fn again.
        add_one(torch.tensor([7, 8]))
        assert calls == 3
        assert_no_recapture()

        # Shape change triggers recapture.
        add_one(torch.tensor([1, 2, 3]))
        assert_recapture()
        assert add_one.next_step() == "capture"

        # Parameterized graph: sizes pool on first capture, skips warmup for later buckets.
        traced = []

        @parameterized_cudagraph(params={"n": 64})
        def param_fn(x, n):
            traced.append(n)
            return x[:n]

        x = torch.arange(64)
        param_fn(x, n=8)  # warmup
        param_fn(x, n=8)  # records largest (64), then captures 8
        assert traced == [8, 64, 8]
        param_fn(x, n=16)  # skips warmup, captures directly
        assert traced == [8, 64, 8, 16]
        param_fn(x, n=16)  # replays
        assert traced == [8, 64, 8, 16]

        with pytest.raises(ValueError, match="over 64"):
            param_fn(x, n=65)

        param_fn.reset()
        param_fn(x, n=32)  # eager again after reset
        assert traced == [8, 64, 8, 16, 32]


@requires_cuda
class TestCudagraphify:
    def test_cudagraph_disable_environment_variable(self):
        decorated_fn = cudagraphify(lambda x: x + 1)
        with patch.dict(os.environ, {"CUDAGRAPH_DISABLE": "1"}):
            result = decorated_fn(torch.tensor([1, 2, 3]).cuda())
            assert torch.equal(result, torch.tensor([2, 3, 4]).cuda())

    def test_cudagraph_enable_by_default(self):
        decorated_fn = cudagraphify(lambda x: x * 2)
        with patch.dict(os.environ, {"CUDAGRAPH_DISABLE": "0"}):
            result = decorated_fn(torch.tensor([1, 2, 3]).cuda())
            assert torch.equal(result, torch.tensor([2, 4, 6]).cuda())

    def test_reset_functionality(self):
        decorated_fn = cudagraphify(lambda x: x + 1)
        decorated_fn(torch.tensor([1, 2, 3]).cuda())
        decorated_fn.reset()
        result = decorated_fn(torch.tensor([4, 5, 6]).cuda())
        assert torch.equal(result, torch.tensor([5, 6, 7]).cuda())

    def test_tensor_shape_change_triggers_recapture(self):
        decorated_fn = cudagraphify(lambda x: x.sum())
        assert decorated_fn(torch.tensor([1.0, 2.0, 3.0]).cuda()).item() == 6.0
        assert decorated_fn(torch.tensor([1.0, 2.0]).cuda()).item() == 3.0
        assert decorated_fn(torch.tensor([4.0, 5.0]).cuda()).item() == 9.0

    def test_tuple_return_values(self):
        decorated_fn = cudagraphify(lambda x: (x + 1, x * 2))
        set_thread_device_affinity(torch.device("cuda"))

        for inp, exp_a, exp_b in [
            ([1.0, 2.0], [2.0, 3.0], [2.0, 4.0]),
            ([5.0, 6.0], [6.0, 7.0], [10.0, 12.0]),
            ([7.0, 8.0], [8.0, 9.0], [14.0, 16.0]),
        ]:
            result = decorated_fn(torch.tensor(inp, device="cuda"))
            assert isinstance(result, tuple) and len(result) == 2
            assert torch.equal(result[0], torch.tensor(exp_a, device="cuda"))
            assert torch.equal(result[1], torch.tensor(exp_b, device="cuda"))

    def test_non_tensor_arguments(self):
        decorated_fn = cudagraphify(lambda x, y, z=10: x + y + z)
        result = decorated_fn(
            torch.tensor([1, 2]).cuda(), torch.tensor([3, 4]).cuda(), z=5
        )
        assert torch.equal(result, torch.tensor([9, 11]).cuda())

    def test_kwargs_handling(self):
        decorated_fn = cudagraphify(
            lambda x, multiplier=2, offset=0: x * multiplier + offset
        )
        result = decorated_fn(torch.tensor([1, 2, 3]).cuda(), multiplier=3, offset=1)
        assert torch.equal(result, torch.tensor([4, 7, 10]).cuda())

    def test_missing_arguments_triggers_recapture(self):
        decorated_fn = cudagraphify(lambda x, y=None: x * 2 if y is None else x + y)
        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda(), torch.tensor([3, 4]).cuda()),
            torch.tensor([4, 6]).cuda(),
        )
        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda()), torch.tensor([2, 4]).cuda()
        )
        assert torch.equal(
            decorated_fn(torch.tensor([3, 4]).cuda()), torch.tensor([6, 8]).cuda()
        )

    def test_argument_identity_change_triggers_recapture(self):
        decorated_fn = cudagraphify(lambda x, scalar_val: x * scalar_val)
        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda(), 3), torch.tensor([3, 6]).cuda()
        )
        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda(), 4), torch.tensor([4, 8]).cuda()
        )
        assert torch.equal(
            decorated_fn(torch.tensor([2, 3]).cuda(), 4), torch.tensor([8, 12]).cuda()
        )

    def test_primitive_type_no_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        decorated_fn = cudagraphify(lambda x, int_val: x + int_val)
        for vals, expected in [
            ([1, 2], [6, 7]),
            ([1, 2], [6, 7]),
            ([2, 3], [7, 8]),
            ([3, 4], [8, 9]),
        ]:
            assert torch.equal(
                decorated_fn(torch.tensor(vals).cuda(), 5),
                torch.tensor(expected).cuda(),
            )

    def test_large_int_no_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        decorated_fn = cudagraphify(lambda x, seq_len: x + seq_len)
        large_int = 163840

        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda(), large_int),
            torch.tensor([163841, 163842]).cuda(),
        )
        assert torch.equal(
            decorated_fn(torch.tensor([1, 2]).cuda(), 163840),
            torch.tensor([163841, 163842]).cuda(),
        )
        for _ in range(5):
            assert torch.equal(
                decorated_fn(torch.tensor([3, 4]).cuda(), 163840),
                torch.tensor([163843, 163844]).cuda(),
            )

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_unsupported_return_type(self):
        decorated_fn = cudagraphify(lambda x: x.shape[0])
        set_thread_device_affinity(torch.device("cuda"))

        assert decorated_fn(torch.tensor([1, 2]).cuda()) == 2
        with pytest.raises(AssertionError, match="Unsupported output type"):
            decorated_fn(torch.tensor([3, 4]).cuda())

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_tuple_with_non_tensor_element(self):
        decorated_fn = cudagraphify(lambda x: (x + 1, x.shape[0]))
        set_thread_device_affinity(torch.device("cuda"))

        first_result = decorated_fn(torch.tensor([1, 2]).cuda())
        assert isinstance(first_result, tuple) and first_result[1] == 2
        with pytest.raises(AssertionError, match="Unsupported output type"):
            decorated_fn(torch.tensor([3, 4]).cuda())

    def test_function_with_no_return_value(self):
        class SideEffectModule(nn.Module):
            storage: torch.Tensor
            count: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("storage", torch.tensor([0.0]).cuda())
                self.register_buffer("count", torch.tensor([0]).cuda())

            def forward(self, x):
                self.storage += x.sum()
                self.count.add_(1)

        module = SideEffectModule()
        decorated_fn = cudagraphify(module.forward)
        set_thread_device_affinity(torch.device("cuda"))

        for i, (vals, expected_storage) in enumerate(
            [([1, 2, 3], 6.0), ([4, 5, 6], 21.0), ([7, 8, 9], 45.0)], start=1
        ):
            assert decorated_fn(torch.tensor(vals).cuda()) is None
            assert module.count.item() == i
            assert module.storage.item() == pytest.approx(expected_storage)

    def test_tensor_copying_in_merge(self):
        decorated_fn = cudagraphify(lambda x: x + 1)
        original = torch.tensor([1, 2, 3]).cuda()
        result = decorated_fn(original)
        assert torch.equal(original, torch.tensor([1, 2, 3]).cuda())
        assert torch.equal(result, torch.tensor([2, 3, 4]).cuda())

    def test_state_machine_progression(self):
        class CountingModule(nn.Module):
            call_count: torch.Tensor

            def __init__(self):
                super().__init__()
                self.register_buffer("call_count", torch.tensor([0]).cuda())

            def forward(self, x):
                self.call_count += 1
                return x * self.call_count

        module = CountingModule()
        decorated_fn = cudagraphify(module.forward)
        set_thread_device_affinity(torch.device("cuda"))

        tensor = torch.tensor([1, 2]).cuda()
        r1 = decorated_fn(tensor).clone()
        r2 = decorated_fn(tensor).clone()
        r3 = decorated_fn(tensor).clone()
        assert torch.equal(r1, torch.tensor([1, 2]).cuda())
        assert torch.equal(r2, torch.tensor([2, 4]).cuda())
        assert torch.equal(r3, torch.tensor([3, 6]).cuda())

    def test_cuda_graph_integration(self):
        decorated_fn = cudagraphify(lambda x: x.pow(2).sum())
        result = decorated_fn(torch.tensor([1.0, 2.0, 3.0]).cuda())
        assert torch.allclose(result, torch.tensor(14.0).cuda())

    def test_large_number_of_arguments(self):
        decorated_fn = cudagraphify(lambda a, b, c, d, e, f=10: a + b + c + d + e + f)
        args = [torch.tensor([i]).cuda() for i in range(1, 6)]
        assert torch.equal(decorated_fn(*args, f=5), torch.tensor([20]).cuda())

    def test_nested_tensor_operations(self):
        decorated_fn = cudagraphify(
            lambda x, y: x.matmul(y.transpose(-1, -2)).relu().sum()
        )
        result = decorated_fn(torch.randn(2, 3).cuda(), torch.randn(4, 3).cuda())
        assert result.numel() == 1

    def test_error_handling_in_merge(self):
        decorated_fn = cudagraphify(lambda x: x + 1)
        decorated_fn(torch.tensor([1, 2, 3]).cuda())
        with pytest.raises(TypeError):
            cast(Callable[[], object], decorated_fn)()

    def test_mixed_tensor_non_tensor_kwargs(self):
        def mixed_kwargs_fn(x, tensor_kwarg=None, scalar_kwarg=1):
            if tensor_kwarg is not None:
                return x + tensor_kwarg + scalar_kwarg
            return x + scalar_kwarg

        decorated_fn = cudagraphify(mixed_kwargs_fn)
        result = decorated_fn(
            torch.tensor([1, 2]).cuda(),
            tensor_kwarg=torch.tensor([3, 4]).cuda(),
            scalar_kwarg=5,
        )
        assert torch.equal(result, torch.tensor([9, 11]).cuda())

    def test_multi_threaded_execution(self):
        decorated_fn = cudagraphify(lambda x: x * 2 + 1)
        results = {}
        errors = {}

        def worker(tid, n):
            try:
                out = []
                for i in range(n):
                    v = tid * 10 + i
                    out.append(decorated_fn(torch.tensor([v, v + 1]).cuda()).clone())
                results[tid] = out
            except (AssertionError, RuntimeError, TypeError, ValueError) as e:
                errors[tid] = str(e)

        threads = [threading.Thread(target=worker, args=(i, 5)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        for tid in range(4):
            for i, res in enumerate(results[tid]):
                v = tid * 10 + i
                assert torch.equal(
                    res, torch.tensor([v * 2 + 1, (v + 1) * 2 + 1]).cuda()
                )

    def test_multi_threaded_reset(self):
        decorated_fn = cudagraphify(lambda x: x + 100)
        results = {}
        errors = {}
        b1, b2, b3 = (threading.Barrier(3) for _ in range(3))

        def worker(tid):
            try:
                b1.wait()
                r1 = decorated_fn(torch.tensor([float(tid)]).cuda()).clone()
                r2 = decorated_fn(torch.tensor([float(tid)]).cuda()).clone()
                r3 = decorated_fn(torch.tensor([float(tid)]).cuda()).clone()
                b2.wait()
                if tid == 0:
                    decorated_fn.reset()
                b3.wait()
                r4 = decorated_fn(torch.tensor([float(tid + 10)]).cuda()).clone()
                results[tid] = [r1.item(), r2.item(), r3.item(), r4.item()]
            except (AssertionError, RuntimeError, TypeError, ValueError) as e:
                errors[tid] = str(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        for tid in range(3):
            assert results[tid] == [tid + 100, tid + 100, tid + 100, tid + 110]

    def test_multi_threaded_shape_change(self):
        decorated_fn = cudagraphify(lambda x: x.sum())
        results = {}
        errors = {}

        def worker(tid, sizes):
            try:
                results[tid] = [
                    (s, decorated_fn(torch.ones(s).cuda() * tid).item()) for s in sizes
                ]
            except (AssertionError, RuntimeError, TypeError, ValueError) as e:
                errors[tid] = str(e)

        threads = [
            threading.Thread(target=worker, args=(0, [3, 3, 3, 3])),
            threading.Thread(target=worker, args=(1, [5, 5, 5, 5])),
            threading.Thread(target=worker, args=(2, [2, 4, 2, 4])),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        for tid in range(3):
            for size, res in results[tid]:
                assert res == tid * size

    def test_multi_threaded_concurrent_replay(self):
        thread_times = {}
        call_lock = threading.Lock()
        ready_barrier = threading.Barrier(3)

        class Timing(TypedDict):
            start: float | None
            end: float

        shared_timing: Timing = {"start": None, "end": 0.0}
        decorated_fn = cudagraphify(lambda x: x * 2)

        def worker(tid):
            try:
                for _ in range(3):
                    decorated_fn(torch.tensor([1.0, 2.0]).cuda())
                ready_barrier.wait()

                with call_lock:
                    if shared_timing["start"] is None:
                        shared_timing["start"] = time.perf_counter()

                start = time.perf_counter()
                result = None
                for _ in range(100):
                    result = decorated_fn(torch.tensor([1.0, 2.0]).cuda())
                end = time.perf_counter()

                with call_lock:
                    thread_times[tid] = end - start
                    shared_timing["end"] = max(shared_timing["end"], end)

                assert result is not None
                assert torch.equal(result, torch.tensor([2.0, 4.0]).cuda())
            except (AssertionError, RuntimeError, TypeError, ValueError) as e:
                with call_lock:
                    thread_times[f"error_{tid}"] = str(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert shared_timing["start"] is not None
        assert len(thread_times) == 3
        wall_time = shared_timing["end"] - shared_timing["start"]
        serialized_time = sum(thread_times.values())
        assert wall_time < serialized_time * 0.6

    def test_nested_cudagraph_calls(self):
        inner = cudagraphify(lambda x: x * 2)
        outer = cudagraphify(lambda x: inner(x) + 1)

        assert torch.equal(
            inner(torch.tensor([1.0, 2.0, 3.0]).cuda()),
            torch.tensor([2.0, 4.0, 6.0]).cuda(),
        )
        assert torch.equal(
            inner(torch.tensor([4.0, 5.0, 6.0]).cuda()),
            torch.tensor([8.0, 10.0, 12.0]).cuda(),
        )
        for inp, exp in [
            ([1.0, 2.0, 3.0], [3.0, 5.0, 7.0]),
            ([2.0, 3.0, 4.0], [5.0, 7.0, 9.0]),
            ([5.0, 6.0, 7.0], [11.0, 13.0, 15.0]),
        ]:
            assert torch.equal(
                outer(torch.tensor(inp).cuda()), torch.tensor(exp).cuda()
            )

    def test_nested_cudagraph_inner_replay_during_outer_capture(self):
        inner = cudagraphify(lambda x: x * 2)
        outer = cudagraphify(lambda x: inner(x) + 1)

        for _ in range(3):
            inner(torch.tensor([1.0]).cuda())

        for inp, exp in [
            ([1.0, 2.0], [3.0, 5.0]),
            ([3.0, 4.0], [7.0, 9.0]),
            ([5.0, 6.0], [11.0, 13.0]),
        ]:
            assert torch.equal(
                outer(torch.tensor(inp).cuda()), torch.tensor(exp).cuda()
            )

    def test_backward_and_optimizer_step(self):
        model = nn.Linear(10, 5).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, capturable=True)
        x = torch.randn(4, 10, device="cuda")
        target = torch.randn(4, 5, device="cuda")

        @cudagraphify
        def training_step(x, target, model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), target)
            loss.backward()
            optimizer.step()
            return loss

        losses = [training_step(x, target, model, optimizer).item() for _ in range(10)]
        assert all(not torch.isnan(torch.tensor(v)) for v in losses)
        assert losses[-1] < losses[0]

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_cannot_set_device_affinity_while_active(self):
        set_thread_device_affinity(torch.device("cuda"))
        call_count = 0

        @cudagraphify
        def fn(x):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                set_thread_device_affinity(torch.device("cuda"))
            return x * 2

        x = torch.tensor([1, 2, 3], device="cuda")
        assert torch.equal(fn(x), x * 2)
        with pytest.raises(AssertionError, match="Cannot set device affinity"):
            fn(x)

    @pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
    def test_exception_handling_during_capture(self):
        set_thread_device_affinity(torch.device("cuda"))
        call_count = 0

        @cudagraphify
        def fn(x):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise ValueError("Intentional error during capture")
            return x * 2

        x = torch.tensor([1, 2, 3], device="cuda")
        assert torch.equal(fn(x), torch.tensor([2, 4, 6]).cuda())
        with pytest.raises(ValueError, match="Intentional error during capture"):
            fn(x)

        fn.reset()
        call_count = 0
        assert torch.equal(fn(x), torch.tensor([2, 4, 6]).cuda())
        assert call_count == 1

    def test_extreme_concurrent_stress(self):
        set_thread_device_affinity(torch.device("cuda"))
        decorated_fn = cudagraphify(lambda x, y: (x + y).pow(2).sum())

        errors = []
        error_lock = threading.Lock()
        completed = [0]
        completed_lock = threading.Lock()

        def worker(tid):
            try:
                rng = random.Random(tid)
                for _ in range(50):
                    size = rng.choice([2, 3, 4, 5, 6])
                    x = torch.randn(size, device="cuda")
                    y = torch.randn(size, device="cuda")
                    for _ in range(3):
                        result = decorated_fn(x, y)
                        assert not torch.isnan(result)
                        assert not torch.isinf(result)
                with completed_lock:
                    completed[0] += 1
            except (AssertionError, RuntimeError, TypeError, ValueError) as e:
                with error_lock:
                    errors.append(
                        f"Thread {tid}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
                    )

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, "\n\n".join(errors)
        assert completed[0] == 20

    def test_extra_args_triggers_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        fn = cudagraphify(lambda x, y=None: x * 2 if y is None else x + y)

        assert torch.equal(fn(torch.tensor([1, 2]).cuda()), torch.tensor([2, 4]).cuda())
        assert torch.equal(fn(torch.tensor([3, 4]).cuda()), torch.tensor([6, 8]).cuda())
        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), torch.tensor([5, 6]).cuda()),
            torch.tensor([6, 8]).cuda(),
        )
        assert_recapture("Expected recapture when adding extra arg")

    def test_fewer_args_triggers_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        fn = cudagraphify(lambda x, y=None: x * 2 if y is None else x + y)

        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), torch.tensor([3, 4]).cuda()),
            torch.tensor([4, 6]).cuda(),
        )
        assert torch.equal(
            fn(torch.tensor([2, 3]).cuda(), torch.tensor([4, 5]).cuda()),
            torch.tensor([6, 8]).cuda(),
        )
        assert torch.equal(
            fn(torch.tensor([5, 6]).cuda()), torch.tensor([10, 12]).cuda()
        )
        assert_recapture("Expected recapture when removing arg")

    def test_extra_kwargs_triggers_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        fn = cudagraphify(lambda x, multiplier=2, offset=0: x * multiplier + offset)

        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), multiplier=3), torch.tensor([3, 6]).cuda()
        )
        assert torch.equal(
            fn(torch.tensor([2, 3]).cuda(), multiplier=3), torch.tensor([6, 9]).cuda()
        )
        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), multiplier=3, offset=1),
            torch.tensor([4, 7]).cuda(),
        )
        assert_recapture("Expected recapture when adding extra kwarg")

    def test_fewer_kwargs_triggers_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        fn = cudagraphify(lambda x, multiplier=2, offset=0: x * multiplier + offset)

        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), multiplier=3, offset=1),
            torch.tensor([4, 7]).cuda(),
        )
        assert torch.equal(
            fn(torch.tensor([2, 3]).cuda(), multiplier=3, offset=1),
            torch.tensor([7, 10]).cuda(),
        )
        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), multiplier=3), torch.tensor([3, 6]).cuda()
        )
        assert_recapture("Expected recapture when removing kwarg")

    def test_type_change_triggers_recapture(self):
        set_thread_device_affinity(torch.device("cuda"))
        fn = cudagraphify(lambda x, value: x + value)

        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), 5), torch.tensor([6, 7]).cuda()
        )
        assert torch.equal(
            fn(torch.tensor([3, 4]).cuda(), 5), torch.tensor([8, 9]).cuda()
        )
        assert torch.equal(
            fn(torch.tensor([1, 2]).cuda(), torch.tensor([5, 6]).cuda()),
            torch.tensor([6, 8]).cuda(),
        )
        assert_recapture("Expected recapture when changing arg type")

    def test_a_call_runs_eagerly_while_the_capture_lock_is_held(self):
        set_thread_device_affinity(torch.device("cuda"))
        double = cudagraphify(lambda x: x * 2)
        x = torch.ones(4, device="cuda")
        double(x)
        with capture_lock:
            assert double(x).sum().item() == 8
            assert double.next_step() == "capture"
        assert double(x).sum().item() == 8
        assert double.next_step() == "replay"


@requires_cuda
class TestParameterizedCudagraph:
    def test_basic_bucketing(self):
        set_thread_device_affinity(torch.device("cuda"))

        @parameterized_cudagraph(params={"seq_len": 4096})
        def fn(x, seq_len):
            return x.sum() + seq_len

        for raw, bucket in [(130, 256), (200, 256), (128, 128), (129, 256), (300, 384)]:
            bucketed = ((raw + 127) // 128) * 128
            assert bucketed == bucket
            assert (
                fn(torch.ones(10, device="cuda"), seq_len=bucketed).item()
                == 10 + bucket
            )

    def test_multiple_buckets(self):
        set_thread_device_affinity(torch.device("cuda"))
        tracker = torch.zeros(1, device="cuda", dtype=torch.int32)

        @parameterized_cudagraph(params={"seq_len": 4096})
        def fn(x, seq_len, tracker):
            tracker[0] += 1
            return x.sum() + seq_len

        buckets = []
        for length in [100, 150, 250, 300, 400]:
            bucketed = ((length + 127) // 128) * 128
            assert (
                fn(
                    torch.ones(5, device="cuda"), seq_len=bucketed, tracker=tracker
                ).item()
                == 5 + bucketed
            )
            buckets.append(bucketed)
        assert len(set(buckets)) == 4

    def test_reset_all_buckets(self):
        set_thread_device_affinity(torch.device("cuda"))

        @parameterized_cudagraph(params={"seq_len": 4096})
        def fn(x, seq_len):
            return x.sum() + seq_len

        assert fn(torch.ones(5, device="cuda"), seq_len=128).item() == 133
        assert fn(torch.ones(5, device="cuda"), seq_len=256).item() == 261
        assert fn(torch.ones(5, device="cuda"), seq_len=384).item() == 389

        fn.reset()
        assert fn(torch.ones(5, device="cuda"), seq_len=256).item() == 261

    def test_varying_tensor_values_with_shared_buffers(self):
        set_thread_device_affinity(torch.device("cuda"))
        buffer = torch.randn(2048, 100, device="cuda")

        @parameterized_cudagraph(params={"seq_len": 4096})
        def prefill(output_idx, seq_len):
            return buffer[:seq_len][output_idx]

        output_idx = torch.tensor([2047], dtype=torch.int64, device="cuda")
        prefill(output_idx, seq_len=2048)
        prefill(output_idx, seq_len=2048)

        output_idx = torch.tensor([127], dtype=torch.int64, device="cuda")
        prefill(output_idx, seq_len=128)
        result = prefill(output_idx, seq_len=128)
        assert torch.allclose(result.squeeze(), buffer[127])

    def test_custom_param_name(self):
        set_thread_device_affinity(torch.device("cuda"))

        @parameterized_cudagraph(params={"length": 4096})
        def fn(x, length):
            return x.sum() + length

        assert fn(torch.ones(10, device="cuda"), length=256).item() == 266
        assert fn(torch.ones(10, device="cuda"), length=256).item() == 266

    def test_with_multiple_arguments(self):
        set_thread_device_affinity(torch.device("cuda"))

        @parameterized_cudagraph(params={"seq_len": 4096})
        def fn(x, y, z, seq_len):
            return x.sum() + y.sum() + z.sum() + seq_len

        assert (
            fn(
                torch.ones(5, device="cuda"),
                torch.ones(3, device="cuda"),
                torch.ones(2, device="cuda"),
                seq_len=256,
            ).item()
            == 266
        )
        assert (
            fn(
                torch.ones(5, device="cuda") * 2,
                torch.ones(3, device="cuda") * 3,
                torch.ones(2, device="cuda") * 4,
                seq_len=256,
            ).item()
            == 283
        )

    def test_disable_environment_variable(self):
        set_thread_device_affinity(torch.device("cuda"))

        @parameterized_cudagraph(params={"seq_len": 4096})
        def fn(x, seq_len):
            return x.sum() + seq_len

        with patch.dict(os.environ, {"CUDAGRAPH_DISABLE": "1"}):
            assert fn(torch.ones(10, device="cuda"), seq_len=256).item() == 266

    def test_memory_pool_sharing(self):
        set_thread_device_affinity(torch.device("cuda"))
        max_size = 10_000_000
        smaller_sizes = [5_000_000, 2_000_000]

        @parameterized_cudagraph(params={"size": max_size})
        def fn(x, size):
            return x.sum() + torch.zeros(size, device="cuda").sum()

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_reserved()

        assert fn(torch.ones(10, device="cuda"), size=max_size).item() == 10.0
        for size in smaller_sizes:
            assert fn(torch.ones(10, device="cuda"), size=size).item() == 10.0

        torch.cuda.synchronize()
        memory_used = torch.cuda.memory_reserved() - memory_before
        assert memory_used < (max_size + sum(smaller_sizes)) * 4 * 1.5

    def test_shared_buffer_memory_efficiency(self):
        set_thread_device_affinity(torch.device("cuda"))
        torch.cuda.empty_cache()
        gc.collect()

        buffer = torch.randn(1024, 100, device="cuda")

        @parameterized_cudagraph(params={"seq_len": 4096})
        def prefill(output_idx, seq_len):
            return buffer[:seq_len].sum() + output_idx

        output_idx = torch.tensor([0], device="cuda")
        prefill(output_idx, seq_len=1024)
        prefill(output_idx, seq_len=1024)

        torch.cuda.synchronize()
        mem_after_first = torch.cuda.memory_allocated()

        for seq_len in [128, 256, 384, 512, 640, 768, 896]:
            prefill(output_idx, seq_len=seq_len)
            prefill(output_idx, seq_len=seq_len)

        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() - mem_after_first < 1024 * 1024

        for seq_len in [128, 256, 512, 768, 1024]:
            result = prefill(output_idx, seq_len=seq_len)
            assert torch.allclose(
                result, buffer[:seq_len].sum() + output_idx, rtol=1e-4
            )

    def test_first_capture_records_the_largest_graph_without_running_it(self):
        set_thread_device_affinity(torch.device("cuda"))
        pool = torch.cuda.MemPool()
        sizes = []
        runs = torch.zeros((), device="cuda")

        @parameterized_cudagraph(params={"size": 4_000_000}, pool=pool)
        def fn(x, size):
            sizes.append(size)
            runs.add_(1)
            return x.sum() + torch.zeros(size, device="cuda").sum()

        x = torch.ones(10, device="cuda")
        assert fn(x, size=1_000_000).item() == 10.0
        assert fn(x, size=1_000_000).item() == 10.0
        assert sizes == [1_000_000, 4_000_000, 1_000_000]
        assert runs.item() == 2

        sized = pool_bytes(pool)
        assert sized >= 4_000_000 * 4
        for size in [1_000_000, 2_000_000, 3_000_000, 4_000_000, 500_000]:
            for _ in range(2):
                assert fn(x, size=size).item() == 10.0
        assert pool_bytes(pool) == sized
        assert sizes.count(4_000_000) == 1

        with pytest.raises(ValueError, match="over 4000000"):
            fn(x, size=4_000_001)

    def test_a_shared_pool_is_sized_by_its_first_capture(self):
        set_thread_device_affinity(torch.device("cuda"))
        pool = torch.cuda.MemPool()
        traced = []

        @parameterized_cudagraph(params={"n": 64}, pool=pool)
        def double(x, n):
            traced.append(("double", n))
            return x[:n] * 2

        @parameterized_cudagraph(params={"n": 64}, pool=pool)
        def triple(x, n):
            traced.append(("triple", n))
            return x[:n] * 3

        x = torch.ones(64, device="cuda")
        for _ in range(3):
            assert triple(x, n=16).sum().item() == 48
            assert double(x, n=8).sum().item() == 16
        assert traced == [
            ("triple", 16),
            ("double", 8),
            ("triple", 64),
            ("triple", 16),
            ("double", 8),
        ]

        double.reset()
        triple.reset()
        traced.clear()
        for _ in range(2):
            assert double(x, n=8).sum().item() == 16
        assert traced == [("double", 8), ("double", 64), ("double", 8)]

    def test_captures_after_a_reset_while_an_output_is_still_held(self):
        set_thread_device_affinity(torch.device("cuda"))
        pool = torch.cuda.MemPool()
        double = parameterized_cudagraph(params={"n": 64}, pool=pool)(
            lambda x, n: x[:n] * 2
        )
        x = torch.ones(64, device="cuda")
        held = None
        for _ in range(2):
            held = double(x, n=8)
        double.reset()
        for _ in range(3):
            assert double(x, n=16).sum().item() == 32
        assert held is not None
        assert held.sum().item() == 16

    def test_new_sizes_capture_on_their_first_call(self):
        set_thread_device_affinity(torch.device("cuda"))
        eager = []

        @parameterized_cudagraph(params={"n": 64})
        def fn(x, n):
            if not torch.cuda.is_current_stream_capturing():
                eager.append(n)
            return x[:n] * 2

        x = torch.ones(64, device="cuda")
        for _ in range(3):
            assert fn(x, n=8).sum().item() == 16
        assert eager == [8]
        for n in (16, 32, 16, 32):
            assert fn(x, n=n).sum().item() == 2 * n
        assert eager == [8]
        fn.reset()
        assert fn(x, n=32).sum().item() == 64
        assert eager == [8, 32]

    def test_nothing_is_recorded_while_graphs_are_disabled(self):
        traced = []

        @parameterized_cudagraph(params={"n": 64})
        def fn(x, n):
            traced.append(n)
            return x[:n].sum()

        for _ in range(3):
            assert fn(torch.ones(64, device="cuda"), n=8).item() == 8
        assert traced == [8, 8, 8]

    def test_largest_graph_may_be_first_to_use_cublas(self):
        errors = []

        def run():
            try:
                set_thread_device_affinity(torch.device("cuda"))

                @parameterized_cudagraph(params={"n": 64})
                def fn(x, w, n):
                    return x[:n] @ w if n == 64 else x[:n] * 2

                x = torch.ones(64, 8, device="cuda")
                w = torch.ones(8, 8, device="cuda")
                for _ in range(3):
                    assert fn(x, w, n=8).sum().item() == 128
                for _ in range(2):
                    assert fn(x, w, n=64).sum().item() == 64 * 8 * 8
            except Exception as e:  # noqa: BLE001
                errors.append(e)
            finally:
                set_thread_device_affinity(None)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        assert not errors, errors

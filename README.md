# cudagraph

Lightweight CUDA graph decorators for PyTorch (`@cudagraphify` and `@parameterized_cudagraph`).

## Why?

Ever wanted `torch.compile()` speedups without the massive cold-start compile overhead? `cudagraph` gives you most of the performance with virtually zero warmup time.

Single-token decode on `Qwen/Qwen3-8B` (`bf16`, `StaticCache`, NVIDIA GH200, PyTorch 2.10):

| Mode | Time to first request | Steady-state latency |
| --- | ---: | ---: |
| Eager | 0.20 s | 46.70 ms |
| **`@cudagraphify`** | **0.20 s** | **9.68 ms** |
| `torch.compile()` | 63.0 s | 18.15 ms |
| `torch.compile(mode="reduce-overhead")` | 46.5 s | 6.87 ms |

## Install

```sh
pip install git+https://github.com/kevmo314/cudagraph.git
```

## Usage

Enable graph capture per thread with `set_thread_device_affinity`:

```python
import torch
from cudagraph import cudagraphify, parameterized_cudagraph, set_thread_device_affinity

set_thread_device_affinity(torch.device("cuda:0"))

@cudagraphify
def step(x: torch.Tensor) -> torch.Tensor:
    return x * 2 + 1

@parameterized_cudagraph(params={"seq_len": 4096})
def prefill(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    return x[:seq_len].sum()
```

- First call warms up eagerly; second captures and replays; subsequent calls copy tensor inputs in place and replay.
- `parameterized_cudagraph` keeps one graph per parameter tuple, sharing a `torch.cuda.MemPool` (sized by recording the largest `params` once) and input buffers across buckets.
- Set `CUDAGRAPH_DISABLE=1` to bypass capture and run eagerly.
- Call `fn.reset()` or `reset_all_cudagraphs()` to release captured graphs.
- Test helpers (`assert_no_recapture`, `assert_recapture`, `pool_bytes`) live in `cudagraph.testing`.

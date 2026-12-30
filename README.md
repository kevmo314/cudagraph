# cudagraph

Lightweight CUDA graph decorators for PyTorch (`@cudagraphify` and `@parameterized_cudagraph`).

## Why?

Ever wanted `torch.compile()` speedups without the massive cold-start compile overhead? `cudagraph` gives you most of the performance with virtually zero warmup time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-light.svg" />
  <img alt="Qwen3-8B single-token decode benchmark" src="assets/benchmark-light.svg" />
</picture>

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

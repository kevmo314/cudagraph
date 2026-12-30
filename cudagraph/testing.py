import torch

import cudagraph

__all__ = [
    "assert_no_recapture",
    "assert_recapture",
    "pool_bytes",
]


def assert_no_recapture() -> None:
    happened = cudagraph._recapture_happened
    cudagraph._recapture_happened = False
    assert not happened, (
        "Unexpected graph recapture occurred. If this is expected, "
        "call assert_recapture() instead."
    )


def assert_recapture(
    msg: str = "Expected a graph recapture but none occurred.",
) -> None:
    assert cudagraph._recapture_happened, msg
    cudagraph._recapture_happened = False


def pool_bytes(pool: torch.cuda.MemPool) -> int:
    torch.cuda.synchronize()
    return sum(
        segment["total_size"]
        for segment in torch.cuda.memory._snapshot()["segments"]
        if tuple(segment.get("segment_pool_id", ())) == tuple(pool.id)
    )

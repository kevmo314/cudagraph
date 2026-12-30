import pytest
import torch

from cudagraph import capture_lock, reset_all_cudagraphs, set_thread_device_affinity
from cudagraph.testing import assert_no_recapture


@pytest.fixture(autouse=True)
def cleanup_cuda_graphs():
    yield
    assert_no_recapture()
    with capture_lock:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        set_thread_device_affinity(None)
        reset_all_cudagraphs()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

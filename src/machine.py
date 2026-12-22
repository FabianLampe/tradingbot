"""The bot shares the computer with its owner, who may be playing a game right now.

Runs therefore stay in the background (lower priority than everything else) and never
take more than half of a common graphics card. Without the limit, PyTorch keeps every
block it ever used: encoding headlines grew to 14.5 of 16 GB although it needs 1.
"""
from __future__ import annotations

import gc
import os
from contextlib import contextmanager
from functools import lru_cache

GPU_GB = 8.0


@lru_cache(maxsize=1)
def device() -> str:
    """Where to compute: "cuda" (with limited memory) or "cpu"."""
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / total))
    return "cuda"


@contextmanager
def fixed_order():
    """The graphics card adds numbers in any order, so the last digits differ from run to run. In here it does not:
    the same data has to give the same orders every time."""
    import torch
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


def free_memory() -> None:
    """Give back what is no longer used. PyTorch and Arrow keep it for later otherwise, and on Windows
    the memory of the graphics card counts as well."""
    import pyarrow as pa
    import torch
    gc.collect()
    pa.default_memory_pool().release_unused()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stay_in_background() -> None:
    """Let everything else go first. Worker processes started later inherit this."""
    if os.name == "nt":
        import ctypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL_PRIORITY_CLASS
    elif os.nice(0) < 10:
        os.nice(10 - os.nice(0))

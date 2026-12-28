"""Memoria fisica libera del computer."""

import ctypes
import sys
from typing import Optional


class _Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                *((name, ctypes.c_uint64) for name in ("total", "free", "page_total", "page_free",
                                                       "virtual_total", "virtual_free", "extended"))]


def free_memory_mb() -> Optional[int]:
    """MB di RAM liberi; None se il sistema non è Windows o non risponde."""
    if sys.platform != "win32":
        return None
    status = _Status(length=ctypes.sizeof(_Status))
    return status.free >> 20 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None

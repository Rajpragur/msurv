import ctypes
import os
from pathlib import Path

import numpy as np

GROUP_SIZE = 32


def _library_path():
    override = os.environ.get("MSURV_LIBRARY")
    if override:
        return Path(override)

    root = Path(__file__).resolve().parent.parent
    for name in ("libmsurv_quant.dylib", "libmsurv_quant.so"):
        candidate = root / "cpp" / "build" / name
        if candidate.exists():
            return candidate
    return root / "cpp" / "build" / "libmsurv_quant.dylib"


class QuantizedLinear:
    def __init__(self, weights, threads=None):
        self._library = ctypes.CDLL(str(_library_path()))
        self._configure()

        weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.rows, self.cols = weights.shape
        if self.cols % GROUP_SIZE:
            raise ValueError(f"columns must be a multiple of {GROUP_SIZE}")

        self.groups = self.cols // GROUP_SIZE
        self.weights = np.empty(self.rows * self.cols, dtype=np.int8)
        self.scales = np.empty(self.rows * self.groups, dtype=np.float32)

        self._library.msurv_quantize(
            weights.ravel(), self.rows, self.cols, self.weights, self.scales
        )

        self.threads = threads if threads is not None else self._library.msurv_suggested_threads(
            self.rows, self.cols
        )

    def _configure(self):
        pointer = np.ctypeslib.ndpointer
        self._library.msurv_quantize.argtypes = [
            pointer(np.float32, flags="C_CONTIGUOUS"),
            ctypes.c_size_t,
            ctypes.c_size_t,
            pointer(np.int8, flags="C_CONTIGUOUS"),
            pointer(np.float32, flags="C_CONTIGUOUS"),
        ]
        self._library.msurv_quantize.restype = None

        self._library.msurv_matvec.argtypes = [
            pointer(np.int8, flags="C_CONTIGUOUS"),
            pointer(np.float32, flags="C_CONTIGUOUS"),
            ctypes.c_size_t,
            ctypes.c_size_t,
            pointer(np.float32, flags="C_CONTIGUOUS"),
            pointer(np.float32, flags="C_CONTIGUOUS"),
            pointer(np.int8, flags="C_CONTIGUOUS"),
            pointer(np.float32, flags="C_CONTIGUOUS"),
            ctypes.c_uint,
        ]
        self._library.msurv_matvec.restype = None

        self._library.msurv_suggested_threads.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        self._library.msurv_suggested_threads.restype = ctypes.c_uint

    @property
    def memory_bytes(self):
        return self.weights.nbytes + self.scales.nbytes

    def __call__(self, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (self.cols,):
            raise ValueError(f"expected an input vector of shape ({self.cols},), got {vector.shape}")
        vector = np.ascontiguousarray(vector)
        out = np.empty(self.rows, dtype=np.float32)

        # ctypes can release the GIL while native code writes these buffers.
        vector_scratch = np.empty(self.cols, dtype=np.int8)
        scale_scratch = np.empty(self.groups, dtype=np.float32)

        self._library.msurv_matvec(
            self.weights,
            self.scales,
            self.rows,
            self.cols,
            vector,
            out,
            vector_scratch,
            scale_scratch,
            self.threads,
        )
        return out

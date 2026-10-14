import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

quantized = pytest.importorskip("msurv.quantized")


def library_available():
    try:
        quantized.QuantizedLinear(np.zeros((32, 32), dtype=np.float32))
    except OSError:
        if os.environ.get("MSURV_LIBRARY"):
            raise
        return False
    return True


pytestmark = pytest.mark.skipif(
    not library_available(), reason="C++ library not built; run cmake in cpp/"
)


def relative_error(reference, candidate):
    return float(np.linalg.norm(reference - candidate) / np.linalg.norm(reference))


def test_matches_float_matmul():
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(256, 512)).astype(np.float32)
    vector = rng.normal(size=512).astype(np.float32)

    layer = quantized.QuantizedLinear(weights)
    assert relative_error(weights @ vector, layer(vector)) < 0.03


def test_memory_shrinks():
    rng = np.random.default_rng(1)
    weights = rng.normal(size=(128, 512)).astype(np.float32)

    layer = quantized.QuantizedLinear(weights)
    assert layer.memory_bytes * 3 < weights.nbytes


def test_rejects_unaligned_width():
    weights = np.zeros((8, 33), dtype=np.float32)
    with pytest.raises(ValueError):
        quantized.QuantizedLinear(weights)


def test_repeated_calls_are_stable():
    rng = np.random.default_rng(2)
    weights = rng.normal(size=(64, 128)).astype(np.float32)
    vector = rng.normal(size=128).astype(np.float32)

    layer = quantized.QuantizedLinear(weights)
    first = layer(vector)
    second = layer(vector)
    assert np.array_equal(first, second)


@pytest.mark.parametrize("shape", [(31,), (33,), (1, 32), (32, 1), ()])
def test_rejects_nonvector_input_before_native_call(shape, monkeypatch):
    layer = quantized.QuantizedLinear(np.ones((2, 32), dtype=np.float32))

    def unexpected_call(*args):
        pytest.fail("invalid input reached the C++ bridge")

    monkeypatch.setattr(layer._library, "msurv_matvec", unexpected_call)
    with pytest.raises(ValueError, match=r"expected an input vector of shape \(32,\)"):
        layer(np.zeros(shape, dtype=np.float32))


def test_shared_instance_with_concurrent_callers(monkeypatch):
    rng = np.random.default_rng(3)
    weights = rng.normal(size=(64, 128)).astype(np.float32)
    vectors = rng.normal(size=(2, 128)).astype(np.float32)
    layer = quantized.QuantizedLinear(weights, threads=1)
    expected = [layer(vector) for vector in vectors]
    native_matvec = layer._library.msurv_matvec
    barrier = Barrier(2, timeout=5)
    scratch_buffers = []

    def concurrent_matvec(*args):
        scratch_buffers.append(args[6:8])
        barrier.wait()
        native_matvec(*args)

    monkeypatch.setattr(layer._library, "msurv_matvec", concurrent_matvec)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(layer, vectors))

    for left, right in zip(*scratch_buffers, strict=True):
        assert not np.shares_memory(left, right)
    np.testing.assert_array_equal(results, expected)

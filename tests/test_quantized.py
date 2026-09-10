import numpy as np
import pytest

quantized = pytest.importorskip("msurv.quantized")


def library_available():
    try:
        quantized.QuantizedLinear(np.zeros((32, 32), dtype=np.float32))
    except OSError:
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

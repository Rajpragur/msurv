import mlx.core as mx
import pytest

from msurv import kernels


def reference_rms_norm(x, weight, eps=1e-5):
    scale = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * scale * weight


def reference_silu_gate(gate, up):
    return (gate * mx.sigmoid(gate)) * up


def reference_rope(x, theta=10000.0):
    seq_len, head_dim = x.shape
    half = head_dim // 2
    d = mx.arange(half, dtype=mx.float32)
    inv_freq = theta ** (-(2.0 * d) / head_dim)
    angle = mx.arange(seq_len, dtype=mx.float32)[:, None] * inv_freq[None, :]
    cos, sin = mx.cos(angle), mx.sin(angle)
    lo, hi = x[:, :half], x[:, half:]
    return mx.concatenate([lo * cos - hi * sin, lo * sin + hi * cos], axis=-1)


def max_error(a, b):
    return float(mx.max(mx.abs(a - b)).item())


@pytest.mark.parametrize("version", [1, 2])
def test_rms_norm_matches_reference(version):
    x = mx.random.normal((16, 128))
    w = mx.random.normal((128,))
    assert max_error(kernels.rms_norm(x, w, version=version), reference_rms_norm(x, w)) < 2e-4


@pytest.mark.parametrize("version", [1, 2])
def test_silu_gate_matches_reference(version):
    gate = mx.random.normal((16, 64))
    up = mx.random.normal((16, 64))
    got = kernels.silu_gate(gate, up, version=version)
    assert max_error(got, reference_silu_gate(gate, up)) < 2e-4


def test_rms_norm_versions_agree():
    x = mx.random.normal((32, 512))
    w = mx.random.normal((512,))
    v1 = kernels.rms_norm(x, w, version=1)
    v2 = kernels.rms_norm(x, w, version=2)
    assert max_error(v1, v2) < 2e-4


def test_silu_versions_agree():
    gate = mx.random.normal((32, 256))
    up = mx.random.normal((32, 256))
    assert max_error(kernels.silu_gate(gate, up, 1), kernels.silu_gate(gate, up, 2)) < 2e-4


def test_rms_norm_falls_back_when_not_vectorizable():
    x = mx.random.normal((4, 130))
    w = mx.random.normal((130,))
    assert max_error(kernels.rms_norm(x, w, version=2), reference_rms_norm(x, w)) < 2e-4


def test_silu_falls_back_when_not_vectorizable():
    gate = mx.random.normal((30,))
    up = mx.random.normal((30,))
    assert max_error(kernels.silu_gate(gate, up, version=2), reference_silu_gate(gate, up)) < 2e-4


@pytest.mark.parametrize("cols", [64, 128, 256, 512, 1024])
def test_rms_norm_across_widths(cols):
    x = mx.random.normal((8, cols))
    w = mx.ones((cols,))
    assert max_error(kernels.rms_norm(x, w), reference_rms_norm(x, w)) < 3e-4


def test_rope_matches_reference():
    x = mx.random.normal((9, 64))
    assert max_error(kernels.rope(x), reference_rope(x)) < 5e-4


def test_rms_norm_handles_single_row():
    x = mx.random.normal((1, 256))
    w = mx.ones((256,))
    assert max_error(kernels.rms_norm(x, w), reference_rms_norm(x, w)) < 2e-4


def test_rope_is_norm_preserving():
    x = mx.random.normal((12, 64))
    before = mx.sum(x * x, axis=-1)
    after = mx.sum(kernels.rope(x) ** 2, axis=-1)
    assert max_error(before, after) < 1e-3

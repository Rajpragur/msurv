import mlx.core as mx

from msurv import kernels
from tests.test_kernels import max_error, reference_rms_norm, reference_silu_gate


def reference_fused(x, weight, up, eps=1e-5):
    return reference_silu_gate(reference_rms_norm(x, weight, eps), up)


def test_fused_matches_reference():
    x = mx.random.normal((32, 256))
    w = mx.ones((256,))
    up = mx.random.normal((32, 256))
    assert max_error(kernels.fused_norm_silu(x, w, up), reference_fused(x, w, up)) < 2e-4


def test_fused_matches_unfused_pipeline():
    x = mx.random.normal((16, 512))
    w = mx.random.normal((512,))
    up = mx.random.normal((16, 512))
    staged = kernels.silu_gate(kernels.rms_norm(x, w), up)
    assert max_error(kernels.fused_norm_silu(x, w, up), staged) < 2e-4


def test_fused_falls_back_on_unaligned_width():
    x = mx.random.normal((4, 130))
    w = mx.ones((130,))
    up = mx.random.normal((4, 130))
    assert max_error(kernels.fused_norm_silu(x, w, up), reference_fused(x, w, up)) < 2e-4


def test_fused_across_widths():
    for cols in [64, 128, 512, 1024]:
        x = mx.random.normal((8, cols))
        w = mx.ones((cols,))
        up = mx.random.normal((8, cols))
        assert max_error(kernels.fused_norm_silu(x, w, up), reference_fused(x, w, up)) < 3e-4

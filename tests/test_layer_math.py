import mlx.core as mx

from msurv.engine import Layer, Model, ModelConfig
from msurv import kernels

CONFIG = ModelConfig(dim=64, n_layers=1, n_heads=4, vocab_size=128, ffn_dim=128)


def reference_layer_ffn(layer, x):
    scale = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    normed = x * scale * layer.ffn_norm
    gate = normed @ layer.w_gate
    up = normed @ layer.w_up
    hidden = (gate * mx.sigmoid(gate)) * up
    return x + hidden @ layer.w_down


def test_ffn_math_matches_reference():
    layer = Layer(CONFIG, mx.random.key(3))
    x = mx.random.normal((6, CONFIG.dim))

    normed = kernels.rms_norm(x, layer.ffn_norm)
    hidden = kernels.silu_gate(normed @ layer.w_gate, normed @ layer.w_up)
    got = x + hidden @ layer.w_down

    expected = reference_layer_ffn(layer, x)
    assert float(mx.max(mx.abs(got - expected)).item()) < 1e-3


def test_norm_is_applied_before_projections():
    layer = Layer(CONFIG, mx.random.key(5))
    x = mx.random.normal((4, CONFIG.dim)) * 50.0

    correct = reference_layer_ffn(layer, x)

    normed = kernels.rms_norm(x, layer.ffn_norm)
    wrong_hidden = kernels.fused_norm_silu(
        normed @ layer.w_gate, mx.ones((CONFIG.ffn_dim,)), normed @ layer.w_up
    )
    wrong = x + wrong_hidden @ layer.w_down

    assert float(mx.max(mx.abs(wrong - correct)).item()) > 1e-3


def test_forward_output_shape():
    model = Model(CONFIG)
    logits = model.forward([1, 2, 3])
    assert logits.shape == (3, CONFIG.vocab_size)

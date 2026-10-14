import mlx.core as mx
import pytest

from msurv._llama import _Config, _Llama
from msurv._session import _PromptSession


@pytest.fixture(scope="module")
def model():
    config = _Config(
        width=32, vocab=64, layers=2, heads=4, kv_heads=2, head_dim=8, ffn=48,
        context=96, norm_eps=1e-5, rope_theta=10000,
    )
    weights = {
        "model.embed_tokens.weight": mx.random.normal((64, 32), key=mx.random.key(0)) / 4,
        "model.norm.weight": mx.ones((32,)),
    }
    shapes = {
        "self_attn.q_proj": (32, 32),
        "self_attn.k_proj": (16, 32),
        "self_attn.v_proj": (16, 32),
        "self_attn.o_proj": (32, 32),
        "mlp.gate_proj": (48, 32),
        "mlp.up_proj": (48, 32),
        "mlp.down_proj": (32, 48),
    }
    for i in range(config.layers):
        prefix = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + norm + ".weight"] = mx.ones((32,))
        for j, (name, shape) in enumerate(shapes.items()):
            key = mx.random.key(10 + i * len(shapes) + j)
            weights[prefix + name + ".weight"] = mx.random.normal(shape, key=key) / (shape[1] ** 0.5)
    return _Llama(config, weights)


def test_reuse_across_different_suffixes_preserves_output_and_payload(model):
    cached = _PromptSession(model, capacity_bytes=4096)
    direct = _PromptSession(model, capacity_bytes=0)
    prefix = (1, 3, 8, 9, 12, 6)
    seed = cached.generate(prefix, [13, 24, 43], max_tokens=7)
    assert (seed.cache_status, seed.cached_tokens) == ("miss", 0)
    assert seed.tokens == direct.generate(prefix, [13, 24, 43], max_tokens=7).tokens

    expected_bytes = len(prefix) * 2 * 2 * 2 * 8 * 4
    for suffix in ([27, 32], [55, 19, 21, 25, 62], [13, 24, 43]):
        hit = cached.generate(prefix, suffix, max_tokens=4)
        assert (hit.cache_status, hit.cached_tokens) == ("hit", len(prefix))
        assert hit.tokens == direct.generate(prefix, suffix, max_tokens=4).tokens
        assert cached.store.payload_bytes == expected_bytes


def test_hit_refreshes_eviction_order_and_oversized_prefix_bypasses_cache(model):
    session = _PromptSession(model, capacity_bytes=2048)
    a, b, c = (1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)

    def request(prefix):
        return session.generate(prefix, [42], max_tokens=1).cache_status

    assert request(a) == request(b) == "miss"
    assert request(a) == "hit"
    assert request(c) == "miss"
    assert session.store.evictions == 1
    assert request(a) == "hit"
    assert request(b) == "miss"
    evictions = session.store.evictions
    assert request(tuple(range(9))) == "bypass"
    # An over-budget request must not evict prefixes that can fit.
    assert session.store.evictions == evictions
    assert session.store.payload_bytes == session.store.capacity_bytes


@pytest.mark.parametrize("prefix,suffix,n", [([], [], 1), ([], [1], 0), ([64], [1], 1), ([1], [1], 96)])
def test_invalid_request_does_not_admit_prefix(model, prefix, suffix, n):
    session = _PromptSession(model, capacity_bytes=4096)
    with pytest.raises(ValueError):
        session.generate(prefix, suffix, max_tokens=n)
    assert session.store.payload_bytes == 0

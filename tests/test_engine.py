import mlx.core as mx
import pytest

from msurv.engine import Engine, Model, ModelConfig

CONFIG = ModelConfig(dim=128, n_layers=2, n_heads=4, vocab_size=256, ffn_dim=256)


def test_generation_is_deterministic():
    engine = Engine(Model(CONFIG), use_prefix_cache=False)
    first = engine.generate([1, 2, 3, 4], max_tokens=6)
    second = engine.generate([1, 2, 3, 4], max_tokens=6)
    assert first.tokens == second.tokens


def test_prefix_cache_preserves_output():
    model = Model(CONFIG)
    prompt = [5, 9, 12, 30, 44]

    plain = Engine(model, use_prefix_cache=False).generate(prompt, max_tokens=6)

    cached_engine = Engine(model, use_prefix_cache=True)
    cached_engine.generate(prompt, max_tokens=6)
    reused = cached_engine.generate(prompt + [77], max_tokens=6)

    fresh = Engine(model, use_prefix_cache=False).generate(prompt + [77], max_tokens=6)

    assert plain.tokens
    assert reused.cached_tokens > 0
    assert reused.tokens == fresh.tokens


def test_cache_reports_reuse_and_misses():
    engine = Engine(Model(CONFIG))
    engine.generate([1, 2, 3, 4, 5], max_tokens=4)
    result = engine.generate([1, 2, 3, 4, 5, 6], max_tokens=4)

    assert result.cached_tokens > 0
    assert result.prefill_tokens < 6
    assert engine.prefix_cache.hits >= 1


def test_unrelated_prompt_is_a_cache_miss():
    engine = Engine(Model(CONFIG))
    engine.generate([1, 2, 3], max_tokens=3)
    result = engine.generate([90, 91, 92], max_tokens=3)
    assert result.cached_tokens == 0


def test_kv_cache_grows_with_generation():
    model = Model(CONFIG)
    cache = model.new_cache()
    model.forward([1, 2, 3], cache)
    assert cache[0].length == 3
    model.forward([4], cache)
    assert cache[0].length == 4


def test_batch_matches_sequential():
    model = Model(CONFIG)
    prompts = [[1, 2, 3], [4, 5, 6]]
    batched = Engine(model, use_prefix_cache=False).generate_batch(prompts, max_tokens=4)
    single = [Engine(model, use_prefix_cache=False).generate(p, max_tokens=4) for p in prompts]
    assert [r.tokens for r in batched] == [r.tokens for r in single]


@pytest.mark.parametrize("chunk_sizes", [(1,) * 12, (9, 3)])
def test_cached_forward_matches_full_prompt_logits(chunk_sizes):
    model = Model(seed=0)
    # Independent projections make the fixture sensitive to relative position.
    # The synthetic model's default projections share a PRNG key.
    for i, layer in enumerate(model.layers):
        for j, name in enumerate(("wq", "wk", "wv", "wo")):
            projection = getattr(layer, name)
            key = mx.random.key(100 + i * 4 + j)
            weight = mx.random.normal(projection.shape, key=key)
            setattr(layer, name, weight / (model.config.dim ** 0.5))

    tokens = [1, 9, 27, 4, 7, 55, 93, 12, 326, 670, 82, 101]
    expected = model.forward(tokens)
    cache = model.new_cache()
    outputs = []
    start = 0
    for size in chunk_sizes:
        outputs.append(model.forward(tokens[start : start + size], cache))
        start += size
    actual = mx.concatenate(outputs)

    max_error = mx.max(mx.abs(expected - actual)).item()
    assert max_error < 1e-5
    assert mx.array_equal(mx.argmax(actual, axis=-1), mx.argmax(expected, axis=-1)).item()

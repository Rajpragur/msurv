import time
from dataclasses import dataclass, field

import mlx.core as mx

from msurv import kernels


@dataclass
class ModelConfig:
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    vocab_size: int = 1024
    ffn_dim: int = 512

    @property
    def head_dim(self):
        return self.dim // self.n_heads


class Layer:
    def __init__(self, config, key):
        self.config = config
        d, f = config.dim, config.ffn_dim
        scale = 1.0 / (d ** 0.5)
        self.attn_norm = mx.ones((d,))
        self.ffn_norm = mx.ones((d,))
        self.wq = mx.random.normal((d, d), key=key) * scale
        self.wk = mx.random.normal((d, d), key=key) * scale
        self.wv = mx.random.normal((d, d), key=key) * scale
        self.wo = mx.random.normal((d, d), key=key) * scale
        self.w_gate = mx.random.normal((d, f), key=key) * scale
        self.w_up = mx.random.normal((d, f), key=key) * scale
        self.w_down = mx.random.normal((f, d), key=key) * scale

    def __call__(self, x, cache=None):
        config = self.config
        normed = kernels.rms_norm(x, self.attn_norm)

        offset = cache.length if cache is not None else 0
        q = kernels._rope_at_offset(normed @ self.wq, 10000.0, offset)
        k = kernels._rope_at_offset(normed @ self.wk, 10000.0, offset)
        v = normed @ self.wv

        if cache is not None:
            k, v = cache.extend(k, v)

        scores = (q @ k.T) / (config.head_dim ** 0.5)
        mask = mx.triu(mx.full(scores.shape, -1e9), k=1 + (k.shape[0] - q.shape[0]))
        weights = mx.softmax(scores + mask, axis=-1)
        x = x + (weights @ v) @ self.wo

        normed = kernels.rms_norm(x, self.ffn_norm)
        hidden = kernels.silu_gate(normed @ self.w_gate, normed @ self.w_up)
        return x + hidden @ self.w_down

class LayerCache:
    def __init__(self):
        self.keys = None
        self.values = None

    def extend(self, k, v):
        if self.keys is None:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys, k], axis=0)
            self.values = mx.concatenate([self.values, v], axis=0)
        return self.keys, self.values

    @property
    def length(self):
        return 0 if self.keys is None else self.keys.shape[0]

    def clone(self):
        copy = LayerCache()
        if self.keys is not None:
            copy.keys, copy.values = self.keys, self.values
        return copy

    def truncate(self, length):
        if self.keys is not None and self.keys.shape[0] > length:
            self.keys = self.keys[:length]
            self.values = self.values[:length]


class Model:
    def __init__(self, config=None, seed=0):
        self.config = config or ModelConfig()
        key = mx.random.key(seed)
        self.embedding = mx.random.normal((self.config.vocab_size, self.config.dim), key=key) * 0.02
        self.layers = [Layer(self.config, key) for _ in range(self.config.n_layers)]
        self.out_norm = mx.ones((self.config.dim,))

    def new_cache(self):
        return [LayerCache() for _ in self.layers]

    def forward(self, tokens, cache=None):
        x = self.embedding[mx.array(tokens)]
        for index, layer in enumerate(self.layers):
            x = layer(x, None if cache is None else cache[index])
        x = kernels.rms_norm(x, self.out_norm)
        return x @ self.embedding.T


@dataclass
class GenerationResult:
    tokens: list
    prefill_tokens: int
    cached_tokens: int
    time_to_first_token: float
    total_seconds: float

    @property
    def tokens_per_second(self):
        return len(self.tokens) / self.total_seconds if self.total_seconds else 0.0


class PrefixCache:
    def __init__(self):
        self._entries = []
        self.hits = 0
        self.misses = 0

    def longest_prefix(self, tokens):
        best_length, best_cache = 0, None
        for cached_tokens, cache in self._entries:
            limit = min(len(cached_tokens), len(tokens) - 1)
            length = 0
            while length < limit and cached_tokens[length] == tokens[length]:
                length += 1
            if length > best_length:
                best_length, best_cache = length, cache
        if best_cache is None:
            self.misses += 1
            return 0, None
        self.hits += 1
        clone = [layer.clone() for layer in best_cache]
        for layer in clone:
            layer.truncate(best_length)
        return best_length, clone

    def store(self, tokens, cache):
        self._entries.append((list(tokens), [layer.clone() for layer in cache]))


class Engine:
    def __init__(self, model=None, use_prefix_cache=True):
        self.model = model or Model()
        self.prefix_cache = PrefixCache() if use_prefix_cache else None

    def generate(self, prompt, max_tokens=16):
        started = time.perf_counter()
        cache = self.model.new_cache()
        reused = 0

        if self.prefix_cache is not None:
            reused, restored = self.prefix_cache.longest_prefix(prompt)
            if restored is not None:
                cache = restored

        remaining = list(prompt[reused:])
        logits = self.model.forward(remaining, cache)
        mx.eval(logits)
        first_token_time = time.perf_counter() - started

        token = int(mx.argmax(logits[-1]).item())
        produced = [token]
        for _ in range(max_tokens - 1):
            logits = self.model.forward([token], cache)
            token = int(mx.argmax(logits[-1]).item())
            produced.append(token)
        mx.eval(logits)

        if self.prefix_cache is not None:
            self.prefix_cache.store(prompt, cache[: len(self.model.layers)])

        return GenerationResult(
            tokens=produced,
            prefill_tokens=len(remaining),
            cached_tokens=reused,
            time_to_first_token=first_token_time,
            total_seconds=time.perf_counter() - started,
        )

    def generate_batch(self, prompts, max_tokens=16):
        return [self.generate(prompt, max_tokens) for prompt in prompts]

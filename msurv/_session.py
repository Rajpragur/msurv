"""Single-process generation with a bounded cache of reusable prompt prefixes."""

import time
from collections import OrderedDict
from dataclasses import dataclass
from operator import index

import mlx.core as mx

from msurv.engine import LayerCache


@dataclass(frozen=True)
class _Completion:
    tokens: tuple[int, ...]
    cached_tokens: int
    cache_status: str
    time_to_first_token: float
    total_seconds: float


@dataclass
class _Entry:
    layers: tuple[LayerCache, ...]
    payload_bytes: int


class _PrefixStore:
    def __init__(self, capacity_bytes):
        self.capacity_bytes = index(capacity_bytes)
        if self.capacity_bytes < 0:
            raise ValueError("cache capacity must be nonnegative")
        self._entries: OrderedDict[tuple[int, ...], _Entry] = OrderedDict()
        self.payload_bytes = 0
        self.evictions = 0

    def get(self, prefix):
        entry = self._entries.get(prefix)
        if entry is None:
            return None
        self._entries.move_to_end(prefix)
        # Appends replace arrays on these request-local handles. The saved
        # arrays remain shared and are never changed by a continuation.
        return [layer.clone() for layer in entry.layers]

    def put(self, prefix, layers):
        size = sum(layer.keys.nbytes + layer.values.nbytes for layer in layers)
        if size > self.capacity_bytes:
            return False
        if (previous := self._entries.pop(prefix, None)) is not None:
            self.payload_bytes -= previous.payload_bytes
        while self.payload_bytes + size > self.capacity_bytes:
            _, oldest = self._entries.popitem(last=False)
            self.payload_bytes -= oldest.payload_bytes
            self.evictions += 1
        self._entries[prefix] = _Entry(tuple(layer.clone() for layer in layers), size)
        self.payload_bytes += size
        return True


class _PromptSession:
    """Reuse exact prefix token IDs with one model and sequential requests."""

    def __init__(self, model, *, capacity_bytes):
        self.model = model
        self.store = _PrefixStore(capacity_bytes)
        config = model.config
        self._kv_bytes_per_token = (
            2 * len(model.layers) * config.kv_heads * config.head_dim * model.embedding.itemsize
        )

    def generate(self, prefix, suffix, *, max_tokens):
        prefix = tuple(index(token) for token in prefix)
        suffix = tuple(index(token) for token in suffix)
        max_tokens = index(max_tokens)
        if not suffix or max_tokens < 1:
            raise ValueError("a request needs a nonempty suffix and at least one generated token")
        config = self.model.config
        if len(prefix) + len(suffix) + max_tokens - 1 > config.context:
            raise ValueError("request exceeds the model context")
        if any(token < 0 or token >= config.vocab for part in (prefix, suffix) for token in part):
            raise ValueError("request contains a token ID outside the vocabulary")

        started = time.perf_counter()
        status = "bypass"
        cached = 0
        if prefix and len(prefix) * self._kv_bytes_per_token <= self.store.capacity_bytes:
            states = self.store.get(prefix)
            if states is None:
                status = "miss"
                states = self.model._prefill_cache(prefix)
                self.store.put(prefix, states)
            else:
                status = "hit"
                cached = len(prefix)
            remaining = suffix
        else:
            states = self.model.new_cache()
            remaining = prefix + suffix

        logits = self.model.forward(remaining, states, last_only=True)
        token = int(mx.argmax(logits[0]).item())
        first = time.perf_counter()
        generated = [token]
        for _ in range(max_tokens - 1):
            logits = self.model.forward([token], states, last_only=True)
            token = int(mx.argmax(logits[0]).item())
            generated.append(token)
        return _Completion(tuple(generated), cached, status, first - started, time.perf_counter() - started)

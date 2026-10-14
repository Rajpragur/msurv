"""Local inference for the tied-embedding Llama architecture used by SmolLM2."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from msurv import kernels
from msurv.engine import LayerCache


@dataclass(frozen=True)
class _Config:
    width: int
    vocab: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    context: int
    norm_eps: float
    rope_theta: float

    @classmethod
    def read(cls, path):
        raw = json.loads(path.read_text())
        if (
            raw.get("model_type") != "llama"
            or raw.get("hidden_act") != "silu"
            or not raw.get("tie_word_embeddings")
            or raw.get("attention_bias")
            or raw.get("mlp_bias")
            or raw.get("rope_scaling") is not None
        ):
            raise ValueError("expected a tied-embedding Llama checkpoint with standard RoPE and SiLU")
        width, heads = raw["hidden_size"], raw["num_attention_heads"]
        kv_heads = raw.get("num_key_value_heads", heads)
        if heads < 1 or kv_heads < 1 or heads % kv_heads or width % heads:
            raise ValueError("invalid attention dimensions")
        head_dim = raw.get("head_dim", width // heads)
        if head_dim < 2 or head_dim % 2 or head_dim * heads != width:
            raise ValueError("unsupported head width for rotary attention")
        return cls(
            width, raw["vocab_size"], raw["num_hidden_layers"], heads, kv_heads, head_dim,
            raw["intermediate_size"], raw["max_position_embeddings"],
            raw["rms_norm_eps"], raw["rope_theta"],
        )


def _tensor(weights, name, shape):
    if name not in weights or weights[name].shape != shape:
        raise ValueError(f"checkpoint tensor {name!r} must have shape {shape}")
    return weights[name].astype(mx.float32)


class _Layer:
    def __init__(self, config, weights, index):
        self.config = config
        width, ffn = config.width, config.ffn
        kv_width = config.kv_heads * config.head_dim
        prefix = f"model.layers.{index}."

        def weight(name, shape):
            return _tensor(weights, prefix + name + ".weight", shape)

        self.input_norm = weight("input_layernorm", (width,))
        self.post_norm = weight("post_attention_layernorm", (width,))
        self.query = weight("self_attn.q_proj", (width, width))
        self.key = weight("self_attn.k_proj", (kv_width, width))
        self.value = weight("self_attn.v_proj", (kv_width, width))
        self.output = weight("self_attn.o_proj", (width, width))
        self.gate = weight("mlp.gate_proj", (ffn, width))
        self.up = weight("mlp.up_proj", (ffn, width))
        self.down = weight("mlp.down_proj", (width, ffn))

    def _attention(self, query, keys, values):
        count = query.shape[1]
        # MLX handles grouped heads and applies its causal mask at the right edge
        # of the KV sequence, so a multi-token append can see the cached prefix.
        context = mx.fast.scaled_dot_product_attention(
            query[None, ...],
            keys.transpose(1, 0, 2)[None, ...],
            values.transpose(1, 0, 2)[None, ...],
            scale=1 / math.sqrt(self.config.head_dim),
            mask="causal" if count > 1 else None,
        )
        return context[0].transpose(1, 0, 2).reshape(count, self.config.width)

    def __call__(self, x, cache):
        c = self.config
        count = x.shape[0]
        normed = kernels.rms_norm(x, self.input_norm, c.norm_eps)
        query = (normed @ self.query.T).reshape(count, c.heads, c.head_dim).transpose(1, 0, 2)
        keys = (normed @ self.key.T).reshape(count, c.kv_heads, c.head_dim).transpose(1, 0, 2)
        values = (normed @ self.value.T).reshape(count, c.kv_heads, c.head_dim)
        offset = cache.length if cache is not None else 0
        query = kernels._rope_at_offset(query, c.rope_theta, offset)
        keys = kernels._rope_at_offset(keys, c.rope_theta, offset).transpose(1, 0, 2)
        if cache is not None:
            keys, values = cache.extend(keys, values)

        x = x + self._attention(query, keys, values) @ self.output.T
        normed = kernels.rms_norm(x, self.post_norm, c.norm_eps)
        gate = kernels.silu_gate(normed @ self.gate.T, normed @ self.up.T)
        return x + gate @ self.down.T


class _Llama:
    def __init__(self, config, weights):
        self.config = config
        self.embedding = _tensor(weights, "model.embed_tokens.weight", (config.vocab, config.width))
        self.norm = _tensor(weights, "model.norm.weight", (config.width,))
        self.layers = [_Layer(config, weights, i) for i in range(config.layers)]
        mx.eval(self.embedding, self.norm)
        for layer in self.layers:
            mx.eval(*(value for value in vars(layer).values() if isinstance(value, mx.array)))

    def new_cache(self):
        return [LayerCache() for _ in self.layers]

    def _hidden(self, tokens, cache):
        ids = mx.array(tokens, dtype=mx.int32)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("expected a nonempty sequence of token IDs")
        offset = cache[0].length if cache is not None else 0
        if ids.size + offset > self.config.context:
            raise ValueError("sequence exceeds the checkpoint context length")
        x = self.embedding[ids]
        for i, layer in enumerate(self.layers):
            x = layer(x, cache[i] if cache is not None else None)
        return x

    def _prefill_cache(self, tokens):
        cache = self.new_cache()
        self._hidden(tokens, cache)
        # Materialize only the layer state retained for future requests.
        mx.eval(*(array for layer in cache for array in (layer.keys, layer.values)))
        return cache

    def forward(self, tokens, cache=None, *, last_only=False):
        x = self._hidden(tokens, cache)
        if last_only:
            x = x[-1:]
        return kernels.rms_norm(x, self.norm, self.config.norm_eps) @ self.embedding.T


def _load_checkpoint(directory):
    """Load a local single-file checkpoint and keep arithmetic in float32."""
    directory = Path(directory)
    config = _Config.read(directory / "config.json")
    return _Llama(config, mx.load(str(directory / "model.safetensors")))

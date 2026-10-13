"""Check the pinned checkpoint against MLX-LM and measure native int8 matvec error."""

import argparse
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from bench.checkpoint import MODEL_DIR, REPO, REVISION, verify
from msurv import kernels
from msurv._llama import _load_checkpoint
from msurv.engine import Engine
from msurv.quantized import QuantizedLinear

CASES = (
    ("In a small village by the sea, a fisherman named Arun", " woke before sunrise and walked to the harbor with his old wooden boat."),
    ("def count_words(text):\n    counts = {}\n", "    for word in text.split():\n        counts[word] = counts.get(word, 0) + 1\n    return counts\n"),
    ("The moon appears to change shape over the course of a month because", " we see different portions of the side illuminated by the sun."),
)
GENERATED = 16
MAX_LOGIT_ERROR = 0.01
MAX_NLL_ERROR = 0.001
MAX_INT8_RELATIVE_L2 = 0.02


def load_reference(directory):
    model, _ = load_model(directory, lazy=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    return model


def reference_greedy(model, prompt):
    cache = make_prompt_cache(model)
    ids = prompt
    generated = []
    for _ in range(GENERATED):
        hidden = model.model(mx.array(ids, dtype=mx.int32)[None, :], cache)
        logits = model.model.embed_tokens.as_linear(hidden[:, -1:])
        token = int(mx.argmax(logits[0, 0]).item())
        generated.append(token)
        ids = [token]
    return generated


def chunks_forward(model, ids, split):
    cache = model.new_cache()
    return mx.concatenate([
        model.forward(ids[:split], cache),
        model.forward(ids[split:split + 3], cache),
        *(model.forward([token], cache) for token in ids[split + 3:]),
    ])


def average_nll(logits, ids):
    next_token = mx.array(ids[1:], dtype=mx.int32)[:, None]
    correct = mx.take_along_axis(logits[:-1], next_token, axis=-1).squeeze(-1)
    return float(mx.mean(mx.logsumexp(logits[:-1], axis=-1) - correct).item())


def compare(model, reference, tokenizer, prompt, continuation):
    ids = tokenizer.encode(prompt + continuation, add_special_tokens=False).ids
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    reference_logits = reference(mx.array(ids, dtype=mx.int32)[None])[0]
    full = model.forward(ids)
    chunked = chunks_forward(model, ids, len(prompt_ids) - 2)
    chunks_against_reference = float(mx.max(mx.abs(chunked - reference_logits)).item())
    full_against_reference = float(mx.max(mx.abs(full - reference_logits)).item())
    chunks_against_full = float(mx.max(mx.abs(chunked - full)).item())
    nll = average_nll(chunked, ids)
    reference_nll = average_nll(reference_logits, ids)
    reference_tokens = reference_greedy(reference, prompt_ids)
    engine = Engine(model, use_prefix_cache=True)
    engine.generate(prompt_ids[:-1], max_tokens=2)
    result = engine.generate(prompt_ids, max_tokens=GENERATED)
    matches = sum(actual == expected for actual, expected in zip(result.tokens, reference_tokens))
    return {
        "prompt": prompt, "prompt_ids": prompt_ids, "teacher_forced_ids": ids,
        "reused_prompt_tokens": result.cached_tokens,
        "generated_ids_msurv": result.tokens, "generated_ids_mlx": reference_tokens,
        "greedy_matches": matches,
        "max_abs_logit_error_cached_vs_mlx": chunks_against_reference,
        "max_abs_logit_error_full_vs_mlx": full_against_reference,
        "max_abs_logit_error_cached_vs_full": chunks_against_full,
        "teacher_forced_nll_msurv": nll, "teacher_forced_nll_mlx": reference_nll,
        "teacher_forced_perplexity_msurv": math.exp(nll),
        "teacher_forced_perplexity_mlx": math.exp(reference_nll),
    }


def quantization_error(model, first_token):
    layer = model.layers[0]
    x = kernels.rms_norm(model.embedding[[first_token]], layer.input_norm, model.config.norm_eps)[0]
    activations = np.array(x, dtype=np.float32)
    weights = np.array(layer.query, dtype=np.float32)
    reference = weights @ activations
    native = QuantizedLinear(weights)
    candidate = native(activations)
    return {
        "tensor": "model.layers.0.self_attn.q_proj.weight",
        "input_token_id": first_token,
        "float32_weight_bytes": weights.nbytes,
        "int8_weight_and_scale_bytes": native.memory_bytes,
        "relative_l2_matvec_error": float(np.linalg.norm(candidate - reference) / np.linalg.norm(reference)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    verify(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    model = _load_checkpoint(args.model_dir)
    reference = load_reference(args.model_dir)
    cases = [compare(model, reference, tokenizer, prompt, text) for prompt, text in CASES]
    quant = quantization_error(model, cases[0]["prompt_ids"][0])
    report = {
        "checkpoint": REPO, "revision": REVISION, "weight_and_cache_dtype": "float32",
        "generated_tokens_per_prompt": GENERATED, "cases": cases, "neon_int8_matvec": quant,
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    for case in cases:
        assert case["reused_prompt_tokens"] == len(case["prompt_ids"]) - 1, case
        assert case["greedy_matches"] == GENERATED, case
        for metric in ("cached_vs_mlx", "full_vs_mlx", "cached_vs_full"):
            assert case[f"max_abs_logit_error_{metric}"] < MAX_LOGIT_ERROR, case
        assert abs(case["teacher_forced_nll_msurv"] - case["teacher_forced_nll_mlx"]) < MAX_NLL_ERROR, case
    assert quant["relative_l2_matvec_error"] < MAX_INT8_RELATIVE_L2, quant
    print(encoded, end="")


if __name__ == "__main__":
    main()

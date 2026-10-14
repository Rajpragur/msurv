"""Characterize error on fixed local checkpoint fixtures and isolated int8 matvecs."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from tokenizers import Tokenizer

from bench.check_reference import load_reference
from bench.checkpoint import MODEL_DIR, REPO, REVISION, verify
from msurv._llama import _load_checkpoint
from msurv.quantized import GROUP_SIZE, QuantizedLinear

PASSAGES = {
    "prose": (
        "Library volunteers cataloged each donated book by author and condition. "
        "A volunteer could flag water damage without losing the record or publishing the book. "
        "After a second person checked the entry, the inventory system printed a shelf label. "
        "At closing time the team counted the books that still needed a review."
    ),
    "code": (
        "def collect_ready_jobs(queue, limit):\n"
        "    ready = []\n"
        "    while len(ready) < limit and queue:\n"
        "        job = queue.popleft()\n"
        "        if job.failed_attempts < job.retry_limit and job.is_ready():\n"
        "            ready.append(job.id)\n"
        "    return ready\n"
    ),
}
DEFAULT_LENGTHS = (32, 256, 1024, 2048)
CHUNK_PATTERN = (7, 31, 67)
DECODE_TAIL = 12
GREEDY_STEPS = 16
QUANT_POSITIONS = (0, 31, 127, 255)
PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


def fixture_ids(tokenizer, passage, count):
    records = []
    while True:
        records.append(f"\nRecord {len(records) + 1:04d}\n{passage}")
        ids = tokenizer.encode("".join(records), add_special_tokens=False).ids
        if len(ids) >= count:
            return ids[:count]


def path_chunks(total):
    sizes = []
    for length in cycle(CHUNK_PATTERN):
        if not total:
            return sizes
        used = min(length, total)
        sizes.append(used)
        total -= used


def cached_last_logits(model, ids, sizes):
    cache = model.new_cache()
    outputs = []
    offset = 0
    for size in sizes:
        logits = model.forward(ids[offset:offset + size], cache, last_only=True)
        mx.eval(logits)
        outputs.append(logits)
        offset += size
    return mx.concatenate(outputs)

def score_stats(values):
    values = np.asarray(values)
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def fixed_history_metrics(reference, candidate, targets, input_positions):
    error = mx.max(mx.abs(candidate - reference), axis=-1)
    top = mx.topk(reference, 2, axis=-1)
    margin = mx.abs(top[:, 0] - top[:, 1])
    base_ids = mx.argmax(reference, axis=-1)
    compared_ids = mx.argmax(candidate, axis=-1)
    target_ids = mx.array(targets, dtype=mx.int32)[:, None]

    def nll(logits):
        chosen = mx.take_along_axis(logits, target_ids, axis=-1).squeeze(-1)
        return mx.logsumexp(logits, axis=-1) - chosen

    nll_delta = nll(candidate) - nll(reference)
    matches = base_ids == compared_ids
    robust_margin = margin > 2 * error
    mx.eval(error, margin, matches, nll_delta, robust_margin)
    return {
        "positions": len(targets),
        "input_positions_zero_based": input_positions,
        "top1_matches": int(mx.sum(matches).item()),
        "top1_mismatch_positions_zero_based": np.array(input_positions)[~np.array(matches)].tolist(),
        "positions_satisfying_margin_bound": int(mx.sum(robust_margin).item()),
        "min_reference_top1_margin": float(mx.min(margin).item()),
        "per_position_max_abs_logit_delta": score_stats(error),
        "mean_nll_delta_nats": float(mx.mean(nll_delta).item()),
        "max_abs_next_token_nll_delta_nats": float(mx.max(mx.abs(nll_delta)).item()),
    }


def greedy_ids(forward, prompt, count):
    result = []
    new_ids = prompt
    for _ in range(count):
        candidate = int(mx.argmax(forward(new_ids)).item())
        result.append(candidate)
        new_ids = [candidate]
    return result


def greedy_metrics(model, reference, prompt):
    msurv_cache = model.new_cache()
    reference_cache = make_prompt_cache(reference)

    def reference_last(ids):
        hidden = reference.model(mx.array(ids, dtype=mx.int32)[None, :], reference_cache)
        return reference.model.embed_tokens.as_linear(hidden[:, -1:])[0, 0]

    expected = greedy_ids(reference_last, prompt, GREEDY_STEPS)
    got = greedy_ids(
        lambda ids: model.forward(ids, msurv_cache, last_only=True)[0],
        prompt,
        GREEDY_STEPS,
    )
    first = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), None)
    return {
        "reference_ids": expected,
        "msurv_ids": got,
        "first_divergence_step_zero_based": first,
        "common_generated_prefix": GREEDY_STEPS if first is None else first,
    }


def context_report(model, reference, ids, fixture):
    prompt, targets = ids[:-1], ids[1:]
    total = len(prompt)
    chunks = path_chunks(total)
    chunk_ends = (np.cumsum(chunks) - 1).tolist()
    last_position = [total - 1]
    tail_positions = list(range(total - DECODE_TAIL, total))
    sampled = sorted(set(chunk_ends + tail_positions))
    sample_index = {position: i for i, position in enumerate(sampled)}
    hidden = reference.model(mx.array(prompt, dtype=mx.int32)[None, :])
    reference_logits = reference.model.embed_tokens.as_linear(hidden[0, mx.array(sampled), :])
    mx.eval(reference_logits)

    def compare(logits, positions):
        oracle_indices = mx.array([sample_index[position] for position in positions])
        return fixed_history_metrics(
            reference_logits[oracle_indices], logits, [targets[p] for p in positions], positions
        )

    tail_sizes = [total - DECODE_TAIL] + [1] * DECODE_TAIL
    return {
        "fixture": fixture,
        "prompt_tokens": total,
        "input_token_ids_sha256": hashlib.sha256(json.dumps(ids).encode("ascii")).hexdigest(),
        "full_prefill": compare(model.forward(prompt, last_only=True), last_position),
        "chunked_prefill": {
            "chunk_sizes": chunks,
            **compare(cached_last_logits(model, prompt, chunks), chunk_ends),
        },
        "cached_decode_tail": {
            "prefilled_tokens": tail_sizes[0],
            **compare(cached_last_logits(model, prompt, tail_sizes)[1:], tail_positions),
        },
        "free_running_greedy": greedy_metrics(model, reference, prompt),
    }

def trained_projections(reference):
    layers = reference.model.layers
    selected = (0, len(layers) // 2, len(layers) - 1)
    projections = {}
    for index in selected:
        for path in PROJECTIONS:
            group, name = path.split(".")
            projections[f"layers.{index}.{path}"] = getattr(getattr(layers[index], group), name)
    return projections


def capture_projection_inputs(reference, projections, sequences):
    names = {id(layer): name for name, layer in projections.items()}
    captures = {name: [] for name in projections}
    original = nn.Linear.__call__
    positions = mx.array(QUANT_POSITIONS, dtype=mx.int32)

    def record(layer, x):
        if id(layer) in names:
            captures[names[id(layer)]].append(x[0, positions, :])
        return original(layer, x)

    with patch.object(nn.Linear, "__call__", record):
        for ids in sequences:
            hidden = reference.model(mx.array(ids, dtype=mx.int32)[None, :])
            mx.eval(hidden, *[history[-1] for history in captures.values()])

    return {name: np.array(mx.concatenate(history)) for name, history in captures.items()}


def quantization_metrics(weights, samples):
    native = QuantizedLinear(weights)
    matrix = native.weights.reshape(weights.shape[0], -1, GROUP_SIZE)
    scales = native.scales.reshape(weights.shape[0], -1, 1)
    dequantized = (matrix * scales).reshape(weights.shape)
    expected = samples @ weights.T
    float_dequantized = samples @ dequantized.T
    quantized = np.stack([native(sample) for sample in samples])
    denominator = np.linalg.norm(expected, axis=-1)
    if np.any(denominator == 0):
        raise ValueError("relative error is undefined for a zero reference output")
    return {
        "weight_shape": list(weights.shape),
        "activation_count": len(samples),
        "float32_weight_bytes": weights.nbytes,
        "int8_and_scale_weight_bytes": native.memory_bytes,
        "relative_l2_float_input_int8_weight": score_stats(
            np.linalg.norm(float_dequantized - expected, axis=-1) / denominator
        ),
        "relative_l2_native_int8_input_and_weight": score_stats(
            np.linalg.norm(quantized - expected, axis=-1) / denominator
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(length <= DECODE_TAIL for length in args.lengths):
        parser.error(f"context lengths must be larger than the {DECODE_TAIL}-token decode tail")
    mx.set_cache_limit(256 * 1024**2)
    verify(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    model = _load_checkpoint(args.model_dir)
    reference = load_reference(args.model_dir)
    if max(args.lengths) + GREEDY_STEPS > model.config.context:
        parser.error("context plus greedy continuation exceeds the checkpoint's context window")
    sequences = {
        name: fixture_ids(tokenizer, text, max(max(args.lengths) + 1, QUANT_POSITIONS[-1] + 1))
        for name, text in PASSAGES.items()
    }
    contexts = []
    for name, ids in sequences.items():
        for length in args.lengths:
            print(f"Analyzing {name} at {length} inputs", file=sys.stderr)
            contexts.append(context_report(model, reference, ids[:length + 1], name))
            mx.clear_cache()

    projections = trained_projections(reference)
    activations = capture_projection_inputs(
        reference, projections, [ids[:QUANT_POSITIONS[-1] + 1] for ids in sequences.values()]
    )
    report = {
        "checkpoint": REPO,
        "revision": REVISION,
        "hardware": platform.machine(),
        "macos": platform.mac_ver()[0],
        "mlx": importlib.metadata.version("mlx"),
        "mlx_lm": importlib.metadata.version("mlx-lm"),
        "weight_and_kv_dtype": "float32",
        "fixed_history_scope": (
            "Two authored fixtures. Compare only the last full-prefill position, each chunk's "
            "last position, and the final cached decode tail to keep the diagnostic memory bounded. "
            "Both engines observe the same fixed input IDs at every compared position."
        ),
        "margin_bound": (
            "If the top-1 minus top-2 reference margin is greater than twice the largest absolute "
            "logit delta at that position, the ranking at top-1 cannot change."
        ),
        "free_running_greedy_steps": GREEDY_STEPS,
        "contexts": contexts,
        "int8_isolated_matvecs": {
            "scope": (
                "Each matvec receives activations from the unquantized reference. Weight-only results "
                "are a float32 multiplication of dequantized weights; native uses quantized weights "
                "and activations. The experiment does not propagate error through transformer layers."
            ),
            "fixtures": list(sequences),
            "input_positions_zero_based": list(QUANT_POSITIONS),
            "projections": {
                name: quantization_metrics(np.array(layer.weight), activations[name])
                for name, layer in projections.items()
            },
        },
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()

"""Isolate synchronized attention time during single-request prefill."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
from tokenizers import Tokenizer

from bench.checkpoint import MODEL_DIR, verify
from bench.compare import PASSAGE
from msurv._llama import _Layer, _load_checkpoint


def profile(model, prompt, repeats):
    samples = []
    attention = _Layer._attention
    stage_seconds = []

    def measure_attention(layer, query, keys, values, offset):
        # Run the preceding lazy graph before timing attention itself.
        mx.eval(query, keys, values)
        start = time.perf_counter()
        result = attention(layer, query, keys, values, offset)
        mx.eval(result)
        stage_seconds.append(time.perf_counter() - start)
        return result

    def prefill():
        start = time.perf_counter()
        mx.eval(model.forward(prompt, model.new_cache(), last_only=True))
        return time.perf_counter() - start

    prefill()
    uninstrumented = [prefill() for _ in range(repeats)]
    with patch.object(_Layer, "_attention", measure_attention):
        prefill()
        for _ in range(repeats):
            stage_seconds.clear()
            total = prefill()
            samples.append({
                "wall_seconds": total,
                "all_attention_seconds": sum(stage_seconds),
                "layer_attention_seconds": stage_seconds.copy(),
            })
    return {
        "prompt_tokens": prompt.size,
        "normal_prefill_seconds": uninstrumented,
        "instrumented_prefill": samples,
        "median_normal_prefill_seconds": statistics.median(uninstrumented),
        "median_attention_seconds": statistics.median(x["all_attention_seconds"] for x in samples),
        "median_attention_share_instrumented": statistics.median(
            x["all_attention_seconds"] / x["wall_seconds"] for x in samples
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=(32, 1024, 2048))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    verify(args.model_dir)
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    ids = tokenizer.encode(PASSAGE, add_special_tokens=False).ids
    model = _load_checkpoint(args.model_dir)
    rows = [
        profile(model, mx.array((ids * ((count + len(ids) - 1) // len(ids)))[:count]), args.repeats)
        for count in args.lengths
    ]
    results = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "device": str(mx.default_device()), "mlx": mx.__version__,
        "note": "Stage barriers change scheduling; use the uninstrumented harness for headline timings.",
        "cases": rows,
    }
    encoded = json.dumps(results, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()

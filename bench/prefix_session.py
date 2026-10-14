"""Run or measure repeated local requests that share the same reference text."""

import argparse
import importlib.metadata
import json
import math
import statistics
import sys
from pathlib import Path

from bench.checkpoint import FILES, MODEL_DIR, REPO, REVISION, verify
from bench.compare import command_output, hardware

FIXTURE_REVISION = "6d68d3acdfc895eb5a99356ae57b69d467133d12"
QUESTIONS = (
    "Which parts of the inference path run on Metal?",
    "What is the difference between prefill and decode?",
    "How does a cached key retain its position?",
    "What can I conclude from the int8 error measurement?",
    "How can I rerun the three engine comparison?",
    "Why does llama.cpp need a GGUF file here?",
)


def prefix_ids(tokenizer, text):
    return tokenizer.encode(f"Reference text:\n{text}\n\n", add_special_tokens=False).ids


def question_ids(tokenizer, question):
    return tokenizer.encode(f"\n\nQuestion: {question.strip()}\nAnswer:", add_special_tokens=False).ids


def summarize(samples):
    def p95_ms(key):
        # Descriptive nearest-rank percentile of this fixed local workload.
        values = sorted(sample[key] * 1000 for sample in samples)
        return values[math.ceil(0.95 * len(values)) - 1]

    return {
        "median_ttft_ms": statistics.median(sample["ttft_seconds"] * 1000 for sample in samples),
        "p95_ttft_ms": p95_ms("ttft_seconds"),
        "median_total_ms": statistics.median(sample["total_seconds"] * 1000 for sample in samples),
    }


def measure(session, prefix, suffix, max_tokens):
    result = session.generate(prefix, suffix, max_tokens=max_tokens)
    return {
        "ttft_seconds": result.time_to_first_token,
        "total_seconds": result.total_seconds,
        "cached_tokens": result.cached_tokens,
        "cache_status": result.cache_status,
        "retained_kv_bytes": session.store.payload_bytes,
        "generated_ids": result.tokens,
    }


def benchmark(args, model, tokenizer):
    from msurv._session import _PromptSession

    text = command_output("git", "show", f"{FIXTURE_REVISION}:README.md")
    prefix = prefix_ids(tokenizer, text)[:args.prefix_tokens]
    suffixes = [question_ids(tokenizer, q) for q in QUESTIONS]
    capacity = args.cache_mib * 1024**2
    direct = _PromptSession(model, capacity_bytes=0)
    reused = _PromptSession(model, capacity_bytes=capacity)
    seed_question = question_ids(tokenizer, "Summarize what this project does.")
    direct.generate(prefix, seed_question, max_tokens=2)
    seed = reused.generate(prefix, seed_question, max_tokens=2)
    if seed.cache_status == "bypass":
        raise SystemExit("prefix exceeds the cache budget; increase --cache-mib or shorten --prefix-tokens")
    for suffix in suffixes:
        for session in (direct, reused):
            session.generate(prefix, suffix, max_tokens=2)

    pairs = []
    for i in range(args.repeats):
        for j, suffix in enumerate(suffixes):
            sessions = [("no_cache", direct), ("prefix_hit", reused)]
            if (i + j) % 2:
                sessions.reverse()
            pair = {"repeat": i + 1, "question_index": j, "order": [name for name, _ in sessions]}
            for name, session in sessions:
                pair[name] = measure(session, prefix, suffix, args.tokens)
            pairs.append(pair)

    # Charge first-use cost separately. Each sample starts with an empty store.
    misses = [
        measure(_PromptSession(model, capacity_bytes=capacity), prefix, suffix, args.tokens)
        for suffix in suffixes
    ]
    matched = sum(pair["no_cache"]["generated_ids"] == pair["prefix_hit"]["generated_ids"]
                  for pair in pairs)
    matched_misses = sum(
        sample["generated_ids"] == pairs[i]["no_cache"]["generated_ids"]
        for i, sample in enumerate(misses)
    )
    report = {
        "checkpoint": REPO,
        "revision": REVISION,
        "checkpoint_weights_sha256": FILES["model.safetensors"],
        "git_head": command_output("git", "rev-parse", "HEAD"),
        "git_dirty": bool(command_output("git", "status", "--porcelain", "--untracked-files=no")),
        "argv": [sys.executable, "-m", "bench.prefix_session", *sys.argv[1:]],
        "hardware": hardware(),
        "mlx_version": importlib.metadata.version("mlx"),
        "timing": (
            "Wall time from validated token IDs to greedy first token, with the model loaded. "
            "Each timed pair uses identical IDs and alternates cache-off and hit order. Both "
            "paths warm up on each question; first-use samples start with empty stores."
        ),
        "precision": "float32 weights and KV",
        "workload": "Different questions over the same repository notes, in one local process.",
        "fixture": f"{FIXTURE_REVISION}:README.md",
        "prefix_ids": prefix,
        "questions": [{"text": q, "suffix_ids": s} for q, s in zip(QUESTIONS, suffixes)],
        "generated_tokens": args.tokens,
        "capacity_bytes": capacity,
        "retained_kv_bytes": reused.store.payload_bytes,
        "full_sequence_matches": matched,
        "first_use_sequence_matches": matched_misses,
        "paired_requests": len(pairs),
        "summary": {
            **{name: summarize([pair[name] for pair in pairs]) for name in ("no_cache", "prefix_hit")},
            "first_use": summarize(misses),
        },
        "samples": pairs,
        "first_use_samples": misses,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if matched != len(pairs) or matched_misses != len(misses):
        raise SystemExit("generated IDs differed; inspect the saved samples")
    if any(pair["prefix_hit"]["cache_status"] != "hit" for pair in pairs):
        raise SystemExit("prefix did not fit in the configured cache; inspect the saved samples")
    print(json.dumps(report["summary"], indent=2))


def demo(args, model, tokenizer, context):
    from msurv._session import _PromptSession

    session = _PromptSession(model, capacity_bytes=args.cache_mib * 1024**2)
    prefix = prefix_ids(tokenizer, context)
    for question in args.question:
        result = session.generate(prefix, question_ids(tokenizer, question), max_tokens=args.tokens)
        print(question)
        print(tokenizer.decode(list(result.tokens)).strip())
        print(f"{result.cache_status}: {result.cached_tokens} tokens reused, "
              f"{result.time_to_first_token * 1000:.1f} ms to first token\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--context", type=Path, help="run the local demo with this text file")
    parser.add_argument("--question", action="append", help="question for demo; repeat for multiple requests")
    parser.add_argument("--tokens", type=int, default=12)
    parser.add_argument("--cache-mib", type=int, default=64)
    parser.add_argument("--prefix-tokens", type=int, default=1024, help="limit benchmark fixture prefix")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("bench/results/prefix-session.json"))
    args = parser.parse_args()
    if args.tokens < 1 or args.repeats < 1 or args.prefix_tokens < 1 or args.cache_mib < 0:
        parser.error("token and repeat counts must be positive, and cache capacity must be nonnegative")
    if bool(args.context) != bool(args.question) or any(not q.strip() for q in args.question or []):
        parser.error("the demo needs a context file and one or more nonempty questions")
    directory = args.model_dir.expanduser().resolve()
    try:
        verify(directory)
        context = args.context.read_text(encoding="utf-8") if args.context is not None else None
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    from tokenizers import Tokenizer

    from msurv._llama import _load_checkpoint

    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    model = _load_checkpoint(directory)
    if context is None:
        benchmark(args, model, tokenizer)
    else:
        try:
            demo(args, model, tokenizer, context)
        except ValueError as error:
            parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()

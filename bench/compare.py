"""Measure the same prompt IDs and float32 weights across msurv, MLX-LM and llama.cpp."""

import argparse
import importlib.metadata
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench.checkpoint import MODEL_DIR, REPO, REVISION, sha256, verify

ROOT = Path(__file__).resolve().parent.parent
ENGINES = ("msurv", "mlx-lm", "llama.cpp")
PASSAGE = (
    "The lighthouse keeper wrote each evening in a small book. She recorded the wind, "
    "the color of the water, and the time at which the first ship appeared. One night "
    "a storm cut the power. The keeper climbed the stairs and found an old oil lamp "
    "in the cupboard. When the light came back, the ships were still there.\n"
)


def worker(engine, directory, ids, count):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("the matched backend benchmark requires Metal")
    mx.set_default_device(mx.gpu)
    if engine == "msurv":
        from msurv._llama import _load_checkpoint

        model = _load_checkpoint(directory)

        def forward(tokens, cache):
            return model.forward(tokens, cache, last_only=True)[0]

        new_cache = model.new_cache
    else:
        from mlx_lm.models.cache import make_prompt_cache

        from bench.check_reference import load_reference

        model = load_reference(directory)

        def forward(tokens, cache):
            hidden = model.model(tokens[None, :], cache)
            return model.model.embed_tokens.as_linear(hidden[:, -1:])[0, 0]

        def new_cache():
            return make_prompt_cache(model)

    prompt = mx.array(ids, dtype=mx.int32)

    def run(tokens_to_generate):
        cache = new_cache()
        start = time.perf_counter()
        logits = forward(prompt, cache)
        mx.eval(logits)
        prefetched = time.perf_counter()
        token = int(mx.argmax(logits).item())
        first = time.perf_counter()
        produced = [token]
        for _ in range(tokens_to_generate - 1):
            logits = forward(mx.array([token], dtype=mx.int32), cache)
            token = int(mx.argmax(logits).item())
            produced.append(token)
        end = time.perf_counter()
        return {
            "prefill_seconds": prefetched - start,
            "ttft_seconds": first - start,
            "decode_seconds": end - first,
            "generated_ids": produced,
        }

    run(2)
    print(json.dumps(run(count)))


def command_output(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def build_runner(destination):
    llama = Path(command_output("brew", "--prefix", "llama.cpp"))
    ggml = Path(command_output("brew", "--prefix", "ggml"))
    command = [
        "xcrun", "clang++", "-std=c++20", "-O3", "-Wall", "-Wextra",
        "-I", str(llama / "include"), "-I", str(ggml / "include"),
        str(ROOT / "bench/llama_runner.cpp"), "-L", str(llama / "lib"),
        "-Wl,-rpath," + str(llama / "lib"), "-lllama", "-o", str(destination),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return command


def memory(stderr, key):
    found = re.search(rf"^\s*(\d+)\s+{key}\s*$", stderr, flags=re.MULTILINE)
    if found is None:
        raise RuntimeError(f"macOS time(1) did not report {key}:\n{stderr}")
    return int(found.group(1))


def run_engine(engine, arguments, ids, case, iteration):
    command = ["/usr/bin/time", "-l", *arguments]
    input_text = " ".join(map(str, ids)) + "\n"
    result = subprocess.run(
        command, input=input_text, capture_output=True, cwd=ROOT, text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
    )
    if result.returncode:
        raise RuntimeError(f"{engine} failed for {case}:\n{result.stderr}\n{result.stdout}")
    measured = json.loads(result.stdout)
    count = len(measured["generated_ids"])
    gpu_log = []
    if engine == "llama.cpp":
        gpu_log = [line.strip() for line in result.stderr.splitlines()
                   if re.search(r"Metal|offloaded \d+/\d+ layers|K \(f32\)|V \(f32\)", line)]
        if not any("Metal" in line for line in gpu_log):
            raise RuntimeError("llama.cpp did not report a Metal device")
        offload = re.search(r"offloaded (\d+)/(\d+) layers", result.stderr)
        if offload is None or offload.group(1) != offload.group(2):
            raise RuntimeError("llama.cpp did not offload all layers to Metal")
    return {
        "engine": engine, "case": case, "run": iteration, "argv": command,
        **measured, "prompt_tokens": len(ids), "generated_tokens": count,
        "prefill_tok_s": len(ids) / measured["prefill_seconds"],
        "decode_tok_s": (count - 1) / measured["decode_seconds"],
        "ttft_ms": measured["ttft_seconds"] * 1000,
        "peak_rss_bytes": memory(result.stderr, "maximum resident set size"),
        "peak_footprint_bytes": memory(result.stderr, "peak memory footprint"),
        "llama_backend_log": gpu_log,
    }


def summarize(runs, prompts, engines):
    summary = []
    for case in prompts:
        baseline = next((x for x in runs if x["case"] == case and x["engine"] == "mlx-lm"), None)
        for engine in engines:
            records = [x for x in runs if x["case"] == case and x["engine"] == engine]
            metrics = ("prefill_tok_s", "decode_tok_s", "ttft_ms", "peak_rss_bytes", "peak_footprint_bytes")
            summary.append({
                "case": case, "engine": engine, "runs": len(records),
                "median": {key: statistics.median(x[key] for x in records) for key in metrics},
                "token_matches_vs_mlx": [
                    sum(a == b for a, b in zip(x["generated_ids"], baseline["generated_ids"]))
                    for x in records
                ] if baseline else None,
            })
    return summary


def hardware():
    def sysctl(name):
        return command_output("sysctl", "-n", name)

    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "model_identifier": sysctl("hw.model"),
        "cpu_cores": int(sysctl("hw.ncpu")),
        "memory_bytes": int(sysctl("hw.memsize")),
        "machine": platform.machine(),
        "macos": command_output("sw_vers", "-productVersion"),
        "macos_build": command_output("sw_vers", "-buildVersion"),
        "power": command_output("pmset", "-g", "batt").splitlines()[0],
        "power_profiles": command_output("pmset", "-g", "custom"),
    }


def benchmark(args):
    from tokenizers import Tokenizer

    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("this benchmark requires Apple silicon and macOS")
    if args.repeats < 1 or args.tokens < 2 or not 0 < args.short < args.long:
        raise SystemExit("require positive short < long, at least two generated tokens and one run")
    verify(args.model_dir)
    if "llama.cpp" in args.engines and not args.gguf.is_file():
        raise SystemExit(f"GGUF file not found: {args.gguf}")

    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    passage_ids = tokenizer.encode(PASSAGE, add_special_tokens=False).ids
    ids = passage_ids * ((args.long + len(passage_ids) - 1) // len(passage_ids))
    prompts = {"short": ids[:args.short], "long": ids[:args.long]}
    report = {
        "schema": 1, "checkpoint": REPO, "revision": REVISION,
        "weights_sha256": sha256(args.model_dir / "model.safetensors"),
        "precision": "float32 weights and KV cache; no end-to-end quantization",
        "hardware": hardware(), "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "tokenizers")},
        "git_head": command_output("git", "rev-parse", "HEAD"),
        "git_dirty": bool(command_output("git", "status", "--porcelain", "--untracked-files=no")),
        "argv": [sys.executable, "-m", "bench.compare", *sys.argv[1:]],
        "run_environment": {"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
        "prompt_token_ids": prompts, "requested_generated_tokens": args.tokens,
        "warmup": "same prompt and two generated tokens, then fresh KV cache",
        "timing": {
            "prefill": "prompt evaluation to synchronized next-token logits",
            "ttft": "prefill plus greedy selection of first token",
            "decode": "remaining greedy tokens divided by the time after first token",
            "memory": "macOS time -l process high-water marks, including load and warmup",
        },
        "runs": [],
    }
    with tempfile.TemporaryDirectory(prefix="msurv-bench-") as tmp:
        runner = Path(tmp) / "llama_runner"
        if "llama.cpp" in args.engines:
            report["gguf_sha256"] = sha256(args.gguf)
            report["versions"]["llama.cpp"] = subprocess.check_output(
                ["llama-cli", "--version"], text=True, stderr=subprocess.STDOUT,
            ).strip()
            report["compile_argv"] = build_runner(runner)
        for case, prompt in prompts.items():
            for i in range(args.repeats):
                order = args.engines[i % len(args.engines):] + args.engines[:i % len(args.engines)]
                for engine in order:
                    if engine == "llama.cpp":
                        command = [str(runner), str(args.gguf), str(args.tokens)]
                    else:
                        command = [sys.executable, "-m", "bench.compare", "--worker", engine,
                                   "--model-dir", str(args.model_dir), "--tokens", str(args.tokens)]
                    result = run_engine(engine, command, prompt, case, i + 1)
                    if result["generated_tokens"] != args.tokens:
                        raise RuntimeError(f"{engine} generated fewer tokens than requested")
                    report["runs"].append(result)
                    print(f"{case} {i + 1}/{args.repeats} {engine}: "
                          f"{result['decode_tok_s']:.2f} decode tok/s", file=sys.stderr)
    report["summary"] = summarize(report["runs"], prompts, args.engines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--short", type=int, default=32)
    parser.add_argument("--long", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    parser.add_argument("--output", type=Path, default=Path("bench/results/checkpoint.json"))
    parser.add_argument("--worker", choices=ENGINES[:2], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model_dir = args.model_dir.expanduser().resolve()
    if args.worker:
        worker(args.worker, args.model_dir, [int(token) for token in sys.stdin.read().split()], args.tokens)
    else:
        args.gguf = (args.gguf or args.model_dir / "model-f32.gguf").expanduser().resolve()
        benchmark(args)


if __name__ == "__main__":
    main()

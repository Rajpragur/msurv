# msurv

A local inference engine for Apple silicon. When an app asks several questions
about the same repo README, the document is identical across prompts. msurv
keeps the document's attention keys and values (KV) so each new question can
skip recomputing that prefix.

On an Apple M4, this cut median time to first token from **144.48 ms to 15.23 ms**
for repeated questions over a 1,024-token prefix. All **30/30 paired requests**
produced identical 12-token greedy continuations. [Raw timings and token IDs](bench/results/prefix-m4.json)

## Try it locally

Run these commands from a Git checkout on Apple silicon with macOS 27,
Python 3.12, CMake and the Xcode command line tools.

```sh
make setup PYTHON=python3.12
.venv/bin/python -m bench.checkpoint
.venv/bin/python -m bench.prefix_session --context README.md --cache-mib 128 \
  --question 'What is the cache budget?' \
  --question 'When does reuse help?'
```

The checkpoint command downloads and verifies the pinned SmolLM2-135M files in
`~/.cache/msurv`. Both demo questions run locally in one process with a shared
prefix. The first prints `miss` and the second prints `hit`, along with the
number of reused tokens and time to first token. The demo uses the full file.
Its short base-model completions are for exercising the inference path. The
benchmark measures latency and greedy output parity. Answer accuracy is
outside its scope. [Checkpoint revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)

## Repeated-document benchmark

```sh
.venv/bin/python -m bench.prefix_session --output /tmp/msurv-prefix.json
```

The harness takes 1,024 prefix tokens from a version of this README pinned in
Git history and appends one of six distinct questions. Each of the 30 pairs
uses identical input IDs with the cache disabled and with a warm prefix hit,
alternating which runs first. Both paths use the same loaded SmolLM2-135M checkpoint,
float32 weights and KV, and generate 12 greedy IDs. Time to first token (TTFT)
starts after tokenization and input validation and ends at greedy token
selection. The run used MLX 0.32.5 on an Apple M4 with 16 GiB on AC power.
[Benchmark harness](bench/prefix_session.py) · [Run metadata and samples](bench/results/prefix-m4.json)

| Cache state | Requests | Median TTFT | p95 TTFT | Median time for 12 IDs |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 30 | 144.48 ms | 157.19 ms | 260.90 ms |
| Warm hit | 30 | 15.23 ms | 17.31 ms | 128.89 ms |
| First use (empty store) | 6 | 155.18 ms | 187.51 ms | 275.45 ms |

Each first-use sample includes prefill and cache admission with the model
already loaded. All six first-use sequences also matched the cache-disabled
outputs. The table uses nearest-rank p95. With six samples it is the maximum. The saved prefix occupied **45 MiB of KV tensor payload** under a
**64 MiB** budget. That budget applies to retained KV payload only. The model,
MLX allocations and request-local KV also contribute to process memory.

## How reuse works

```text
Reference IDs ──→ prefill on miss ──→ per-layer prefix KV (bounded LRU)
                                            │
Question IDs ──→ embeddings → Q/K/V → RoPE + grouped attention
                                              ↓
                              feed-forward block → vocabulary logits → greedy ID
                                                                    ↳ next decode step
```

- Each cache key is the exact tuple of token IDs in the supplied prefix. The
  first request materializes the per-layer keys and values and saves them.
  A hit skips prefix prefill and the new question still attends to the cached
  prefix. Question and generated-token state live only for the current request.
- Requests get their own cache handles pointing to the saved arrays. Appending
  replaces the arrays on those handles, so the next question starts with the
  original prefix. Rotary position embeddings (RoPE) rotate queries and keys
  by token position so attention can encode relative order. New queries and
  keys start at the cached length.
- Least-recently-used entries are evicted to stay within the KV byte budget.
  Prefixes that exceed the budget run through ordinary prefill and leave
  existing entries in the cache. The session is private to one loaded model
  and handles requests sequentially.
  [Session implementation](msurv/_session.py) · [Reuse and eviction tests](tests/test_prompt_session.py)

The transformer runs MLX matrix multiplications and fused grouped-query
attention on Metal, with custom Metal kernels for RMSNorm, RoPE and SiLU
gating. Grouped-query attention shares KV heads and fused attention avoids
materializing the full score matrix during prefill. The supported checkpoint
uses tied embeddings and the SmolLM2 Llama layout. The current KV cache grows by
concatenation, which copies earlier state during long decode.
[Checkpoint inference](msurv/_llama.py) · [Metal kernels](msurv/kernels.py)

## Correctness and numerical error

```sh
make test
.venv/bin/python -m bench.analyze_errors --output /tmp/msurv-errors.json
```

`make test` runs the C++ and Python suites and compares a trained checkpoint
against MLX-LM. The error study matched **128/128** freely generated greedy IDs
and **306/306** sampled top-1 decisions with fixed histories on two fixtures
with prompts up to 2,048 tokens. It measures logit and next-token loss deltas
across full prefill, chunked prefill and cached decode. The comparisons cover
one checkpoint and a fixed set of inputs. [Error study](bench/results/error-analysis.json)

A separate C++ library implements groupwise int8 and int4 matvecs with ARM
NEON. The Python int8 wrapper validates vector shape before calling C++ and
allocates scratch per call. Across 21 trained projections and eight sampled
activations per projection, the peak relative L2 error was **8.346%** on a
value projection in layer 29. These measurements isolate matvec error. The
checkpoint generation path uses float32 throughout. [Projection results](bench/results/error-analysis.json) · [Native wrapper](msurv/quantized.py)

## Fresh-cache engine comparison

This separate run used an Apple M4 with 16 GiB, macOS 27.0 (26A5378j), on
battery. Each engine used the same pinned checkpoint, float32 weights and KV,
identical prompt IDs and 32 greedy tokens. Each of the five runs per row loaded
and warmed the model in a fresh process, then timed with a fresh KV cache.
Prefill ends at first-token logits, TTFT at greedy selection of the first ID,
and decode covers the remaining 31 IDs. Peak process footprint includes model
load and warmup. All engines returned the same greedy IDs for these prompts.
[Versions, commands and samples](bench/results/after.json)

| Prompt tokens | Engine | Prefill tok/s | Decode tok/s | TTFT ms | Peak process footprint GiB |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 32 | msurv | 2,491.17 | 112.78 | 13.56 | 0.88 |
| 32 | mlx-lm | 1,871.81 | 113.65 | 17.36 | 0.89 |
| 32 | llama.cpp | 2,338.90 | 112.64 | 13.70 | 0.79 |
| 1,024 | msurv | 7,235.35 | 91.90 | 141.96 | 2.01 |
| 1,024 | mlx-lm | 7,571.02 | 114.31 | 135.62 | 1.74 |
| 1,024 | llama.cpp | 7,236.77 | 66.32 | 141.52 | 0.85 |

On the 1,024-token prompt, switching msurv to MLX's fused attention moved
median prefill from 4,568.45 to 7,235.35 tok/s and median TTFT from 224.61 to
141.96 ms. Median decode moved from 94.74 to 91.90 tok/s.
[Baseline runs](bench/results/before.json) · [Attention profile](bench/results/profile-after.json)

With Homebrew's `llama.cpp` installed, run `make model` to prepare the matching
float32 GGUF using the pinned converter, then `make benchmark` to run all three
engines. GGUF packages the same weights and tokenizer metadata for llama.cpp.
The harness verifies the GGUF checksum and writes `bench/results/checkpoint.json`.
The raw results keep the source IDs recorded during measurement. Use the
equivalent published revisions below to reproduce those runs. From a separate
checkout and the same prepared Python environment, run `python -m bench.compare`
for the engine comparison or `python -m bench.profile_attention` for the profile.

| Experiment | Published revision |
| --- | --- |
| Unfused engine comparison | [`404101b572`](https://github.com/Rajpragur/msurv/commit/404101b572710d6083f219a325bb7d48e82df1b1) |
| Unfused attention runtime with profiler | [`f7d4361468`](https://github.com/Rajpragur/msurv/commit/f7d436146827376650ecc795ebeb539a3d1de5d4) |
| Fused engine comparison and profile | [`9169712b64`](https://github.com/Rajpragur/msurv/commit/9169712b642324fcf08000d31d75feccca721110) |
| Repeated-document benchmark runtime | [`572e716c15`](https://github.com/Rajpragur/msurv/commit/572e716c15906ec39bd08d9315d55555a628a11c) |
| Pinned README used as the prefix fixture | [`6d68d3acdf`](https://github.com/Rajpragur/msurv/commit/6d68d3acdfc895eb5a99356ae57b69d467133d12) |

The checkpoint is Apache-2.0 licensed. This repository currently has no license
file. [Checkpoint license](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)

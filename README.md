# msurv

msurv runs a local SmolLM2 checkpoint on Apple silicon. The transformer uses MLX
for matrix multiplication and attention, with custom Metal kernels for RMSNorm,
rotary position embeddings and SiLU gating. A separate C++ library uses ARM NEON
to run groupwise int8 and int4 matrix-vector products.

## Results

Median of 5 runs per row on an Apple M4, 16 GiB, macOS 27.0
(26A5378j), on battery. Every backend uses the same
[SmolLM2-135M checkpoint revision](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2),
float32 weights and KV cache, identical prompt token IDs and
32 greedy tokens. MLX 0.32.5 and MLX-LM 0.32.2
use the Metal device. llama.cpp b10090 (7347430f4) loads a locally converted
float32 GGUF and offloads all layers to Metal.

| Prompt tokens | Engine | Prefill tok/s | Decode tok/s | TTFT ms | Peak process footprint GiB |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 32 | msurv | 2,491.17 | 112.78 | 13.56 | 0.88 |
| 32 | mlx-lm | 1,871.81 | 113.65 | 17.36 | 0.89 |
| 32 | llama.cpp | 2,338.90 | 112.64 | 13.70 | 0.79 |
| 1,024 | msurv | 7,235.35 | 91.90 | 141.96 | 2.01 |
| 1,024 | mlx-lm | 7,571.02 | 114.31 | 135.62 | 1.74 |
| 1,024 | llama.cpp | 7,236.77 | 66.32 | 141.52 | 0.85 |

Each run starts a fresh process, loads the model and warms it with the same
prompt. Timing starts with a fresh KV cache and input IDs ready. **Prefill**
processes the prompt and produces first-token logits. **TTFT** ends when greedy
selection returns an ID. **Decode** counts the remaining generated IDs and
starts at the first ID. Memory is the macOS process high-water footprint and
includes load and warmup. Exact commands, token IDs, individual runs and hashes
are in [after.json](bench/results/after.json). All engines returned the same
greedy IDs on these benchmark prompts.

On the 1,024-token prompt, switching to MLX's fused attention increased median
msurv prefill from **4,568.45 to 7,235.35 tok/s**
(1.58×) and reduced TTFT from
**224.61 to 141.96 ms**. Median decode moved
from 94.74 to 91.90 tok/s.
The [baseline runs](bench/results/before.json) use the same harness.
To rerun the baseline, check out the `git_head` in `before.json` into a separate
directory and call the prepared environment's Python with
`-m bench.compare --output /tmp/msurv-before.json` from that checkout.

## Run it

On Apple silicon with macOS 27, Python 3.12, Xcode command-line tools, CMake and
Homebrew's `llama.cpp` installed:

```sh
make setup
make model
.venv/bin/python -m bench.generate "The lighthouse keeper opened a notebook and"
make benchmark
```

`make model` downloads the pinned weights and tokenizer, verifies each file with SHA-256, and converts the checkpoint outside
the repository. The comparison verifies the resulting GGUF hash as well. Skip
that target if the files are already prepared. `make test` runs the C++ and
Python suites and the trained-checkpoint comparison. `make benchmark` writes
`bench/results/checkpoint.json`. The independent original kernel benchmarks
are `.venv/bin/python bench/run.py --output /tmp/msurv-kernels.json` and
`./cpp/build/bench_quant`.

## How inference works

```text
token IDs → embeddings
           → each transformer block:
             RMSNorm → Q/K/V → RoPE on Q/K → grouped attention → residual
                                 │                    ↑
                                 └── K/V cache ───────┘
             RMSNorm → gate and up projections → SiLU gate → down projection → residual
           → final norm → tied vocabulary projection → greedy token ID
```

- **RoPE** rotates each query and key according to token position so their dot
  product depends on relative position. A cached key is already rotated. New
  queries and keys start at the cached length, including when a reused prefix
  is followed by several new input tokens.
- **KV cache** stores keys and values from earlier tokens for each layer.
  Decode saves the work of projecting those tokens again, while attention still
  reads the relevant cached entries. The synthetic engine also supports
  request-prefix reuse through a linear scan of prior prompts.
- **Grouped-query attention** lets several query heads share one key/value
  head. The cache stores only the shared heads. The fused attention path
  handles the causal mask and softmax without writing the full score matrix
  for long prefill. The [profile](bench/results/profile-before.json) and its
  [rerun](bench/results/profile-after.json) isolate the attention stage with
  GPU synchronization. Use `python -m bench.profile_attention` in the
  project environment. The synchronization changes scheduling, so the table
  uses the separate end-to-end timing harness.
- **GGUF** packages the weights and model/tokenizer metadata for llama.cpp.
  It can contain different precisions. The benchmark converts the same weights
  into float32 GGUF to hold precision constant across backends.

## Correctness and limits

On the checked-in [reference fixtures](bench/results/reference.json), msurv
matched MLX-LM on **48/48** freely generated greedy tokens.
The maximum cached-versus-reference absolute logit difference was
**0.000251770**, measured with fixed token histories. The script also
reports fixture perplexity from teacher-forced next-token loss. It checks
full prompt, chunked prefill, single-token decode and shared-prefix generation.

The separate NEON int8 experiment used the first trained query projection and
a real input activation. It measured **0.277% relative L2 matvec
error** against float32. The stored weight and scale sizes in that report
exclude activations and process memory. End-to-end inference in the benchmark
uses float32 MLX matmuls. The fused RMSNorm/SiLU sample is a standalone kernel;
the actual feed-forward block has projections between those operations.

The checkpoint path supports the local, tied-embedding Llama layout used by
SmolLM2. It handles one sequence at a time. The KV cache grows by concatenation,
so long decode copies old cache data. Prefix entries in the legacy engine have
no eviction policy. These results cover one checkpoint, one machine and two
fixed prompt lengths. They say nothing about serving concurrency or output
quality on a benchmark corpus.

The checkpoint has its own [Apache-2.0 model license](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). This repository currently has no license file.

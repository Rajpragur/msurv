# msurv

Metal GPU kernels and NEON int8 quantization for running small language models
on Apple silicon.

I started this because inference on my M4 Air was slow and I did not understand
why. Most of the advice online is written for CUDA, and the parts that matter on
a Mac (unified memory, Metal dispatch cost, the split between performance and
efficiency cores) are usually skipped. So I wrote the kernels myself and measured
every step instead of guessing.

Two halves:

- **GPU path (Metal via MLX)** for the elementwise work in a transformer block:
  RMSNorm, SiLU gating, RoPE, and a fused RMSNorm+SiLU kernel.
- **CPU path (C++ and ARM NEON)** for int8 quantization and quantized
  matrix-vector products, so weights fit in less memory and run faster.

Everything below was measured on an Apple M4, 10 cores (4 performance, 6
efficiency), 16 GB, macOS 27.0.

## Why the GPU work ended up being about dispatch count

The first thing I did after getting the kernels correct was measure the machine
rather than the kernels:

```
bare copy kernel        45.3 GB/s      practical ceiling for this dispatch path
empty kernel launch     0.1724 ms      fixed cost, paid once per dispatch
```

My RMSNorm kernel was already moving memory at roughly that copy rate. There was
no headroom left inside the kernel body, which meant writing smarter arithmetic
would have done nothing. The only thing still free was reducing the number of
dispatches.

That is why the fused RMSNorm+SiLU kernel exists. Same math, one launch instead
of two, and the intermediate tensor never goes to memory and comes back:

| Shape | Fused, 1 dispatch | 2 separate kernels | MLX op chain | Fused vs MLX |
|---|---|---|---|---|
| 512x512 | 0.44 ms | 0.46 ms | 0.62 ms | 1.42x |
| 1024x1024 | 0.56 ms | 0.71 ms | 1.17 ms | 2.08x |
| 2048x2048 | 0.99 ms | 1.52 ms | 3.67 ms | 3.46x |

Individual kernels at 2048x2048, against the MLX builtins:

| Kernel | msurv | MLX builtin | Speedup |
|---|---|---|---|
| RMSNorm | 0.85 ms | 2.15 ms | 2.53x |
| SiLU gate | 0.95 ms | 1.84 ms | 1.94x |

These use `float4` vectorised loads and SIMD-group reductions (`simd_sum`), which
removes most of the `threadgroup_barrier` calls from the reduction tree.

## Quantization on the CPU

The GPU is not always the right place to run a matvec. During single-token decode
the matrices are tall and thin, and shipping work to the GPU costs more than it
saves. So the quantization path is plain C++ with NEON intrinsics.

Weights are quantized to int8 in groups of 32 values, each group carrying its own
float scale. Two kernels:

- **fma**: widen int8 weights to float, multiply-accumulate with `vfmaq_f32`.
- **sdot**: quantize the activation vector to int8 as well, then use `vdotq_s32`,
  which multiplies four int8 pairs and accumulates into int32 in one instruction.

| Shape | float32 | int8 fma | int8 sdot | sdot + threads | Best speedup |
|---|---|---|---|---|---|
| 1024x1024 | 0.579 ms | 0.064 ms | 0.020 ms | 0.020 ms (1 thread) | 29.6x |
| 2048x2048 | 1.926 ms | 0.242 ms | 0.074 ms | 0.074 ms (4 threads) | 26.1x |
| 4096x4096 | 8.244 ms | 0.992 ms | 0.355 ms | 0.186 ms (10 threads) | 44.4x |

Memory drops 3.56x at every size: 64 MiB of float32 weights become 18 MiB
(int8 weights plus the float scales).

Relative error against the float32 result is 0.5% for the fma kernel and 0.8%
for sdot. sdot is slightly worse because the activations are quantized too, which
is the trade being made for the speed.

## Thread count is not just "use all the cores"

The M4 has 4 performance cores and 6 efficiency cores. Spreading a small matvec
across all 10 puts work on the slower cores and pays thread creation cost for
almost nothing:

```
1024x1024, sdot kernel
  1 thread    0.020 ms
  6 threads   0.057 ms
```

Nearly three times slower with six threads. `suggested_threads` picks the count
from the problem size: single-threaded below 2048x2048, four threads up to
4096x4096, everything above that gets all cores. That is a measured heuristic for
this machine, not a general rule.

I also had a bug here worth mentioning. My first threaded version gave every
worker its own copy of its slice of the weight matrix, so the function spent its
time in memcpy rather than arithmetic. Passing indices into the shared buffer
instead is what made threading useful at all.

## Install and build

Apple silicon and macOS. The Python side needs MLX; the C++ side needs CMake and
a compiler with NEON support, which Xcode Command Line Tools already provides.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
```

## Using it

Quantized linear layer, running on the CPU through the C++ library:

```python
import numpy as np
from msurv.quantized import QuantizedLinear

weights = np.random.randn(4096, 4096).astype(np.float32)
layer = QuantizedLinear(weights)

print(layer.memory_bytes / 1024**2)   # 18.0 MiB, down from 64.0
print(layer(np.random.randn(4096).astype(np.float32)).shape)
```

Metal kernels on their own:

```python
import mlx.core as mx
from msurv import kernels

x = mx.random.normal((2048, 2048))
weight = mx.ones((2048,))
up = mx.random.normal((2048, 2048))

kernels.rms_norm(x, weight)
kernels.fused_norm_silu(x, weight, up)
```

The KV-cache generation loop:

```python
from msurv.engine import Engine

engine = Engine()
result = engine.generate([1, 2, 3, 4], max_tokens=16)
print(result.tokens_per_second, result.cached_tokens)
```

Reusing a 64-token shared prefix drops time to first token from 2.00 ms to
1.30 ms, a 1.54x improvement. Decode runs at 1027 tokens/sec on the small test
model.

## Tests

```bash
pytest                      # 33 Python tests
./cpp/build/test_quant      # C++ tests
```

Kernels are checked against reference implementations, the naive and optimised
versions are checked against each other, non-vectorisable widths are checked to
reach the fallback path, and the prefix cache is checked to give byte-identical
output to running without it.

Two bugs the tests caught, both worth keeping in mind:

A width of 130 columns made the fallback launch 130 threads. A reduction tree
that halves a non-power-of-two thread count silently drops elements, so the
result was off by 0.077 instead of roughly 1e-7.

I also tried fusing RMSNorm and SiLU inside the feed-forward block, and every
test still passed. It was wrong: in a standard FFN the norm runs before the two
projections, so the norm and the activation are separated by matmuls and cannot
be fused there. My version applied a second normalisation. The tests passed only
because none of them pinned the FFN output. `test_norm_is_applied_before_projections`
now asserts that the wrong ordering produces a different answer.

## What this does not do yet

- No real checkpoint loading. The transformer runs on randomly initialised
  weights, so this measures the inference machinery and not output quality.
- `generate_batch` loops over prompts. There is no continuous batching where
  requests at different decode positions share a forward pass.
- Attention builds the full score matrix, so long contexts run out of memory
  before they run out of compute.
- Only int8. No 4-bit path yet.
- Benchmarked on one machine. M-series Pro, Max and Ultra chips have very
  different memory bandwidth and core counts, and the threading heuristic in
  particular will need different numbers there.

## Next

- Load GGUF checkpoints so real models can run through this
- 4-bit quantization, where compute rather than bandwidth becomes the limit
- A fused attention kernel that avoids materialising the score matrix
- Continuous batching in the engine

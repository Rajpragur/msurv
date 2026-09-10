import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx

from msurv.engine import Engine, Model, ModelConfig
from msurv import kernels


def hardware():
    def sysctl(key):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    memory = sysctl("hw.memsize")
    return {
        "chip": sysctl("machdep.cpu.brand_string"),
        "cores": sysctl("hw.ncpu"),
        "memory_gb": round(int(memory) / 1024 ** 3) if memory.isdigit() else "unknown",
        "macos": platform.mac_ver()[0],
        "device": str(mx.default_device()),
    }


def median_ms(fn, repeats):
    for _ in range(3):
        mx.eval(fn())
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        mx.eval(fn())
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000


def bandwidth_gbs(bytes_moved, milliseconds):
    return round(bytes_moved / (milliseconds / 1000) / 1e9, 1)


def benchmark_rms_norm(repeats):
    results = {}
    for rows, cols in [(512, 512), (1024, 1024), (2048, 2048)]:
        x = mx.random.normal((rows, cols))
        w = mx.ones((cols,))

        def builtin():
            scale = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
            return x * scale * w

        v1 = median_ms(lambda: kernels.rms_norm(x, w, version=1), repeats)
        v2 = median_ms(lambda: kernels.rms_norm(x, w, version=2), repeats)
        mlx_ms = median_ms(builtin, repeats)
        moved = rows * cols * 4 * 2

        results[f"{rows}x{cols}"] = {
            "v1_scalar_ms": round(v1, 4),
            "v2_simd_float4_ms": round(v2, 4),
            "mlx_builtin_ms": round(mlx_ms, 4),
            "v2_vs_v1": round(v1 / v2, 2),
            "v2_vs_mlx": round(mlx_ms / v2, 2),
            "v2_bandwidth_gb_s": bandwidth_gbs(moved, v2),
        }
    return results


def benchmark_silu(repeats):
    results = {}
    for rows, cols in [(512, 512), (1024, 1024), (2048, 2048)]:
        gate = mx.random.normal((rows, cols))
        up = mx.random.normal((rows, cols))

        v1 = median_ms(lambda: kernels.silu_gate(gate, up, version=1), repeats)
        v2 = median_ms(lambda: kernels.silu_gate(gate, up, version=2), repeats)
        mlx_ms = median_ms(lambda: (gate * mx.sigmoid(gate)) * up, repeats)
        moved = rows * cols * 4 * 3

        results[f"{rows}x{cols}"] = {
            "v1_scalar_ms": round(v1, 4),
            "v2_float4_fastmath_ms": round(v2, 4),
            "mlx_builtin_ms": round(mlx_ms, 4),
            "v2_vs_v1": round(v1 / v2, 2),
            "v2_vs_mlx": round(mlx_ms / v2, 2),
            "v2_bandwidth_gb_s": bandwidth_gbs(moved, v2),
        }
    return results


def measure_roofline(repeats):
    n = 2048 * 2048
    a = mx.random.normal((n,))
    copy = mx.fast.metal_kernel(
        name="msurv_copy_probe",
        input_names=["a"],
        output_names=["out"],
        source="uint i = thread_position_in_grid.x; out[i] = a[i];",
    )
    tiny = mx.zeros((8,))
    noop = mx.fast.metal_kernel(
        name="msurv_noop_probe",
        input_names=["a"],
        output_names=["out"],
        source="uint i = thread_position_in_grid.x; if (i == 0) out[0] = a[0];",
    )

    copy_ms = median_ms(
        lambda: copy(inputs=[a], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(n,)], output_dtypes=[mx.float32])[0],
        repeats,
    )
    launch_ms = median_ms(
        lambda: noop(inputs=[tiny], grid=(8, 1, 1), threadgroup=(8, 1, 1),
                     output_shapes=[(8,)], output_dtypes=[mx.float32])[0],
        repeats,
    )
    return {
        "copy_bandwidth_gb_s": bandwidth_gbs(n * 4 * 2, copy_ms),
        "dispatch_overhead_ms": round(launch_ms, 4),
        "note": "elementwise kernels are bounded by this copy bandwidth, so fusion (fewer dispatches) beats micro-tuning",
    }


def benchmark_fusion(repeats):
    results = {}
    for rows, cols in [(512, 512), (1024, 1024), (2048, 2048)]:
        x = mx.random.normal((rows, cols))
        w = mx.ones((cols,))
        up = mx.random.normal((rows, cols))

        def chained():
            return kernels.silu_gate(kernels.rms_norm(x, w), up)

        def mlx_chain():
            scale = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
            g = x * scale * w
            return (g * mx.sigmoid(g)) * up

        fused_ms = median_ms(lambda: kernels.fused_norm_silu(x, w, up), repeats)
        chained_ms = median_ms(chained, repeats)
        mlx_ms = median_ms(mlx_chain, repeats)

        results[f"{rows}x{cols}"] = {
            "fused_one_dispatch_ms": round(fused_ms, 4),
            "two_custom_kernels_ms": round(chained_ms, 4),
            "mlx_chain_ms": round(mlx_ms, 4),
            "fused_vs_two_kernels": round(chained_ms / fused_ms, 2),
            "fused_vs_mlx": round(mlx_ms / fused_ms, 2),
        }
    return results


def benchmark_prefix_cache(repeats):
    model = Model(ModelConfig())
    shared = list(range(64))

    cold, warm = [], []
    for index in range(repeats):
        engine = Engine(model, use_prefix_cache=True)
        cold.append(engine.generate(shared + [100 + index], max_tokens=8).time_to_first_token)
        warm.append(engine.generate(shared + [200 + index], max_tokens=8).time_to_first_token)

    cold_ms = statistics.median(cold) * 1000
    warm_ms = statistics.median(warm) * 1000
    return {
        "shared_prefix_tokens": len(shared),
        "cold_ttft_ms": round(cold_ms, 2),
        "warm_ttft_ms": round(warm_ms, 2),
        "ttft_speedup": round(cold_ms / warm_ms, 2) if warm_ms else None,
    }


def benchmark_throughput(repeats):
    engine = Engine(Model(ModelConfig()), use_prefix_cache=False)
    prompt = list(range(32))
    rates = [engine.generate(prompt, max_tokens=24).tokens_per_second for _ in range(repeats)]
    return {
        "prompt_tokens": len(prompt),
        "generated_tokens": 24,
        "median_tokens_per_second": round(statistics.median(rates), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark msurv on Apple silicon")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("bench/results.json"))
    args = parser.parse_args()

    report = {
        "hardware": hardware(),
        "roofline": measure_roofline(args.repeats),
        "rms_norm": benchmark_rms_norm(args.repeats),
        "silu_gate": benchmark_silu(args.repeats),
        "fusion": benchmark_fusion(args.repeats),
        "prefix_cache": benchmark_prefix_cache(max(3, args.repeats // 6)),
        "throughput": benchmark_throughput(max(3, args.repeats // 6)),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

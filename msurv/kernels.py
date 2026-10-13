import mlx.core as mx

_HEADER = """
inline float warp_reduce(float v) {
    return metal::simd_sum(v);
}
"""

_RMSNORM_V1 = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint lanes = threads_per_threadgroup.x;
    if (row >= n_rows) return;

    uint base = row * n_cols;
    float partial = 0.0f;
    for (uint i = lane; i < n_cols; i += lanes) {
        float v = x[base + i];
        partial += v * v;
    }

    threadgroup float shared[256];
    shared[lane] = partial;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stride = lanes / 2; stride > 0; stride >>= 1) {
        if (lane < stride) shared[lane] += shared[lane + stride];
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    float scale = metal::rsqrt(shared[0] / float(n_cols) + eps);
    for (uint i = lane; i < n_cols; i += lanes) {
        out[base + i] = x[base + i] * scale * weight[i];
    }
"""

_RMSNORM_V2 = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint lanes = threads_per_threadgroup.x;
    if (row >= n_rows) return;

    uint base = row * n_cols;
    uint quads = n_cols >> 2;

    device const float4* x4 = (device const float4*)(x + base);
    float partial = 0.0f;
    for (uint q = lane; q < quads; q += lanes) {
        float4 v = x4[q];
        partial += metal::dot(v, v);
    }

    partial = warp_reduce(partial);

    threadgroup float sums[32];
    uint warp = simdgroup_index_in_threadgroup;
    uint n_warps = (lanes + threads_per_simdgroup - 1) / threads_per_simdgroup;
    if (thread_index_in_simdgroup == 0) sums[warp] = partial;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint w = 0; w < n_warps; w++) total += sums[w];

    float scale = metal::rsqrt(total / float(n_cols) + eps);

    device const float4* w4 = (device const float4*)weight;
    device float4* o4 = (device float4*)(out + base);
    for (uint q = lane; q < quads; q += lanes) {
        o4[q] = x4[q] * scale * w4[q];
    }
"""

_SILU_V1 = """
    uint i = thread_position_in_grid.x;
    if (i >= total) return;
    float g = gate[i];
    out[i] = (g / (1.0f + metal::exp(-g))) * up[i];
"""

_SILU_V2 = """
    uint q = thread_position_in_grid.x;
    if (q >= quads) return;

    device const float4* g4 = (device const float4*)gate;
    device const float4* u4 = (device const float4*)up;
    device float4* o4 = (device float4*)out;

    float4 g = g4[q];
    float4 s = 1.0f / (1.0f + metal::fast::exp(-g));
    o4[q] = g * s * u4[q];
"""

_FUSED_NORM_SILU = """
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint lanes = threads_per_threadgroup.x;
    if (row >= n_rows) return;

    uint base = row * n_cols;
    uint quads = n_cols >> 2;

    device const float4* x4 = (device const float4*)(x + base);
    float partial = 0.0f;
    for (uint q = lane; q < quads; q += lanes) {
        float4 v = x4[q];
        partial += metal::dot(v, v);
    }

    partial = warp_reduce(partial);

    threadgroup float sums[32];
    uint warp = simdgroup_index_in_threadgroup;
    uint n_warps = (lanes + threads_per_simdgroup - 1) / threads_per_simdgroup;
    if (thread_index_in_simdgroup == 0) sums[warp] = partial;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    float total = 0.0f;
    for (uint w = 0; w < n_warps; w++) total += sums[w];
    float scale = metal::rsqrt(total / float(n_cols) + eps);

    device const float4* w4 = (device const float4*)weight;
    device const float4* u4 = (device const float4*)(up + base);
    device float4* o4 = (device float4*)(out + base);
    for (uint q = lane; q < quads; q += lanes) {
        float4 g = x4[q] * scale * w4[q];
        float4 s = 1.0f / (1.0f + metal::fast::exp(-g));
        o4[q] = g * s * u4[q];
    }
"""

_ROPE = """
    uint pair = thread_position_in_grid.x;
    if (pair >= total_pairs) return;

    uint half_dim = head_dim / 2;
    uint d = pair % half_dim;
    uint row = pair / half_dim;
    uint pos = offset + row % seq_len;

    float inv_freq = metal::fast::exp(-float(2 * d) / float(head_dim) * metal::log(theta));
    float angle = float(pos) * inv_freq;
    float c = metal::fast::cos(angle);
    float s = metal::fast::sin(angle);

    uint lo = row * head_dim + d;
    uint hi = lo + half_dim;
    float a = x[lo];
    float b = x[hi];
    out[lo] = a * c - b * s;
    out[hi] = a * s + b * c;
"""


def _kernel(name, source, input_names, header=""):
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
    )


_NORM_INPUTS = ["x", "weight", "n_rows", "n_cols", "eps"]
_rmsnorm_v1 = _kernel("msurv_rmsnorm_v1", _RMSNORM_V1, _NORM_INPUTS)
_rmsnorm_v2 = _kernel("msurv_rmsnorm_v2", _RMSNORM_V2, _NORM_INPUTS, _HEADER)
_silu_v1 = _kernel("msurv_silu_v1", _SILU_V1, ["gate", "up", "total"])
_silu_v2 = _kernel("msurv_silu_v2", _SILU_V2, ["gate", "up", "quads"])
_fused_norm_silu = _kernel(
    "msurv_fused_norm_silu",
    _FUSED_NORM_SILU,
    ["x", "weight", "up", "n_rows", "n_cols", "eps"],
    _HEADER,
)
_rope_kernel = _kernel(
    "msurv_rope", _ROPE, ["x", "total_pairs", "head_dim", "seq_len", "theta", "offset"]
)


def _lanes_for(cols, cap=256):
    lanes = 32
    while lanes * 2 <= min(cap, max(cols // 4, 32)):
        lanes *= 2
    return lanes


def rms_norm(x, weight, eps=1e-5, version=2):
    rows, cols = x.shape
    args = [x, weight, mx.array(rows, mx.uint32), mx.array(cols, mx.uint32), mx.array(eps, mx.float32)]

    if version == 2 and cols % 4 == 0:
        lanes = _lanes_for(cols)
        return _rmsnorm_v2(
            inputs=args,
            grid=(rows * lanes, 1, 1),
            threadgroup=(lanes, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]

    lanes = 32
    while lanes * 2 <= min(256, cols):
        lanes *= 2
    return _rmsnorm_v1(
        inputs=args,
        grid=(rows * lanes, 1, 1),
        threadgroup=(lanes, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


def silu_gate(gate, up, version=2):
    total = gate.size

    if version == 2 and total % 4 == 0:
        quads = total // 4
        group = min(256, quads)
        grid = ((quads + group - 1) // group) * group
        return _silu_v2(
            inputs=[gate, up, mx.array(quads, mx.uint32)],
            grid=(grid, 1, 1),
            threadgroup=(group, 1, 1),
            output_shapes=[gate.shape],
            output_dtypes=[mx.float32],
        )[0]

    group = min(256, total)
    grid = ((total + group - 1) // group) * group
    return _silu_v1(
        inputs=[gate, up, mx.array(total, mx.uint32)],
        grid=(grid, 1, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[mx.float32],
    )[0]


def fused_norm_silu(x, weight, up, eps=1e-5):
    rows, cols = x.shape
    if cols % 4 != 0:
        return silu_gate(rms_norm(x, weight, eps), up)

    lanes = _lanes_for(cols)
    return _fused_norm_silu(
        inputs=[
            x,
            weight,
            up,
            mx.array(rows, mx.uint32),
            mx.array(cols, mx.uint32),
            mx.array(eps, mx.float32),
        ],
        grid=(rows * lanes, 1, 1),
        threadgroup=(lanes, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


def rope(x, theta=10000.0):
    return _rope_at_offset(x, theta, offset=0)


def _rope_at_offset(x, theta, offset):
    seq_len, head_dim = x.shape[-2:]
    total_pairs = (x.size // head_dim) * (head_dim // 2)
    group = min(256, total_pairs)
    grid = ((total_pairs + group - 1) // group) * group
    return _rope_kernel(
        inputs=[
            x,
            mx.array(total_pairs, mx.uint32),
            mx.array(head_dim, mx.uint32),
            mx.array(seq_len, mx.uint32),
            mx.array(theta, mx.float32),
            mx.array(offset, mx.uint32),
        ],
        grid=(grid, 1, 1),
        threadgroup=(group, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]

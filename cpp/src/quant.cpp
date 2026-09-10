#include "msurv/quant.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace msurv {
namespace {

constexpr float kInt8Max = 127.0f;
constexpr float kInt4Max = 7.0f;

void matvec_rows(const QuantizedMatrix& matrix,
                 std::span<const float> vector,
                 std::span<float> out,
                 std::size_t begin,
                 std::size_t end) {
    const std::size_t groups = matrix.groups_per_row();

    for (std::size_t row = begin; row < end; ++row) {
        const std::int8_t* weights = matrix.weights.data() + row * matrix.cols;
        const float* scales = matrix.scales.data() + row * groups;
        float total = 0.0f;

        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t offset = group * kGroupSize;
            float partial = 0.0f;

#if defined(__ARM_NEON)
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            float32x4_t acc1 = vdupq_n_f32(0.0f);

            for (std::size_t i = 0; i < kGroupSize; i += 16) {
                const int8x16_t packed = vld1q_s8(weights + offset + i);
                const int16x8_t low = vmovl_s8(vget_low_s8(packed));
                const int16x8_t high = vmovl_s8(vget_high_s8(packed));

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(low))),
                                 vld1q_f32(vector.data() + offset + i));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(low))),
                                 vld1q_f32(vector.data() + offset + i + 4));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(high))),
                                 vld1q_f32(vector.data() + offset + i + 8));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(high))),
                                 vld1q_f32(vector.data() + offset + i + 12));
            }

            partial = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
            for (std::size_t i = 0; i < kGroupSize; ++i) {
                partial += static_cast<float>(weights[offset + i]) * vector[offset + i];
            }
#endif

            total += partial * scales[group];
        }

        out[row] = total;
    }
}

void quantize_vector(std::span<const float> vector,
                     std::span<std::int8_t> quantized,
                     std::span<float> scales,
                     std::size_t groups) {
    for (std::size_t group = 0; group < groups; ++group) {
        const std::size_t offset = group * kGroupSize;

        float peak = 0.0f;
        for (std::size_t i = 0; i < kGroupSize; ++i) {
            peak = std::max(peak, std::fabs(vector[offset + i]));
        }

        const float scale = peak / kInt8Max;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        scales[group] = scale;

        for (std::size_t i = 0; i < kGroupSize; ++i) {
            const float scaled = vector[offset + i] * inverse;
            const float clamped = std::clamp(std::nearbyint(scaled), -kInt8Max, kInt8Max);
            quantized[offset + i] = static_cast<std::int8_t>(clamped);
        }
    }
}

void sdot_rows(const QuantizedMatrix& matrix,
               std::span<const std::int8_t> vector,
               std::span<const float> vector_scales,
               std::span<float> out,
               std::size_t begin,
               std::size_t end) {
    const std::size_t groups = matrix.groups_per_row();

    for (std::size_t row = begin; row < end; ++row) {
        const std::int8_t* weights = matrix.weights.data() + row * matrix.cols;
        const float* scales = matrix.scales.data() + row * groups;
        float total = 0.0f;

        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t offset = group * kGroupSize;
            std::int32_t partial = 0;

#if defined(__ARM_FEATURE_DOTPROD)
            int32x4_t acc = vdupq_n_s32(0);
            for (std::size_t i = 0; i < kGroupSize; i += 16) {
                acc = vdotq_s32(acc,
                                vld1q_s8(weights + offset + i),
                                vld1q_s8(vector.data() + offset + i));
            }
            partial = vaddvq_s32(acc);
#else
            for (std::size_t i = 0; i < kGroupSize; ++i) {
                partial += static_cast<std::int32_t>(weights[offset + i]) *
                           static_cast<std::int32_t>(vector[offset + i]);
            }
#endif

            total += static_cast<float>(partial) * scales[group] * vector_scales[group];
        }

        out[row] = total;
    }
}

void sdot4_rows(const QuantizedMatrix4& matrix,
                std::span<const std::int8_t> vector,
                std::span<const float> vector_scales,
                std::span<float> out,
                std::size_t begin,
                std::size_t end) {
    const std::size_t groups = matrix.groups_per_row();
    const std::size_t packed_row = matrix.cols / 2;

    for (std::size_t row = begin; row < end; ++row) {
        const std::uint8_t* weights = matrix.weights.data() + row * packed_row;
        const float* scales = matrix.scales.data() + row * groups;
        float total = 0.0f;

        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t packed_offset = group * (kGroupSize / 2);
            const std::size_t value_offset = group * kGroupSize;
            std::int32_t partial = 0;

#if defined(__ARM_FEATURE_DOTPROD)
            const int8x16_t packed =
                vld1q_s8(reinterpret_cast<const std::int8_t*>(weights + packed_offset));

            const int8x16_t low = vshrq_n_s8(vshlq_n_s8(packed, 4), 4);
            const int8x16_t high = vshrq_n_s8(packed, 4);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, low, vld1q_s8(vector.data() + value_offset));
            acc = vdotq_s32(acc, high, vld1q_s8(vector.data() + value_offset + 16));
            partial = vaddvq_s32(acc);
#else
            for (std::size_t i = 0; i < kGroupSize / 2; ++i) {
                const std::uint8_t byte = weights[packed_offset + i];
                const std::int32_t low = static_cast<std::int8_t>(byte << 4) >> 4;
                const std::int32_t high = static_cast<std::int8_t>(byte) >> 4;
                partial += low * static_cast<std::int32_t>(vector[value_offset + i]);
                partial += high * static_cast<std::int32_t>(vector[value_offset + 16 + i]);
            }
#endif

            total += static_cast<float>(partial) * scales[group] * vector_scales[group];
        }

        out[row] = total;
    }
}

}  // namespace

QuantizedMatrix quantize_int8(std::span<const float> values,
                              std::size_t rows,
                              std::size_t cols) {
    QuantizedMatrix matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    matrix.weights.resize(rows * cols);
    matrix.scales.resize(rows * (cols / kGroupSize));

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < cols / kGroupSize; ++group) {
            const std::size_t offset = row * cols + group * kGroupSize;

            float peak = 0.0f;
            for (std::size_t i = 0; i < kGroupSize; ++i) {
                peak = std::max(peak, std::fabs(values[offset + i]));
            }

            const float scale = peak / kInt8Max;
            const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            matrix.scales[row * (cols / kGroupSize) + group] = scale;

            for (std::size_t i = 0; i < kGroupSize; ++i) {
                const float scaled = values[offset + i] * inverse;
                const float clamped = std::clamp(std::nearbyint(scaled), -kInt8Max, kInt8Max);
                matrix.weights[offset + i] = static_cast<std::int8_t>(clamped);
            }
        }
    }

    return matrix;
}

void dequantize_int8(const QuantizedMatrix& matrix, std::span<float> out) {
    const std::size_t groups = matrix.groups_per_row();

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t group = 0; group < groups; ++group) {
            const float scale = matrix.scales[row * groups + group];
            const std::size_t offset = row * matrix.cols + group * kGroupSize;

            for (std::size_t i = 0; i < kGroupSize; ++i) {
                out[offset + i] = static_cast<float>(matrix.weights[offset + i]) * scale;
            }
        }
    }
}

void matvec_f32(std::span<const float> matrix,
                std::span<const float> vector,
                std::span<float> out,
                std::size_t rows,
                std::size_t cols) {
    for (std::size_t row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (std::size_t col = 0; col < cols; ++col) {
            sum += matrix[row * cols + col] * vector[col];
        }
        out[row] = sum;
    }
}

void matvec_int8(const QuantizedMatrix& matrix,
                 std::span<const float> vector,
                 std::span<float> out) {
    matvec_rows(matrix, vector, out, 0, matrix.rows);
}

void matvec_int8_sdot(const QuantizedMatrix& matrix,
                      std::span<const float> vector,
                      std::span<float> out,
                      std::span<std::int8_t> vector_scratch,
                      std::span<float> scale_scratch) {
    quantize_vector(vector, vector_scratch, scale_scratch, matrix.groups_per_row());
    sdot_rows(matrix, vector_scratch, scale_scratch, out, 0, matrix.rows);
}

void matvec_int8_threaded(const QuantizedMatrix& matrix,
                          std::span<const float> vector,
                          std::span<float> out,
                          unsigned threads) {
    if (threads <= 1 || matrix.rows < threads) {
        matvec_rows(matrix, vector, out, 0, matrix.rows);
        return;
    }

    const std::size_t chunk = (matrix.rows + threads - 1) / threads;

    std::vector<std::thread> workers;
    workers.reserve(threads);

    for (unsigned worker = 0; worker < threads; ++worker) {
        const std::size_t begin = worker * chunk;
        if (begin >= matrix.rows) {
            break;
        }
        const std::size_t end = std::min(begin + chunk, matrix.rows);

        workers.emplace_back([&matrix, vector, out, begin, end] {
            matvec_rows(matrix, vector, out, begin, end);
        });
    }

    for (std::thread& worker : workers) {
        worker.join();
    }
}

void matvec_int8_sdot_threaded(const QuantizedMatrix& matrix,
                               std::span<const float> vector,
                               std::span<float> out,
                               std::span<std::int8_t> vector_scratch,
                               std::span<float> scale_scratch,
                               unsigned threads) {
    const std::size_t groups = matrix.groups_per_row();
    quantize_vector(vector, vector_scratch, scale_scratch, groups);

    if (threads <= 1 || matrix.rows < threads) {
        sdot_rows(matrix, vector_scratch, scale_scratch, out, 0, matrix.rows);
        return;
    }

    const std::size_t chunk = (matrix.rows + threads - 1) / threads;

    std::vector<std::thread> workers;
    workers.reserve(threads);

    for (unsigned worker = 0; worker < threads; ++worker) {
        const std::size_t begin = worker * chunk;
        if (begin >= matrix.rows) {
            break;
        }
        const std::size_t end = std::min(begin + chunk, matrix.rows);

        workers.emplace_back([&matrix, vector_scratch, scale_scratch, out, begin, end] {
            sdot_rows(matrix, vector_scratch, scale_scratch, out, begin, end);
        });
    }

    for (std::thread& worker : workers) {
        worker.join();
    }
}

unsigned hardware_threads() noexcept {
    const unsigned detected = std::thread::hardware_concurrency();
    return detected == 0 ? 1u : detected;
}

QuantizedMatrix4 quantize_int4(std::span<const float> values,
                               std::size_t rows,
                               std::size_t cols) {
    QuantizedMatrix4 matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    matrix.weights.resize(rows * cols / 2);
    matrix.scales.resize(rows * (cols / kGroupSize));

    const std::size_t groups = cols / kGroupSize;
    const std::size_t half = kGroupSize / 2;

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t group = 0; group < groups; ++group) {
            const std::size_t offset = row * cols + group * kGroupSize;

            float peak = 0.0f;
            for (std::size_t i = 0; i < kGroupSize; ++i) {
                peak = std::max(peak, std::fabs(values[offset + i]));
            }

            const float scale = peak / kInt4Max;
            const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            matrix.scales[row * groups + group] = scale;

            const std::size_t packed_offset = row * (cols / 2) + group * half;
            for (std::size_t i = 0; i < half; ++i) {
                const float low_scaled = values[offset + i] * inverse;
                const float high_scaled = values[offset + half + i] * inverse;

                const auto low = static_cast<std::int32_t>(
                    std::clamp(std::nearbyint(low_scaled), -kInt4Max, kInt4Max));
                const auto high = static_cast<std::int32_t>(
                    std::clamp(std::nearbyint(high_scaled), -kInt4Max, kInt4Max));

                const auto packed = static_cast<std::uint8_t>(
                    (static_cast<std::uint32_t>(low) % 16u) |
                    ((static_cast<std::uint32_t>(high) % 16u) << 4u));
                matrix.weights[packed_offset + i] = packed;
            }
        }
    }

    return matrix;
}

void dequantize_int4(const QuantizedMatrix4& matrix, std::span<float> out) {
    const std::size_t groups = matrix.groups_per_row();
    const std::size_t half = kGroupSize / 2;

    for (std::size_t row = 0; row < matrix.rows; ++row) {
        for (std::size_t group = 0; group < groups; ++group) {
            const float scale = matrix.scales[row * groups + group];
            const std::size_t packed_offset = row * (matrix.cols / 2) + group * half;
            const std::size_t offset = row * matrix.cols + group * kGroupSize;

            for (std::size_t i = 0; i < half; ++i) {
                const std::uint8_t byte = matrix.weights[packed_offset + i];
                const std::int32_t low = static_cast<std::int8_t>(byte << 4) >> 4;
                const std::int32_t high = static_cast<std::int8_t>(byte) >> 4;

                out[offset + i] = static_cast<float>(low) * scale;
                out[offset + half + i] = static_cast<float>(high) * scale;
            }
        }
    }
}

void matvec_int4_sdot(const QuantizedMatrix4& matrix,
                      std::span<const float> vector,
                      std::span<float> out,
                      std::span<std::int8_t> vector_scratch,
                      std::span<float> scale_scratch) {
    quantize_vector(vector, vector_scratch, scale_scratch, matrix.groups_per_row());
    sdot4_rows(matrix, vector_scratch, scale_scratch, out, 0, matrix.rows);
}

void matvec_int4_sdot_threaded(const QuantizedMatrix4& matrix,
                               std::span<const float> vector,
                               std::span<float> out,
                               std::span<std::int8_t> vector_scratch,
                               std::span<float> scale_scratch,
                               unsigned threads) {
    quantize_vector(vector, vector_scratch, scale_scratch, matrix.groups_per_row());

    if (threads <= 1 || matrix.rows < threads) {
        sdot4_rows(matrix, vector_scratch, scale_scratch, out, 0, matrix.rows);
        return;
    }

    const std::size_t chunk = (matrix.rows + threads - 1) / threads;

    std::vector<std::thread> workers;
    workers.reserve(threads);

    for (unsigned worker = 0; worker < threads; ++worker) {
        const std::size_t begin = worker * chunk;
        if (begin >= matrix.rows) {
            break;
        }
        const std::size_t end = std::min(begin + chunk, matrix.rows);

        workers.emplace_back([&matrix, vector_scratch, scale_scratch, out, begin, end] {
            sdot4_rows(matrix, vector_scratch, scale_scratch, out, begin, end);
        });
    }

    for (std::thread& worker : workers) {
        worker.join();
    }
}

unsigned suggested_threads(std::size_t rows, std::size_t cols) noexcept {
    const unsigned available = hardware_threads();
    const std::size_t work = rows * cols;

    if (work < 2048ull * 2048ull) {
        return 1u;
    }
    if (work < 4096ull * 4096ull) {
        return std::min(available, 4u);
    }
    return available;
}

}  // namespace msurv

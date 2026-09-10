#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace msurv {

inline constexpr std::size_t kGroupSize = 32;

struct QuantizedMatrix {
    std::vector<std::int8_t> weights;
    std::vector<float> scales;
    std::size_t rows{0};
    std::size_t cols{0};

    [[nodiscard]] std::size_t groups_per_row() const noexcept {
        return cols / kGroupSize;
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return weights.size() * sizeof(std::int8_t) + scales.size() * sizeof(float);
    }
};

struct QuantizedMatrix4 {
    std::vector<std::uint8_t> weights;
    std::vector<float> scales;
    std::size_t rows{0};
    std::size_t cols{0};

    [[nodiscard]] std::size_t groups_per_row() const noexcept {
        return cols / kGroupSize;
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return weights.size() * sizeof(std::uint8_t) + scales.size() * sizeof(float);
    }
};

[[nodiscard]] QuantizedMatrix quantize_int8(std::span<const float> values,
                                            std::size_t rows,
                                            std::size_t cols);

void dequantize_int8(const QuantizedMatrix& matrix, std::span<float> out);

void matvec_f32(std::span<const float> matrix,
                std::span<const float> vector,
                std::span<float> out,
                std::size_t rows,
                std::size_t cols);

void matvec_int8(const QuantizedMatrix& matrix,
                 std::span<const float> vector,
                 std::span<float> out);

void matvec_int8_sdot(const QuantizedMatrix& matrix,
                      std::span<const float> vector,
                      std::span<float> out,
                      std::span<std::int8_t> vector_scratch,
                      std::span<float> scale_scratch);

void matvec_int8_threaded(const QuantizedMatrix& matrix,
                          std::span<const float> vector,
                          std::span<float> out,
                          unsigned threads);

void matvec_int8_sdot_threaded(const QuantizedMatrix& matrix,
                               std::span<const float> vector,
                               std::span<float> out,
                               std::span<std::int8_t> vector_scratch,
                               std::span<float> scale_scratch,
                               unsigned threads);

[[nodiscard]] unsigned hardware_threads() noexcept;

[[nodiscard]] QuantizedMatrix4 quantize_int4(std::span<const float> values,
                                             std::size_t rows,
                                             std::size_t cols);

void dequantize_int4(const QuantizedMatrix4& matrix, std::span<float> out);

void matvec_int4_sdot(const QuantizedMatrix4& matrix,
                      std::span<const float> vector,
                      std::span<float> out,
                      std::span<std::int8_t> vector_scratch,
                      std::span<float> scale_scratch);

void matvec_int4_sdot_threaded(const QuantizedMatrix4& matrix,
                               std::span<const float> vector,
                               std::span<float> out,
                               std::span<std::int8_t> vector_scratch,
                               std::span<float> scale_scratch,
                               unsigned threads);

[[nodiscard]] unsigned suggested_threads(std::size_t rows, std::size_t cols) noexcept;

}  // namespace msurv

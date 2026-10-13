#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "msurv/quant.hpp"

extern "C" {

void msurv_quantize(const float* values,
                    std::size_t rows,
                    std::size_t cols,
                    std::int8_t* weights,
                    float* scales) {
    const msurv::QuantizedMatrix matrix =
        msurv::quantize_int8(std::span<const float>(values, rows * cols), rows, cols);

    std::copy(matrix.weights.begin(), matrix.weights.end(), weights);
    std::copy(matrix.scales.begin(), matrix.scales.end(), scales);
}

void msurv_matvec(const std::int8_t* weights,
                  const float* scales,
                  std::size_t rows,
                  std::size_t cols,
                  const float* vector,
                  float* out,
                  std::int8_t* vector_scratch,
                  float* scale_scratch,
                  unsigned threads) {
    const std::size_t groups = cols / msurv::kGroupSize;

    msurv::QuantizedMatrix matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    matrix.weights.assign(weights, weights + rows * cols);
    matrix.scales.assign(scales, scales + rows * groups);

    msurv::matvec_int8_sdot_threaded(matrix,
                                     std::span<const float>(vector, cols),
                                     std::span<float>(out, rows),
                                     std::span<std::int8_t>(vector_scratch, cols),
                                     std::span<float>(scale_scratch, groups),
                                     threads);
}

unsigned msurv_suggested_threads(std::size_t rows, std::size_t cols) {
    return msurv::suggested_threads(rows, cols);
}

}

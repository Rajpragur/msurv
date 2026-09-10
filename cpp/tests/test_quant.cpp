#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "msurv/quant.hpp"

namespace {

std::vector<float> random_values(std::size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::normal_distribution<float> distribution(0.0f, 1.0f);

    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(engine);
    }
    return values;
}

float max_error(const std::vector<float>& a, const std::vector<float>& b) {
    float peak = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        peak = std::max(peak, std::fabs(a[i] - b[i]));
    }
    return peak;
}

float relative_error(const std::vector<float>& reference, const std::vector<float>& candidate) {
    float numerator = 0.0f;
    float denominator = 0.0f;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        numerator += (reference[i] - candidate[i]) * (reference[i] - candidate[i]);
        denominator += reference[i] * reference[i];
    }
    return std::sqrt(numerator / denominator);
}

void test_quantize_roundtrip() {
    const std::size_t rows = 8;
    const std::size_t cols = 256;

    const std::vector<float> values = random_values(rows * cols, 1);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(values, rows, cols);

    assert(matrix.rows == rows);
    assert(matrix.cols == cols);
    assert(matrix.weights.size() == rows * cols);
    assert(matrix.scales.size() == rows * cols / msurv::kGroupSize);

    std::vector<float> restored(rows * cols);
    msurv::dequantize_int8(matrix, restored);

    assert(max_error(values, restored) < 0.05f);
}

void test_quantize_shrinks_memory() {
    const std::size_t rows = 64;
    const std::size_t cols = 512;

    const std::vector<float> values = random_values(rows * cols, 2);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(values, rows, cols);

    const std::size_t original = rows * cols * sizeof(float);
    assert(matrix.bytes() * 3 < original);
}

void test_matvec_int8_matches_float() {
    const std::size_t rows = 32;
    const std::size_t cols = 512;

    const std::vector<float> weights = random_values(rows * cols, 3);
    const std::vector<float> vector = random_values(cols, 4);

    std::vector<float> reference(rows);
    msurv::matvec_f32(weights, vector, reference, rows, cols);

    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);
    std::vector<float> candidate(rows);
    msurv::matvec_int8(matrix, vector, candidate);

    assert(relative_error(reference, candidate) < 0.02f);
}

void test_threaded_matches_single_thread() {
    const std::size_t rows = 128;
    const std::size_t cols = 256;

    const std::vector<float> weights = random_values(rows * cols, 5);
    const std::vector<float> vector = random_values(cols, 6);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);

    std::vector<float> single(rows);
    msurv::matvec_int8(matrix, vector, single);

    std::vector<float> threaded(rows);
    msurv::matvec_int8_threaded(matrix, vector, threaded, msurv::hardware_threads());

    assert(max_error(single, threaded) < 1e-4f);
}

void test_threaded_handles_uneven_split() {
    const std::size_t rows = 37;
    const std::size_t cols = 128;

    const std::vector<float> weights = random_values(rows * cols, 7);
    const std::vector<float> vector = random_values(cols, 8);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);

    std::vector<float> single(rows);
    msurv::matvec_int8(matrix, vector, single);

    std::vector<float> threaded(rows);
    msurv::matvec_int8_threaded(matrix, vector, threaded, 8);

    assert(max_error(single, threaded) < 1e-4f);
}

void test_zero_row_stays_zero() {
    const std::size_t rows = 2;
    const std::size_t cols = 64;

    std::vector<float> weights(rows * cols, 0.0f);
    const std::vector<float> vector = random_values(cols, 9);

    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);
    std::vector<float> out(rows);
    msurv::matvec_int8(matrix, vector, out);

    assert(std::fabs(out[0]) < 1e-6f);
    assert(std::fabs(out[1]) < 1e-6f);
}

void test_sdot_matches_float() {
    const std::size_t rows = 64;
    const std::size_t cols = 512;

    const std::vector<float> weights = random_values(rows * cols, 21);
    const std::vector<float> vector = random_values(cols, 22);

    std::vector<float> reference(rows);
    msurv::matvec_f32(weights, vector, reference, rows, cols);

    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);
    std::vector<std::int8_t> vector_scratch(cols);
    std::vector<float> scale_scratch(cols / msurv::kGroupSize);
    std::vector<float> candidate(rows);
    msurv::matvec_int8_sdot(matrix, vector, candidate, vector_scratch, scale_scratch);

    assert(relative_error(reference, candidate) < 0.03f);
}

void test_sdot_threaded_matches_single_thread() {
    const std::size_t rows = 256;
    const std::size_t cols = 256;

    const std::vector<float> weights = random_values(rows * cols, 23);
    const std::vector<float> vector = random_values(cols, 24);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);

    std::vector<std::int8_t> vector_scratch(cols);
    std::vector<float> scale_scratch(cols / msurv::kGroupSize);

    std::vector<float> single(rows);
    msurv::matvec_int8_sdot(matrix, vector, single, vector_scratch, scale_scratch);

    std::vector<float> threaded(rows);
    msurv::matvec_int8_sdot_threaded(matrix, vector, threaded, vector_scratch, scale_scratch, 6);

    assert(max_error(single, threaded) < 1e-4f);
}

void test_suggested_threads_is_sane() {
    assert(msurv::suggested_threads(64, 64) == 1u);
    assert(msurv::suggested_threads(1024, 1024) == 1u);
    assert(msurv::suggested_threads(4096, 4096) == msurv::hardware_threads());
}

}  // namespace

int main() {
    test_quantize_roundtrip();
    test_quantize_shrinks_memory();
    test_matvec_int8_matches_float();
    test_threaded_matches_single_thread();
    test_threaded_handles_uneven_split();
    test_zero_row_stays_zero();
    test_sdot_matches_float();
    test_sdot_threaded_matches_single_thread();
    test_suggested_threads_is_sane();

    std::cout << "quantization tests passed\n";
}

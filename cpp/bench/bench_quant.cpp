#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "msurv/quant.hpp"

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> random_values(std::size_t count, unsigned seed) {
    std::mt19937 engine(seed);
    std::normal_distribution<float> distribution(0.0f, 1.0f);

    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(engine);
    }
    return values;
}

double median(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <typename Fn>
double time_ms(Fn&& fn, int repeats) {
    for (int i = 0; i < 3; ++i) {
        fn();
    }

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeats));

    for (int i = 0; i < repeats; ++i) {
        const Clock::time_point start = Clock::now();
        fn();
        const Clock::time_point stop = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }

    return median(samples);
}

void report(std::size_t rows, std::size_t cols, int repeats) {
    const std::vector<float> weights = random_values(rows * cols, 11);
    const std::vector<float> vector = random_values(cols, 12);
    const msurv::QuantizedMatrix matrix = msurv::quantize_int8(weights, rows, cols);
    const msurv::QuantizedMatrix4 matrix4 = msurv::quantize_int4(weights, rows, cols);

    std::vector<float> out(rows);
    std::vector<float> reference(rows);
    std::vector<std::int8_t> vector_scratch(cols);
    std::vector<float> scale_scratch(cols / msurv::kGroupSize);

    msurv::matvec_f32(weights, vector, reference, rows, cols);

    auto relative = [&](const std::vector<float>& candidate) {
        double numerator = 0.0;
        double denominator = 0.0;
        for (std::size_t i = 0; i < rows; ++i) {
            numerator += (reference[i] - candidate[i]) * (reference[i] - candidate[i]);
            denominator += reference[i] * reference[i];
        }
        return std::sqrt(numerator / denominator);
    };

    const unsigned threads = msurv::suggested_threads(rows, cols);

    const double f32 = time_ms([&] { msurv::matvec_f32(weights, vector, out, rows, cols); }, repeats);
    const double fma = time_ms([&] { msurv::matvec_int8(matrix, vector, out); }, repeats);
    const double sdot = time_ms(
        [&] { msurv::matvec_int8_sdot(matrix, vector, out, vector_scratch, scale_scratch); }, repeats);
    const double threaded = time_ms(
        [&] {
            msurv::matvec_int8_sdot_threaded(matrix, vector, out, vector_scratch, scale_scratch, threads);
        },
        repeats);

    std::vector<float> out8(rows);
    msurv::matvec_int8_sdot(matrix, vector, out8, vector_scratch, scale_scratch);

    const double sdot4 = time_ms(
        [&] {
            msurv::matvec_int4_sdot_threaded(matrix4, vector, out, vector_scratch, scale_scratch, threads);
        },
        repeats);

    std::vector<float> out4(rows);
    msurv::matvec_int4_sdot(matrix4, vector, out4, vector_scratch, scale_scratch);

    const double float_mib = static_cast<double>(rows * cols * sizeof(float)) / (1024.0 * 1024.0);
    const double quant_mib = static_cast<double>(matrix.bytes()) / (1024.0 * 1024.0);
    const double quant4_mib = static_cast<double>(matrix4.bytes()) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << rows << "x" << cols << "\n";
    std::cout << "  float32                 " << f32 << " ms\n";
    std::cout << "  int8 neon fma           " << fma << " ms  (" << f32 / fma << "x)\n";
    std::cout << "  int8 neon sdot          " << sdot << " ms  (" << f32 / sdot << "x)\n";
    std::cout << "  int8 neon sdot x" << threads << "       " << threaded << " ms  ("
              << f32 / threaded << "x)\n";
    std::cout << "  int4 neon sdot x" << threads << "       " << sdot4 << " ms  ("
              << f32 / sdot4 << "x)\n";
    std::cout << std::setprecision(4);
    std::cout << "  relative error          int8 " << relative(out8) << "   int4 "
              << relative(out4) << "\n";
    std::cout << std::setprecision(3);
    std::cout << "  memory                  " << float_mib << " MiB -> int8 " << quant_mib
              << " MiB -> int4 " << quant4_mib << " MiB\n\n";
}

}  // namespace

int main() {
    std::cout << "threads available: " << msurv::hardware_threads() << "\n\n";

    report(1024, 1024, 50);
    report(2048, 2048, 20);
    report(4096, 4096, 10);
}

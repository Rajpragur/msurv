#include <chrono>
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

    std::vector<float> out(rows);
    std::vector<std::int8_t> vector_scratch(cols);
    std::vector<float> scale_scratch(cols / msurv::kGroupSize);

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

    const double float_mib = static_cast<double>(rows * cols * sizeof(float)) / (1024.0 * 1024.0);
    const double quant_mib = static_cast<double>(matrix.bytes()) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << rows << "x" << cols << "\n";
    std::cout << "  float32                 " << f32 << " ms\n";
    std::cout << "  int8 neon fma           " << fma << " ms  (" << f32 / fma << "x)\n";
    std::cout << "  int8 neon sdot          " << sdot << " ms  (" << f32 / sdot << "x)\n";
    std::cout << "  int8 neon sdot x" << threads << "       " << threaded << " ms  ("
              << f32 / threaded << "x)\n";
    std::cout << "  memory                  " << float_mib << " MiB -> " << quant_mib << " MiB  ("
              << float_mib / quant_mib << "x smaller)\n\n";
}

}  // namespace

int main() {
    std::cout << "threads available: " << msurv::hardware_threads() << "\n\n";

    report(1024, 1024, 50);
    report(2048, 2048, 20);
    report(4096, 4096, 10);
}

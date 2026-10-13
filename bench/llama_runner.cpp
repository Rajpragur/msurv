#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

class Batch {
public:
    explicit Batch(int capacity) : data(llama_batch_init(capacity, 0, 1)) {}
    ~Batch() { llama_batch_free(data); }

    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    void decode(llama_context* context, const llama_token* ids, int count, int offset) {
        data.n_tokens = count;
        for (int i = 0; i < count; ++i) {
            data.token[i] = ids[i];
            data.pos[i] = offset + i;
            data.n_seq_id[i] = 1;
            data.seq_id[i][0] = 0;
            data.logits[i] = i == count - 1;
        }
        if (llama_decode(context, data) != 0) {
            throw std::runtime_error("llama_decode failed");
        }
        llama_synchronize(context);
    }

private:
    llama_batch data;
};

llama_token greedy(llama_context* context, int vocab) {
    const float* logits = llama_get_logits_ith(context, -1);
    if (logits == nullptr) {
        throw std::runtime_error("llama.cpp produced no logits");
    }
    return static_cast<llama_token>(std::max_element(logits, logits + vocab) - logits);
}

void run(llama_context* context, const std::vector<llama_token>& prompt, int count, int vocab,
         bool report) {
    Batch batch(static_cast<int>(prompt.size()));
    std::vector<llama_token> generated;
    generated.reserve(count);

    const auto start = Clock::now();
    batch.decode(context, prompt.data(), static_cast<int>(prompt.size()), 0);
    const auto prefetched = Clock::now();
    generated.push_back(greedy(context, vocab));
    const auto first = Clock::now();
    for (int i = 1; i < count; ++i) {
        batch.decode(context, &generated.back(), 1, static_cast<int>(prompt.size()) + i - 1);
        generated.push_back(greedy(context, vocab));
    }
    const auto end = Clock::now();

    if (report) {
        std::cout << std::setprecision(17)
                  << "{\"prefill_seconds\":" << seconds(start, prefetched)
                  << ",\"ttft_seconds\":" << seconds(start, first)
                  << ",\"decode_seconds\":" << seconds(first, end)
                  << ",\"generated_ids\":[";
        for (std::size_t i = 0; i < generated.size(); ++i) {
            if (i != 0) {
                std::cout << ',';
            }
            std::cout << generated[i];
        }
        std::cout << "]}\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: llama_runner MODEL.gguf GENERATED_COUNT < space-separated-token-ids\n";
        return 1;
    }
    llama_backend_init();
    try {
        const int count = std::stoi(argv[2]);
        std::vector<llama_token> prompt;
        for (llama_token id; std::cin >> id;) {
            prompt.push_back(id);
        }
        if (!std::cin.eof() || prompt.empty() || count < 2 || count > 8192 || prompt.size() > 8192) {
            throw std::runtime_error("expected prompt token IDs on stdin and at least 2 generation steps");
        }
        if (!llama_supports_gpu_offload()) {
            throw std::runtime_error("llama.cpp was built without GPU offload");
        }
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = std::numeric_limits<int>::max();
        model_params.use_mmap = false;
        const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], model_params), llama_model_free);
        if (!model) {
            throw std::runtime_error("could not load GGUF model");
        }
        char file_type[16] = {};
        if (llama_model_meta_val_str(model.get(), "general.file_type", file_type, sizeof(file_type)) < 0
            || std::string(file_type) != "0") {
            throw std::runtime_error("the matched-precision benchmark requires a float32 GGUF");
        }
        const auto limit = llama_model_n_ctx_train(model.get());
        const auto context_length = static_cast<int>(prompt.size()) + count;
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if (context_length > limit || std::any_of(prompt.begin(), prompt.end(),
                [vocab](llama_token id) { return id < 0 || id >= vocab; })) {
            throw std::runtime_error("token IDs or requested context length exceed model limits");
        }
        auto config = llama_context_default_params();
        config.n_ctx = static_cast<uint32_t>(context_length);
        config.n_batch = static_cast<uint32_t>(prompt.size());
        config.n_ubatch = config.n_batch;
        config.n_threads = config.n_threads_batch = 4;
        config.type_k = config.type_v = GGML_TYPE_F32;
        const std::unique_ptr<llama_context, decltype(&llama_free)> context(
            llama_init_from_model(model.get(), config), llama_free);
        if (!context) {
            throw std::runtime_error("could not create llama.cpp context");
        }

        run(context.get(), prompt, 2, vocab, false);
        llama_memory_clear(llama_get_memory(context.get()), false);
        run(context.get(), prompt, count, vocab, true);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
}

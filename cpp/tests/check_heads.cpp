#include "model/model.h"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
constexpr std::size_t width = 36, intermediate = 48, vocab = 11;
const std::vector<int> ids{2, 0, 2, 7, 3, 1, 10};

// The same integer recurrence in check_heads.py gives identical FP32 weights.
std::vector<float> weights(std::size_t count, std::uint32_t seed) {
    std::vector<float> result(count);
    for (auto& x : result) {
        seed = 1664525u * seed + 1013904223u;
        x = (static_cast<int>(seed >> 24) - 128) / 512.f;
    }
    return result;
}

Model make_model(std::size_t kv_heads) {
    ModelConfig config{vocab, width, intermediate};
    config.num_attention_heads = 9;
    config.num_key_value_heads = kv_heads;
    config.num_hidden_layers = 2;
    const auto kv_width = kv_heads * config.head_dim();
    const std::vector<float> scale(width, 1.f);
    std::vector<DecoderLayerWeights> layers(config.num_hidden_layers);
    unsigned seed = 10;
    for (auto& layer : layers) {
        layer.pre_attention_rmsnorm_scale = layer.post_attention_rmsnorm_scale = scale;
        layer.q_proj = weights(width * width, seed++);
        layer.k_proj = weights(kv_width * width, seed++);
        layer.v_proj = weights(kv_width * width, seed++);
        layer.o_proj = weights(width * width, seed++);
        layer.gate_proj = weights(intermediate * width, seed++);
        layer.up_proj = weights(intermediate * width, seed++);
        layer.down_proj = weights(width * intermediate, seed++);
    }
    return Model(config, weights(vocab * width, 1), std::move(layers), scale, weights(vocab * width, 2));
}

void compare(const std::vector<float>& actual, const std::vector<float>& expected, const char* stage) {
    if (actual.size() != expected.size()) throw std::runtime_error(stage);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!(std::abs(actual[i] - expected[i]) <= 1e-5f)) throw std::runtime_error(stage);
    }
}

void emit(const std::vector<float>& data) {
    for (float x : data) std::cout << x << ' ';
    std::cout << '\n';
}

void check(std::size_t kv_heads) {
    const auto model = make_model(kv_heads);
    const auto hidden = model.embed_tokens(ids);
    const auto& layer = model.layer(0);
    DecoderWorkspace work;
    work.hidden = hidden;
    LayerKVCache cache;
    layer.forward_in_place(work, &cache);
    const auto size = ids.size() * kv_heads * 4;
    if (cache.keys.size() != size || cache.values.size() != size) {
        throw std::runtime_error("KV cache must store only the shared heads");
    }
    compare(work.hidden, layer.forward(hidden), "In-place layer differs from standalone forward");
    emit(layer.attention_scores(hidden));
    const auto full = model.logits(ids);
    emit(full);
    // Test single tokens and a multi-token append after a nonempty prefix.
    for (const auto& ends : {std::vector<int>{1, 2, 3, 4, 5, 6, 7}, std::vector<int>{3, 6, 7}}) {
        auto state = model.start_sequence();
        int begin = 0;
        for (int end : ends) {
            const auto& row = model.next_logits({ids.begin() + begin, ids.begin() + end}, state);
            compare(row, {full.begin() + (end - 1) * vocab, full.begin() + end * vocab},
                    "Cached logits differ from full forward");
            emit(row);
            begin = end;
        }
    }
}
}

int main() try {
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (auto kv_heads : {9, 3, 1}) check(kv_heads);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}

#include "ops/rope.h"
#include "ops/attention.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
void rotate_pair(float& x, float& y, float cosine, float sine) {
    const float original_x = x;
    x = original_x * cosine - y * sine;
    y = original_x * sine + y * cosine;
}
}

void apply_rope(std::vector<float>& queries, std::vector<float>& keys,
                const AttentionLayout& layout, float rope_theta, std::size_t position_offset) {
    const auto head_dim = layout.head_dim;
    if (head_dim % 2 != 0 || &queries == &keys ||
        queries.size() % layout.query_width() || keys.size() % layout.kv_width() ||
        queries.size() / layout.query_width() != keys.size() / layout.kv_width()) {
        throw std::invalid_argument("RoPE needs separate Q and K buffers with equal token counts and even head_dim");
    }
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        throw std::invalid_argument("rope_theta must be finite and positive");
    }
    const auto half = head_dim / 2;
    const auto tokens = queries.size() / layout.query_width();
    if (tokens > 0 && tokens - 1 > std::numeric_limits<std::size_t>::max() - position_offset) {
        throw std::length_error("RoPE position is too large");
    }
    for (std::size_t pair = 0; pair < half; ++pair) {
        // Pair i with i + half, as in Hugging Face Llama's split-half layout.
        const float frequency = std::pow(rope_theta, -static_cast<float>(pair) / half);
        for (std::size_t row = 0; row < tokens; ++row) {
            const float angle = static_cast<float>(position_offset + row) * frequency;
            const float cosine = std::cos(angle);
            const float sine = std::sin(angle);
            // All heads at this position use the same phase, including shared keys.
            const auto rotate_heads = [&](std::vector<float>& data, std::size_t heads) {
                for (std::size_t h = 0; h < heads; ++h) {
                    const auto first = (row * heads + h) * head_dim + pair;
                    rotate_pair(data[first], data[first + half], cosine, sine);
                }
            };
            rotate_heads(queries, layout.query_heads);
            rotate_heads(keys, layout.kv_heads);
        }
    }
}

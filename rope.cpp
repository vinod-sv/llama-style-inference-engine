#include "rope.h"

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
                std::size_t head_dim, float rope_theta, std::size_t position_offset) {
    if (head_dim == 0 || head_dim % 2 != 0 || queries.size() != keys.size() ||
        queries.size() % head_dim != 0 || &queries == &keys) {
        throw std::invalid_argument("RoPE needs separate Q and K matrices with equal, even-width rows");
    }
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
        throw std::invalid_argument("rope_theta must be finite and positive");
    }
    const auto half = head_dim / 2;
    const auto tokens = queries.size() / head_dim;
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
            const auto first = row * head_dim + pair;
            rotate_pair(queries[first], queries[first + half], cosine, sine);
            rotate_pair(keys[first], keys[first + half], cosine, sine);
        }
    }
}

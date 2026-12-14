#include "attention.h"

#include <cmath>
#include <limits>
#include <stdexcept>

std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          std::size_t head_dim) {
    if (head_dim == 0 || queries.size() != keys.size() || queries.size() % head_dim != 0) {
        throw std::invalid_argument("Q and K must have matching rows of head_dim features");
    }
    const auto tokens = queries.size() / head_dim;
    std::vector<float> scores;
    if (tokens > 0 && tokens > scores.max_size() / tokens) {
        throw std::length_error("Attention score matrix is too large");
    }
    // Future positions keep -infinity so a later softmax gives them zero weight.
    scores.assign(tokens * tokens, -std::numeric_limits<float>::infinity());
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (std::size_t i = 0; i < tokens; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            // Compare the current query with the key at each visible position.
            float dot = 0.0f;
            for (std::size_t d = 0; d < head_dim; ++d) {
                dot += queries[i * head_dim + d] * keys[j * head_dim + d];
            }
            scores[i * tokens + j] = dot * scale;
        }
    }
    return scores;
}

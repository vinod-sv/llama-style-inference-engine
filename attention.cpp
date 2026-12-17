#include "attention.h"

#include <algorithm>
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

static void validate_square(const std::vector<float>& matrix, std::size_t tokens) {
    if (tokens > matrix.max_size() / std::max(tokens, std::size_t{1}) ||
        matrix.size() != tokens * tokens) {
        throw std::invalid_argument("Expected a square attention matrix matching the token count");
    }
}

std::vector<float> masked_softmax(std::vector<float> scores, std::size_t tokens) {
    validate_square(scores, tokens);
    for (auto row = scores.begin(); row != scores.end(); row += tokens) {
        const auto end = row + tokens;
        const float maximum = *std::max_element(row, end);
        float sum = 0.0f;
        for (auto score = row; score != end; ++score) {
            // The largest exponential is 1, and exp(-infinity) gives masked keys zero weight.
            *score = std::exp(*score - maximum);
            sum += *score;
        }
        for (auto weight = row; weight != end; ++weight) {
            *weight /= sum;
        }
    }
    return scores;
}

std::vector<float> weighted_sum_values(const std::vector<float>& weights,
                                       const std::vector<float>& values, std::size_t head_dim) {
    if (head_dim == 0 || values.size() % head_dim != 0) {
        throw std::invalid_argument("V must contain whole rows of head_dim features");
    }
    const auto tokens = values.size() / head_dim;
    validate_square(weights, tokens);
    std::vector<float> output(values.size(), 0.0f);
    for (std::size_t i = 0; i < tokens; ++i) {
        // O[i] is the sum of A[i,j] * V[j]. Future tokens have zero weight.
        for (std::size_t j = 0; j <= i; ++j) {
            const float weight = weights[i * tokens + j];
            for (std::size_t d = 0; d < head_dim; ++d) {
                output[i * head_dim + d] += weight * values[j * head_dim + d];
            }
        }
    }
    return output;
}

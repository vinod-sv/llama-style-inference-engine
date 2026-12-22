#include "attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

static std::size_t validate_queries_keys(const std::vector<float>& queries,
                                         const std::vector<float>& keys, std::size_t head_dim,
                                         std::size_t past_tokens = 0) {
    if (head_dim == 0 || queries.size() % head_dim != 0 || keys.size() % head_dim != 0 ||
        keys.size() < queries.size() || (keys.size() - queries.size()) / head_dim != past_tokens) {
        throw std::invalid_argument("K must have one row per cached token and new query");
    }
    return queries.size() / head_dim;
}

// Append Q[i] dot K[j] / sqrt(head_dim) for each visible key.
static void append_scores(const float* query, const float* keys, std::size_t visible,
                          std::size_t head_dim, float scale, std::vector<float>& scores) {
    for (std::size_t j = 0; j < visible; ++j) {
        float dot = 0.0f;
        for (std::size_t d = 0; d < head_dim; ++d) {
            dot += query[d] * keys[j * head_dim + d];
        }
        scores.push_back(dot * scale);
    }
}

std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          std::size_t head_dim) {
    const auto tokens = validate_queries_keys(queries, keys, head_dim);
    std::vector<float> scores;
    if (tokens > 0 && tokens > scores.max_size() / tokens) {
        throw std::length_error("Attention score matrix is too large");
    }
    scores.reserve(tokens * tokens);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (std::size_t i = 0; i < tokens; ++i) {
        append_scores(queries.data() + i * head_dim, keys.data(), i + 1, head_dim, scale, scores);
        // Future positions have zero weight after softmax.
        scores.insert(scores.end(), tokens - i - 1, -std::numeric_limits<float>::infinity());
    }
    return scores;
}

static void validate_square(const std::vector<float>& matrix, std::size_t tokens) {
    if (tokens > matrix.max_size() / std::max(tokens, std::size_t{1}) ||
        matrix.size() != tokens * tokens) {
        throw std::invalid_argument("Expected a square attention matrix matching the token count");
    }
}

static void softmax_row(float* row, std::size_t width) {
    const auto end = row + width;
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

std::vector<float> masked_softmax(std::vector<float> scores, std::size_t tokens) {
    validate_square(scores, tokens);
    for (std::size_t i = 0; i < tokens; ++i) {
        softmax_row(scores.data() + i * tokens, tokens);
    }
    return scores;
}

static void weighted_row(const float* weights, const float* values, std::size_t visible,
                         std::size_t head_dim, float* output) {
    // O[i] is the sum of A[i,j] * V[j]. Future tokens have zero weight.
    // Every query sees token 0, so initialize the accumulator with its contribution.
    for (std::size_t d = 0; d < head_dim; ++d) {
        output[d] = 0.0f + weights[0] * values[d];
    }
    for (std::size_t j = 1; j < visible; ++j) {
        const float weight = weights[j];
        for (std::size_t d = 0; d < head_dim; ++d) {
            output[d] += weight * values[j * head_dim + d];
        }
    }
}

std::vector<float> weighted_sum_values(const std::vector<float>& weights,
                                       const std::vector<float>& values, std::size_t head_dim) {
    if (head_dim == 0 || values.size() % head_dim != 0) {
        throw std::invalid_argument("V must contain whole rows of head_dim features");
    }
    const auto tokens = values.size() / head_dim;
    validate_square(weights, tokens);
    std::vector<float> output(values.size());
    for (std::size_t i = 0; i < tokens; ++i) {
        weighted_row(weights.data() + i * tokens, values.data(), i + 1, head_dim,
                     output.data() + i * head_dim);
    }
    return output;
}

void causal_attention_in_place(std::vector<float>& queries, const std::vector<float>& keys,
                               const std::vector<float>& values, std::size_t head_dim,
                               std::vector<float>& scores, std::size_t past_tokens) {
    const auto tokens = validate_queries_keys(queries, keys, head_dim, past_tokens);
    if (values.size() != keys.size()) {
        throw std::invalid_argument("V must have the same shape as K");
    }
    if (&queries == &keys || &queries == &values || &scores == &queries ||
        &scores == &keys || &scores == &values) {
        throw std::invalid_argument("Attention requires separate query and scratch buffers");
    }
    scores.reserve(keys.size() / head_dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (std::size_t i = 0; i < tokens; ++i) {
        auto* row = queries.data() + i * head_dim;
        scores.clear();
        // Query i sees the entire cache and the current chunk through row i.
        const auto visible = past_tokens + i + 1;
        append_scores(row, keys.data(), visible, head_dim, scale, scores);
        // Omitting masked keys is equivalent to adding exp(-infinity) = 0.
        softmax_row(scores.data(), visible);
        // No later query depends on Q[i], so its output can occupy the same row.
        weighted_row(scores.data(), values.data(), visible, head_dim, row);
    }
}

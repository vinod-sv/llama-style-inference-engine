#include "ops/attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

AttentionLayout::AttentionLayout(std::size_t hidden, std::size_t queries, std::size_t kv)
    : query_heads(queries), kv_heads(kv), head_dim(queries ? hidden / queries : 0) {
    if (!hidden || !queries || !kv || hidden % queries || queries % kv) {
        throw std::invalid_argument("Head counts must be positive and divide hidden and query widths evenly");
    }
}

static std::size_t validate_queries_keys(const std::vector<float>& queries,
                                         const std::vector<float>& keys, const AttentionLayout& layout,
                                         std::size_t past_tokens = 0) {
    const auto tokens = queries.size() / layout.query_width();
    const auto total = keys.size() / layout.kv_width();
    if (queries.size() % layout.query_width() || keys.size() % layout.kv_width() ||
        total < tokens || total - tokens != past_tokens) {
        throw std::invalid_argument("K must have one row per cached token and new query");
    }
    return tokens;
}

static std::size_t score_count(std::size_t tokens, std::size_t heads) {
    if (!heads || (tokens && tokens > std::vector<float>().max_size() / heads / tokens)) {
        throw std::length_error("Invalid attention score dimensions");
    }
    return tokens * heads * tokens;
}

// Append Q[i] dot K[j] / sqrt(head_dim) for each visible key.
static void append_scores(const float* query, const float* keys, std::size_t visible,
                          const AttentionLayout& layout, float scale, std::vector<float>& scores) {
    for (std::size_t j = 0; j < visible; ++j) {
        float dot = 0.0f;
        for (std::size_t d = 0; d < layout.head_dim; ++d) {
            dot += query[d] * keys[j * layout.kv_width() + d];
        }
        scores.push_back(dot * scale);
    }
}

std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          const AttentionLayout& layout) {
    const auto tokens = validate_queries_keys(queries, keys, layout);
    std::vector<float> scores;
    scores.reserve(score_count(tokens, layout.query_heads));
    const float scale = 1.0f / std::sqrt(static_cast<float>(layout.head_dim));
    for (std::size_t i = 0; i < tokens; ++i) {
        for (std::size_t h = 0; h < layout.query_heads; ++h) {
            const auto* query = queries.data() + i * layout.query_width() + h * layout.head_dim;
            append_scores(query, keys.data() + layout.kv_offset(h), i + 1, layout, scale, scores);
            // Future positions have zero weight after softmax.
            scores.insert(scores.end(), tokens - i - 1, -std::numeric_limits<float>::infinity());
        }
    }
    return scores;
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

std::vector<float> masked_softmax(std::vector<float> scores, std::size_t tokens, std::size_t heads) {
    if (scores.size() != score_count(tokens, heads)) {
        throw std::invalid_argument("Expected one square score matrix per query head");
    }
    for (std::size_t offset = 0; offset < scores.size(); offset += tokens) {
        softmax_row(scores.data() + offset, tokens);
    }
    return scores;
}

static void weighted_row(const float* weights, const float* values, std::size_t visible,
                         const AttentionLayout& layout, float* output) {
    // O[i] is the sum of A[i,j] * V[j]. Future tokens have zero weight.
    // Every query sees token 0, so initialize the accumulator with its contribution.
    for (std::size_t d = 0; d < layout.head_dim; ++d) {
        output[d] = 0.0f + weights[0] * values[d];
    }
    for (std::size_t j = 1; j < visible; ++j) {
        const float weight = weights[j];
        for (std::size_t d = 0; d < layout.head_dim; ++d) {
            output[d] += weight * values[j * layout.kv_width() + d];
        }
    }
}

std::vector<float> weighted_sum_values(const std::vector<float>& weights,
                                       const std::vector<float>& values, const AttentionLayout& layout) {
    const auto tokens = values.size() / layout.kv_width();
    if (values.size() % layout.kv_width() || weights.size() != score_count(tokens, layout.query_heads)) {
        throw std::invalid_argument("Attention weights and V must match the head layout");
    }
    std::vector<float> output;
    if (tokens > output.max_size() / layout.query_width()) {
        throw std::length_error("Attention output is too large");
    }
    output.resize(tokens * layout.query_width());
    for (std::size_t i = 0; i < tokens; ++i) {
        for (std::size_t h = 0; h < layout.query_heads; ++h) {
            const auto row = i * layout.query_heads + h;
            weighted_row(weights.data() + row * tokens, values.data() + layout.kv_offset(h),
                         i + 1, layout, output.data() + row * layout.head_dim);
        }
    }
    return output;
}

void causal_attention_in_place(std::vector<float>& queries, const std::vector<float>& keys,
                               const std::vector<float>& values, const AttentionLayout& layout,
                               std::vector<float>& scores, std::size_t past_tokens) {
    const auto tokens = validate_queries_keys(queries, keys, layout, past_tokens);
    if (values.size() != keys.size()) {
        throw std::invalid_argument("V must have the same shape as K");
    }
    if (&queries == &keys || &queries == &values || &scores == &queries ||
        &scores == &keys || &scores == &values) {
        throw std::invalid_argument("Attention requires separate query and scratch buffers");
    }
    scores.reserve(keys.size() / layout.kv_width());
    const float scale = 1.0f / std::sqrt(static_cast<float>(layout.head_dim));
    for (std::size_t i = 0; i < tokens; ++i) {
        const auto visible = past_tokens + i + 1;
        for (std::size_t h = 0; h < layout.query_heads; ++h) {
            auto* query = queries.data() + i * layout.query_width() + h * layout.head_dim;
            const auto offset = layout.kv_offset(h);
            scores.clear();
            append_scores(query, keys.data() + offset, visible, layout, scale, scores);
            // Normalize independently per query head, even when K and V are shared.
            softmax_row(scores.data(), visible);
            // Writing over this Q slice concatenates the outputs without a copy.
            weighted_row(scores.data(), values.data() + offset, visible, layout, query);
        }
    }
}

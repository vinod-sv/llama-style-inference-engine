#pragma once

#include <cstddef>
#include <vector>

// Each token stores consecutive heads. Q has query_heads slices, K and V have kv_heads.
struct AttentionLayout {
    AttentionLayout(std::size_t hidden_size, std::size_t query_heads, std::size_t kv_heads);

    const std::size_t query_heads;
    const std::size_t kv_heads;
    const std::size_t head_dim;
    std::size_t query_width() const { return query_heads * head_dim; }
    std::size_t kv_width() const { return kv_heads * head_dim; }

    // Consecutive groups of query heads share one KV slice. MHA uses groups of one.
    std::size_t kv_offset(std::size_t head) const {
        return (head / (query_heads / kv_heads)) * head_dim;
    }
};

// Scores and weights are [query token, query head, key token].
std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          const AttentionLayout& layout);

// Normalize each row of causal_attention_scores. Masked entries contain -infinity.
std::vector<float> masked_softmax(std::vector<float> scores, std::size_t tokens, std::size_t heads = 1);

// Concatenate the weighted value vectors in query head order.
std::vector<float> weighted_sum_values(const std::vector<float>& weights,
                                       const std::vector<float>& values, const AttentionLayout& layout);

// Replace each Q row with its attention output. Scratch scores need only one row.
// K and V contain past_tokens cached rows followed by one row per new query.
// Queries and scratch must be distinct from each other and from K and V.
void causal_attention_in_place(std::vector<float>& queries, const std::vector<float>& keys,
                               const std::vector<float>& values, const AttentionLayout& layout,
                               std::vector<float>& scores, std::size_t past_tokens = 0);

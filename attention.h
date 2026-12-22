#pragma once

#include <cstddef>
#include <vector>

// For one head, map Q and K [tokens, head_dim] to scores [query token, key token].
std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          std::size_t head_dim);

// Normalize each row of causal_attention_scores. Masked entries contain -infinity.
std::vector<float> masked_softmax(std::vector<float> scores, std::size_t tokens);

// Causal weights [tokens, tokens] times V [tokens, head_dim] gives [tokens, head_dim].
std::vector<float> weighted_sum_values(const std::vector<float>& weights,
                                       const std::vector<float>& values, std::size_t head_dim);

// Replace each Q row with its attention output. Scratch scores need only one row.
// K and V contain past_tokens cached rows followed by one row per new query.
// Queries and scratch must be distinct from each other and from K and V.
void causal_attention_in_place(std::vector<float>& queries, const std::vector<float>& keys,
                               const std::vector<float>& values, std::size_t head_dim,
                               std::vector<float>& scores, std::size_t past_tokens = 0);

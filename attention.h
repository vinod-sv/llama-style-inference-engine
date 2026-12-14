#pragma once

#include <cstddef>
#include <vector>

// For one head, map Q and K [tokens, head_dim] to scores [query token, key token].
std::vector<float> causal_attention_scores(const std::vector<float>& queries,
                                          const std::vector<float>& keys,
                                          std::size_t head_dim);

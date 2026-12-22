#pragma once

#include <cstddef>
#include <vector>

std::vector<float> lookup_embeddings(const std::vector<float>& table,
                                     std::size_t hidden_size,
                                     const std::vector<int>& token_ids);

// Reuse output storage distinct from the embedding table.
void lookup_embeddings(const std::vector<float>& table, std::size_t hidden_size,
                       const std::vector<int>& token_ids, std::vector<float>& output);

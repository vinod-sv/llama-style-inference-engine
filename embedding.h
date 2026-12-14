#pragma once

#include <cstddef>
#include <vector>

std::vector<float> lookup_embeddings(const std::vector<float>& table,
                                     std::size_t hidden_size,
                                     const std::vector<int>& token_ids);

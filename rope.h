#pragma once

#include <cstddef>
#include <vector>

// Rotate one head's Q and K rows in place. Row p is prompt position p.
void apply_rope(std::vector<float>& queries, std::vector<float>& keys,
                std::size_t head_dim, float rope_theta);

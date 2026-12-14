#pragma once

#include <cstddef>
#include <vector>

// Bias-free projection: input [tokens, in] times weight [out, in] transposed.
std::vector<float> linear(const std::vector<float>& input,
                          const std::vector<float>& weight, std::size_t input_width);

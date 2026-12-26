#pragma once

#include "ops/weight_matrix.h"

#include <cstddef>
#include <vector>

// Bias-free projection: input [tokens, in] times weight [out, in] transposed.
// Project rows [first_token, tokens) without copying the input slice.
std::vector<float> linear(const std::vector<float>& input,
                          const std::vector<float>& weight, std::size_t input_width,
                          std::size_t first_token = 0);

// Reuse output storage distinct from both input and weight.
void linear(const std::vector<float>& input, const std::vector<float>& weight,
            std::size_t input_width, std::size_t first_token, std::vector<float>& output);

std::vector<float> linear(const std::vector<float>& input, const WeightMatrix& weight,
                          std::size_t input_width, std::size_t first_token = 0);
void linear(const std::vector<float>& input, const WeightMatrix& weight,
            std::size_t input_width, std::size_t first_token, std::vector<float>& output);

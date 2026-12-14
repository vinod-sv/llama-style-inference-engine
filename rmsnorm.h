#pragma once

#include <vector>

// Input and output contain one row per token, with scale.size() features per row.
std::vector<float> rmsnorm(const std::vector<float>& input,
                           const std::vector<float>& scale, float epsilon);

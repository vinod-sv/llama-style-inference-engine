#pragma once

#include <vector>

// All RMSNorm layers use this model default unless a caller overrides it.
inline constexpr float kRmsNormEpsilon = 1e-5f;

// Input and output contain one row per token, with scale.size() features per row.
std::vector<float> rmsnorm(const std::vector<float>& input,
                           const std::vector<float>& scale, float epsilon = kRmsNormEpsilon);

// Output may overwrite input when no residual needs it. Scale must remain separate.
void rmsnorm(const std::vector<float>& input, const std::vector<float>& scale,
             float epsilon, std::vector<float>& output);

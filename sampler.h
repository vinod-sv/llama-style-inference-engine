#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

struct SamplingConfig {
    double temperature = 0.0;  // Zero selects greedy decoding.
    std::size_t top_k = 0;     // Zero keeps all tokens.
    double top_p = 1.0;
    std::uint32_t seed = 0;
};

// Reuse one sampler per sequence so the random stream advances across tokens.
class Sampler {
public:
    explicit Sampler(SamplingConfig config);
    std::size_t sample(const std::vector<float>& logits);
    std::vector<double> probabilities(const std::vector<float>& logits) const;

private:
    SamplingConfig config_;
    std::optional<std::mt19937> rng_;
};

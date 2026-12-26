#include "inference/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

Sampler::Sampler(SamplingConfig config) : config_(config) {
    if (!std::isfinite(config.temperature) || config.temperature < 0.0) {
        throw std::invalid_argument("Temperature must be finite and nonnegative");
    }
    if (!(config.top_p > 0.0 && config.top_p <= 1.0)) {
        throw std::invalid_argument("Top-p must be in (0, 1]");
    }
    if (config.temperature > 0.0) {
        rng_.emplace(config.seed);
    }
}

static std::size_t best_token(const std::vector<float>& logits) {
    if (logits.empty()) {
        throw std::invalid_argument("Expected a nonempty row of logits indexed by token ID");
    }
    std::size_t best = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::invalid_argument("Logits must be finite");
        }
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

std::vector<double> Sampler::probabilities(const std::vector<float>& logits) const {
    const std::size_t best = best_token(logits);
    std::vector<double> weights(logits.size(), 0.0);
    if (config_.temperature == 0.0) {
        weights[best] = 1.0;
        return weights;
    }

    // Positive temperature preserves rank. Break top-p ties by ascending token ID.
    std::vector<std::size_t> order(logits.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    if (config_.top_p < 1.0 || (config_.top_k && config_.top_k < order.size())) {
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return logits[a] > logits[b];
        });
    }
    if (config_.top_k && config_.top_k < order.size()) {
        auto count = config_.top_k;
        while (count < order.size() && logits[order[count]] == logits[order[count - 1]]) {
            ++count;
        }
        order.resize(count);
    }

    // Subtract the maximum before scaling so the largest weight is always exp(0).
    const double maximum = logits[best];
    double total = 0.0;
    for (auto id : order) {
        weights[id] = std::exp((logits[id] - maximum) / config_.temperature);
        total += weights[id];
    }
    if (config_.top_p < 1.0) {
        // Keep the smallest prefix reaching top_p of the surviving mass.
        const double target = config_.top_p * total;
        double retained = 0.0;
        for (auto id : order) {
            if (retained < target) retained += weights[id];
            else weights[id] = 0.0;
        }
        total = retained;
    }
    for (double& weight : weights) weight /= total;
    return weights;
}

std::size_t Sampler::sample(const std::vector<float>& logits) {
    if (!rng_) return best_token(logits);
    const auto probs = probabilities(logits);
    // Map one generator output to [0, 1) and find its interval in token ID order.
    const double draw = (*rng_)() / (std::mt19937::max() + 1.0);
    double cumulative = 0.0;
    std::size_t last = 0;
    for (std::size_t id = 0; id < probs.size(); ++id) {
        if (probs[id] > 0.0) last = id;
        cumulative += probs[id];
        if (draw < cumulative) return id;
    }
    return last;  // Rounding can leave the final sum slightly below one.
}

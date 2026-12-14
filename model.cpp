#include "model.h"

#include <cmath>
#include <stdexcept>

void Model::validate() const {
    const auto width = config.hidden_size;
    if (width == 0 || config.vocab_size == 0 || embed_tokens.size() % width != 0 ||
        embed_tokens.size() / width != config.vocab_size) {
        throw std::invalid_argument("Embedding shape must match vocab_size and hidden_size");
    }
    if (!std::isfinite(config.rms_norm_eps) || config.rms_norm_eps <= 0.0f) {
        throw std::invalid_argument("Model RMSNorm epsilon must be finite and positive");
    }
    if (layers.empty()) {
        throw std::invalid_argument("Expected at least one decoder layer");
    }
    for (const auto& layer : layers) {
        if (layer.pre_attention_rmsnorm_scale.size() != width) {
            throw std::invalid_argument("Pre-attention RMSNorm needs one scale per hidden feature");
        }
        // This decoder currently uses full-width query, key, and value vectors.
        for (const auto* weight : {&layer.q_proj, &layer.k_proj, &layer.v_proj}) {
            if (weight->size() % width != 0 || weight->size() / width != width) {
                throw std::invalid_argument("Expected a hidden_size by hidden_size projection");
            }
        }
    }
}

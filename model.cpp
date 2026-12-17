#include "model.h"
#include "attention.h"
#include "embedding.h"
#include "linear.h"
#include "rope.h"

#include <cmath>
#include <stdexcept>
#include <utility>

Model::Model(ModelConfig config, std::vector<float> embedding_weights,
             std::vector<DecoderLayerWeights> layers)
    : config_(config), embedding_weights_(std::move(embedding_weights)), layers_(std::move(layers)) {
    validate();
}

std::vector<float> Model::embed_tokens(const std::vector<int>& ids) const {
    return lookup_embeddings(embedding_weights_, hidden_size(), ids);
}

std::vector<float> Model::normalize_for_attention(const std::vector<float>& hidden, std::size_t layer) const {
    return rmsnorm(hidden, layers_.at(layer).pre_attention_rmsnorm_scale, config_.rms_norm_eps);
}

QueryKey Model::project_query_key(const std::vector<float>& normalized, const DecoderLayerWeights& weights) const {
    return {linear(normalized, weights.q_proj, hidden_size()), linear(normalized, weights.k_proj, hidden_size())};
}

QkvProjection Model::project_qkv(const std::vector<float>& hidden, std::size_t layer) const {
    const auto normalized = normalize_for_attention(hidden, layer);
    const auto& weights = layers_.at(layer);
    return {project_query_key(normalized, weights), linear(normalized, weights.v_proj, hidden_size())};
}

QueryKey Model::rotary_query_key(const std::vector<float>& hidden, std::size_t layer) const {
    const auto normalized = normalize_for_attention(hidden, layer);
    auto qk = project_query_key(normalized, layers_.at(layer));
    // In the single-head model, each head spans the full hidden width.
    apply_rope(qk.queries, qk.keys, hidden_size(), config_.rope_theta);
    return qk;
}

std::vector<float> Model::attention_scores(const std::vector<float>& hidden, std::size_t layer) const {
    const auto qk = rotary_query_key(hidden, layer);
    return causal_attention_scores(qk.queries, qk.keys, hidden_size());
}

std::vector<float> Model::attention_weights(const std::vector<float>& hidden, std::size_t layer) const {
    return masked_softmax(attention_scores(hidden, layer), hidden.size() / hidden_size());
}

std::vector<float> Model::attention_output(const std::vector<float>& hidden, std::size_t layer) const {
    auto projections = project_qkv(hidden, layer);
    // Rotate only Q and K. V carries the features mixed by the attention weights.
    auto& qk = projections.qk;
    apply_rope(qk.queries, qk.keys, hidden_size(), config_.rope_theta);
    const auto weights = masked_softmax(causal_attention_scores(qk.queries, qk.keys, hidden_size()),
                                        hidden.size() / hidden_size());
    return weighted_sum_values(weights, projections.values, hidden_size());
}

std::vector<float> Model::project_attention_output(const std::vector<float>& hidden, std::size_t layer) const {
    // Each token's weighted value row multiplies o_proj transposed to mix its features.
    return linear(attention_output(hidden, layer), layers_.at(layer).o_proj, hidden_size());
}

std::vector<float> Model::attention_residual(const std::vector<float>& hidden, std::size_t layer) const {
    auto output = project_attention_output(hidden, layer);
    // The skip connection adds each token's original features from before RMSNorm.
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] += hidden[i];
    }
    return output;
}

void Model::validate() const {
    const auto width = hidden_size();
    if (width == 0 || config_.vocab_size == 0 || embedding_weights_.size() % width != 0 ||
        embedding_weights_.size() / width != config_.vocab_size) {
        throw std::invalid_argument("Embedding shape must match vocab_size and hidden_size");
    }
    if (!std::isfinite(config_.rms_norm_eps) || config_.rms_norm_eps <= 0.0f) {
        throw std::invalid_argument("Model RMSNorm epsilon must be finite and positive");
    }
    if (layers_.empty()) {
        throw std::invalid_argument("Expected at least one decoder layer");
    }
    for (const auto& layer : layers_) {
        if (layer.pre_attention_rmsnorm_scale.size() != width) {
            throw std::invalid_argument("Pre-attention RMSNorm needs one scale per hidden feature");
        }
        // All four attention projections preserve the hidden width in this decoder.
        for (const auto* weight : {&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_proj}) {
            if (weight->size() % width != 0 || weight->size() / width != width) {
                throw std::invalid_argument("Expected a hidden_size by hidden_size projection");
            }
        }
    }
}

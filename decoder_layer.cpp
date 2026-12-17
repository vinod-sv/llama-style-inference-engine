#include "decoder_layer.h"
#include "attention.h"
#include "linear.h"
#include "rmsnorm.h"
#include "rope.h"

#include <cmath>
#include <stdexcept>
#include <utility>

DecoderLayer::DecoderLayer(DecoderLayerWeights weights, std::size_t hidden_size,
                           float rms_norm_eps, float rope_theta)
    : weights_(std::move(weights)), hidden_size_(hidden_size),
      rms_norm_eps_(rms_norm_eps), rope_theta_(rope_theta) {
    if (hidden_size_ == 0 || hidden_size_ % 2 != 0) {
        throw std::invalid_argument("Single-head RoPE needs a positive even hidden size");
    }
    if (!std::isfinite(rms_norm_eps_) || rms_norm_eps_ <= 0.0f) {
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    }
    if (!std::isfinite(rope_theta_) || rope_theta_ <= 0.0f) {
        throw std::invalid_argument("rope_theta must be finite and positive");
    }
    if (weights_.pre_attention_rmsnorm_scale.size() != hidden_size_) {
        throw std::invalid_argument("Pre-attention RMSNorm needs one scale per hidden feature");
    }
    if (weights_.post_attention_rmsnorm_scale.size() != hidden_size_) {
        throw std::invalid_argument("Post-attention RMSNorm needs one scale per hidden feature");
    }
    // All four attention projections preserve the hidden width in this decoder.
    for (const auto* weight : {&weights_.q_proj, &weights_.k_proj, &weights_.v_proj, &weights_.o_proj}) {
        if (weight->size() % hidden_size_ != 0 || weight->size() / hidden_size_ != hidden_size_) {
            throw std::invalid_argument("Expected a hidden_size by hidden_size projection");
        }
    }
}

std::vector<float> DecoderLayer::normalize_for_attention(const std::vector<float>& hidden) const {
    return rmsnorm(hidden, weights_.pre_attention_rmsnorm_scale, rms_norm_eps_);
}

QueryKey DecoderLayer::project_query_key(const std::vector<float>& normalized) const {
    return {linear(normalized, weights_.q_proj, hidden_size_), linear(normalized, weights_.k_proj, hidden_size_)};
}

QkvProjection DecoderLayer::project_qkv(const std::vector<float>& hidden) const {
    const auto normalized = normalize_for_attention(hidden);
    return {project_query_key(normalized), linear(normalized, weights_.v_proj, hidden_size_)};
}

QueryKey DecoderLayer::rotate_query_key(QueryKey qk) const {
    // In the single-head model, each head spans the full hidden width.
    apply_rope(qk.queries, qk.keys, hidden_size_, rope_theta_);
    return qk;
}

QueryKey DecoderLayer::rotary_query_key(const std::vector<float>& hidden) const {
    return rotate_query_key(project_query_key(normalize_for_attention(hidden)));
}

std::vector<float> DecoderLayer::scores_from_qk(QueryKey qk) const {
    const auto rotated = rotate_query_key(std::move(qk));
    return causal_attention_scores(rotated.queries, rotated.keys, hidden_size_);
}

std::vector<float> DecoderLayer::weights_from_qk(QueryKey qk) const {
    const auto tokens = qk.queries.size() / hidden_size_;
    return masked_softmax(scores_from_qk(std::move(qk)), tokens);
}

std::vector<float> DecoderLayer::attention_scores(const std::vector<float>& hidden) const {
    return scores_from_qk(project_query_key(normalize_for_attention(hidden)));
}

std::vector<float> DecoderLayer::attention_weights(const std::vector<float>& hidden) const {
    return weights_from_qk(project_query_key(normalize_for_attention(hidden)));
}

std::vector<float> DecoderLayer::attention_output(const std::vector<float>& hidden) const {
    auto projections = project_qkv(hidden);
    // Rotate only Q and K. V carries the features mixed by the attention weights.
    const auto weights = weights_from_qk(std::move(projections.qk));
    return weighted_sum_values(weights, projections.values, hidden_size_);
}

std::vector<float> DecoderLayer::project_attention_output(const std::vector<float>& hidden) const {
    // Each token's weighted value row multiplies o_proj transposed to mix its features.
    return linear(attention_output(hidden), weights_.o_proj, hidden_size_);
}

std::vector<float> DecoderLayer::attention_residual(const std::vector<float>& hidden) const {
    auto output = project_attention_output(hidden);
    // The skip connection adds each token's original features from before RMSNorm.
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] += hidden[i];
    }
    return output;
}

std::vector<float> DecoderLayer::normalize_for_ffn(const std::vector<float>& hidden) const {
    // Only the FFN input is normalized. The skip connection needs R in R + FFN(RMSNorm(R)).
    const auto residual = attention_residual(hidden);
    return rmsnorm(residual, weights_.post_attention_rmsnorm_scale, rms_norm_eps_);
}

std::vector<float> DecoderLayer::forward(const std::vector<float>& hidden) const {
    return attention_residual(hidden);
}

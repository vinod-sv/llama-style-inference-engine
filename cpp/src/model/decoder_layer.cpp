#include "model/decoder_layer.h"
#include "ops/attention.h"
#include "ops/linear.h"
#include "ops/rmsnorm.h"
#include "ops/rope.h"

#include <cmath>
#include <stdexcept>
#include <utility>

DecoderLayer::DecoderLayer(DecoderLayerWeights weights, std::size_t hidden_size,
                           std::size_t intermediate_size, float rms_norm_eps, float rope_theta,
                           std::size_t query_heads, std::size_t kv_heads)
    : weights_(std::move(weights)), hidden_size_(hidden_size),
      intermediate_size_(intermediate_size),
      rms_norm_eps_(rms_norm_eps), rope_theta_(rope_theta),
      layout_(hidden_size, query_heads, kv_heads) {
    if (layout_.head_dim % 2 != 0) {
        throw std::invalid_argument("RoPE requires an even head_dim");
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
    if (intermediate_size_ == 0) {
        throw std::invalid_argument("FFN intermediate size must be positive");
    }
    // Check [out, in] without multiplying dimensions that could overflow.
    const auto check_projection = [](const WeightMatrix& weight, std::size_t out, std::size_t in) {
        if (in % weight.block_size() || weight.size() % in != 0 || weight.size() / in != out) {
            throw std::invalid_argument("Projection shape does not match model dimensions");
        }
    };
    for (const auto* weight : {&weights_.q_proj, &weights_.o_proj}) {
        check_projection(*weight, hidden_size_, hidden_size_);
    }
    check_projection(weights_.k_proj, layout_.kv_width(), hidden_size_);
    check_projection(weights_.v_proj, layout_.kv_width(), hidden_size_);
    check_projection(weights_.gate_proj, intermediate_size_, hidden_size_);
    check_projection(weights_.up_proj, intermediate_size_, hidden_size_);
    check_projection(weights_.down_proj, hidden_size_, intermediate_size_);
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
    apply_rope(qk.queries, qk.keys, layout_, rope_theta_);
    return qk;
}

QueryKey DecoderLayer::rotary_query_key(const std::vector<float>& hidden) const {
    return rotate_query_key(project_query_key(normalize_for_attention(hidden)));
}

std::vector<float> DecoderLayer::scores_from_qk(QueryKey qk) const {
    const auto rotated = rotate_query_key(std::move(qk));
    return causal_attention_scores(rotated.queries, rotated.keys, layout_);
}

std::vector<float> DecoderLayer::weights_from_qk(QueryKey qk) const {
    const auto tokens = qk.queries.size() / hidden_size_;
    return masked_softmax(scores_from_qk(std::move(qk)), tokens, layout_.query_heads);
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
    return weighted_sum_values(weights, projections.values, layout_);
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
    return normalize_residual(attention_residual(hidden));
}

std::vector<float> DecoderLayer::normalize_residual(const std::vector<float>& residual) const {
    return rmsnorm(residual, weights_.post_attention_rmsnorm_scale, rms_norm_eps_);
}

std::vector<float> DecoderLayer::project_gate(const std::vector<float>& hidden) const {
    return linear(normalize_for_ffn(hidden), weights_.gate_proj, hidden_size_);
}

std::vector<float> DecoderLayer::project_up(const std::vector<float>& hidden) const {
    return linear(normalize_for_ffn(hidden), weights_.up_proj, hidden_size_);
}

static void apply_swiglu(std::vector<float>& gate, const std::vector<float>& up) {
    for (std::size_t i = 0; i < gate.size(); ++i) {
        // SiLU(x) = x * sigmoid(x). Keep the exponent nonpositive to avoid overflow.
        const float x = gate[i];
        const float e = std::exp(-std::abs(x));
        const float sigmoid = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
        gate[i] = (x * sigmoid) * up[i];
    }
}

std::vector<float> DecoderLayer::swiglu_from_normalized(const std::vector<float>& normalized) const {
    auto gate = linear(normalized, weights_.gate_proj, hidden_size_);
    const auto up = linear(normalized, weights_.up_proj, hidden_size_);
    apply_swiglu(gate, up);
    return gate;
}

std::vector<float> DecoderLayer::swiglu_output(const std::vector<float>& hidden) const {
    return swiglu_from_normalized(normalize_for_ffn(hidden));
}

std::vector<float> DecoderLayer::ffn_output(const std::vector<float>& hidden) const {
    return ffn_from_residual(attention_residual(hidden));
}

std::vector<float> DecoderLayer::ffn_from_residual(const std::vector<float>& residual) const {
    const auto activated = swiglu_from_normalized(normalize_residual(residual));
    return linear(activated, weights_.down_proj, intermediate_size_);
}

std::vector<float> DecoderLayer::forward(const std::vector<float>& hidden) const {
    // Keep the unnormalized R for the skip connection in R + FFN(RMSNorm(R)).
    auto residual = attention_residual(hidden);
    const auto update = ffn_from_residual(residual);
    for (std::size_t i = 0; i < residual.size(); ++i) {
        residual[i] += update[i];
    }
    return residual;
}

void DecoderLayer::forward_in_place(DecoderWorkspace& work, LayerKVCache* cache) const {
    auto& [hidden, normalized, queries, keys, values] = work;
    rmsnorm(hidden, weights_.pre_attention_rmsnorm_scale, rms_norm_eps_, normalized);
    linear(normalized, weights_.q_proj, hidden_size_, 0, queries);
    linear(normalized, weights_.k_proj, hidden_size_, 0, keys);
    linear(normalized, weights_.v_proj, hidden_size_, 0, values);
    // Position zero of this chunk follows the last cached token. Never rotate old keys again.
    const auto past = cache ? cache->keys.size() / layout_.kv_width() : 0;
    apply_rope(queries, keys, layout_, rope_theta_, past);
    if (cache) {
        cache->keys.insert(cache->keys.end(), keys.begin(), keys.end());
        cache->values.insert(cache->values.end(), values.begin(), values.end());
    }

    // Q becomes the weighted sum of V. The normalized input is free for score rows.
    causal_attention_in_place(queries, cache ? cache->keys : keys, cache ? cache->values : values,
                              layout_, normalized, past);
    auto& update = values;
    linear(queries, weights_.o_proj, hidden_size_, 0, update);
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] += update[i];
    }

    // Keep the residual R in hidden until we can add FFN(RMSNorm(R)).
    auto& gate = queries;
    auto& up = keys;
    rmsnorm(hidden, weights_.post_attention_rmsnorm_scale, rms_norm_eps_, normalized);
    linear(normalized, weights_.gate_proj, hidden_size_, 0, gate);
    linear(normalized, weights_.up_proj, hidden_size_, 0, up);
    apply_swiglu(gate, up);
    linear(gate, weights_.down_proj, intermediate_size_, 0, update);
    for (std::size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] += update[i];
    }
}

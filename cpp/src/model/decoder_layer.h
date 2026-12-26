#pragma once

#include "ops/attention.h"

#include <cstddef>
#include <vector>

struct DecoderLayerWeights {
    // Pre-attention RMSNorm uses one learned scale per hidden feature, shared across tokens.
    // Hugging Face stores this vector as model.layers.<index>.input_layernorm.weight.
    std::vector<float> pre_attention_rmsnorm_scale;
    // self_attn projection weights, stored one output feature per row.
    std::vector<float> q_proj;
    std::vector<float> k_proj;
    std::vector<float> v_proj;
    std::vector<float> o_proj;
    // post_attention_layernorm.weight scales the FFN input independently.
    std::vector<float> post_attention_rmsnorm_scale;
    // Gate and up expand each row to intermediate_size. Down restores hidden_size.
    std::vector<float> gate_proj;
    std::vector<float> up_proj;
    std::vector<float> down_proj;
};

struct QueryKey {
    std::vector<float> queries;
    std::vector<float> keys;
};

struct QkvProjection {
    QueryKey qk;
    std::vector<float> values;
};

// Cache rows store only kv_heads * head_dim features per token.
// Each layer retains its own rotated keys and unrotated values across decode steps.
struct LayerKVCache {
    std::vector<float> keys;
    std::vector<float> values;
};

// One workspace per inference call. Each layer updates hidden in place.
struct DecoderWorkspace {
    std::vector<float> hidden;
    std::vector<float> normalized;
    std::vector<float> queries;
    std::vector<float> keys;
    std::vector<float> values;
};

class DecoderLayer {
public:
    DecoderLayer(DecoderLayerWeights weights, std::size_t hidden_size, std::size_t intermediate_size,
                 float rms_norm_eps, float rope_theta, std::size_t query_heads = 1, std::size_t kv_heads = 1);

    // Each stage starts from the hidden rows entering this layer.
    std::vector<float> normalize_for_attention(const std::vector<float>& hidden) const;
    QkvProjection project_qkv(const std::vector<float>& hidden) const;
    QueryKey rotary_query_key(const std::vector<float>& hidden) const;
    std::vector<float> attention_scores(const std::vector<float>& hidden) const;
    std::vector<float> attention_weights(const std::vector<float>& hidden) const;
    std::vector<float> attention_output(const std::vector<float>& hidden) const;
    std::vector<float> project_attention_output(const std::vector<float>& hidden) const;
    std::vector<float> attention_residual(const std::vector<float>& hidden) const;
    std::vector<float> normalize_for_ffn(const std::vector<float>& hidden) const;
    std::vector<float> project_gate(const std::vector<float>& hidden) const;
    std::vector<float> project_up(const std::vector<float>& hidden) const;
    std::vector<float> swiglu_output(const std::vector<float>& hidden) const;
    std::vector<float> ffn_output(const std::vector<float>& hidden) const;
    std::vector<float> forward(const std::vector<float>& hidden) const;
    void forward_in_place(DecoderWorkspace& work, LayerKVCache* cache = nullptr) const;

private:
    std::vector<float> normalize_residual(const std::vector<float>& residual) const;
    std::vector<float> ffn_from_residual(const std::vector<float>& residual) const;
    std::vector<float> swiglu_from_normalized(const std::vector<float>& normalized) const;
    QueryKey project_query_key(const std::vector<float>& normalized) const;
    QueryKey rotate_query_key(QueryKey qk) const;
    std::vector<float> scores_from_qk(QueryKey qk) const;
    std::vector<float> weights_from_qk(QueryKey qk) const;

    DecoderLayerWeights weights_;
    std::size_t hidden_size_;
    std::size_t intermediate_size_;
    float rms_norm_eps_;
    float rope_theta_;
    AttentionLayout layout_;
};

#pragma once

#include "rmsnorm.h"

#include <cstddef>
#include <vector>

struct ModelConfig {
    std::size_t vocab_size;
    std::size_t hidden_size;
    float rms_norm_eps = kRmsNormEpsilon;
    float rope_theta = 10000.0f;
};

struct DecoderLayerWeights {
    // Pre-attention RMSNorm uses one learned scale per hidden feature, shared across tokens.
    // Hugging Face stores this vector as model.layers.<index>.input_layernorm.weight.
    std::vector<float> pre_attention_rmsnorm_scale;
    // self_attn projection weights, stored one output feature per row.
    std::vector<float> q_proj;
    std::vector<float> k_proj;
    std::vector<float> v_proj;
    std::vector<float> o_proj;
};

struct QueryKey {
    std::vector<float> queries;
    std::vector<float> keys;
};

struct QkvProjection {
    QueryKey qk;
    std::vector<float> values;
};

class Model {
public:
    // A loader supplies model.embed_tokens.weight and the weights for each layer.
    Model(ModelConfig config, std::vector<float> embedding_weights,
          std::vector<DecoderLayerWeights> layers);
    std::size_t hidden_size() const { return config_.hidden_size; }
    std::vector<float> embed_tokens(const std::vector<int>& ids) const;

    // Each stage starts from the hidden rows entering the selected decoder layer.
    std::vector<float> normalize_for_attention(const std::vector<float>& hidden, std::size_t layer) const;
    QkvProjection project_qkv(const std::vector<float>& hidden, std::size_t layer) const;
    QueryKey rotary_query_key(const std::vector<float>& hidden, std::size_t layer) const;
    std::vector<float> attention_scores(const std::vector<float>& hidden, std::size_t layer) const;
    std::vector<float> attention_weights(const std::vector<float>& hidden, std::size_t layer) const;
    std::vector<float> attention_output(const std::vector<float>& hidden, std::size_t layer) const;
    std::vector<float> project_attention_output(const std::vector<float>& hidden, std::size_t layer) const;
    std::vector<float> attention_residual(const std::vector<float>& hidden, std::size_t layer) const;

private:
    void validate() const;
    QueryKey project_query_key(const std::vector<float>& normalized, const DecoderLayerWeights& weights) const;
    ModelConfig config_;
    std::vector<float> embedding_weights_;
    std::vector<DecoderLayerWeights> layers_;
};

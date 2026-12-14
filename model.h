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
};

// A checkpoint loader can populate these buffers before running inference.
struct Model {
    ModelConfig config;
    // model.embed_tokens.weight: contiguous rows indexed by token ID.
    std::vector<float> embed_tokens;
    std::vector<DecoderLayerWeights> layers;

    void validate() const;
};

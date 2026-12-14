#pragma once

#include "rmsnorm.h"

#include <cstddef>
#include <vector>

struct ModelConfig {
    std::size_t vocab_size;
    std::size_t hidden_size;
    float rms_norm_eps = kRmsNormEpsilon;
};

struct DecoderLayerWeights {
    // model.layers.<index>.input_layernorm.weight: one scale per feature.
    std::vector<float> input_layernorm;
};

// A checkpoint loader can populate these buffers before running inference.
struct Model {
    ModelConfig config;
    // model.embed_tokens.weight: contiguous rows indexed by token ID.
    std::vector<float> embed_tokens;
    std::vector<DecoderLayerWeights> layers;

    void validate() const;
};

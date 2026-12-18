#pragma once

#include "decoder_layer.h"
#include "rmsnorm.h"

#include <cstddef>
#include <vector>

struct ModelConfig {
    std::size_t vocab_size;
    std::size_t hidden_size;
    std::size_t intermediate_size;
    float rms_norm_eps = kRmsNormEpsilon;
    float rope_theta = 10000.0f;
};

class Model {
public:
    // A loader supplies model.embed_tokens.weight, the decoder weights and model.norm.weight.
    Model(ModelConfig config, std::vector<float> embedding_weights,
          std::vector<DecoderLayerWeights> layers, std::vector<float> final_rmsnorm_scale);
    std::size_t hidden_size() const { return config_.hidden_size; }
    std::size_t intermediate_size() const { return config_.intermediate_size; }
    const DecoderLayer& layer(std::size_t index) const { return layers_.at(index); }
    std::vector<float> embed_tokens(const std::vector<int>& ids) const;

    // Keep the raw decoder output available before the final normalization.
    std::vector<float> forward(const std::vector<int>& ids) const;
    std::vector<float> final_rmsnorm(const std::vector<int>& ids) const;

private:
    ModelConfig config_;
    std::vector<float> embedding_weights_;
    std::vector<DecoderLayer> layers_;
    std::vector<float> final_rmsnorm_scale_;
};

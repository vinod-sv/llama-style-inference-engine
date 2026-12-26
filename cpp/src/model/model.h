#pragma once

#include "model/decoder_layer.h"
#include "ops/rmsnorm.h"
#include "inference/sampler.h"

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

struct ModelConfig {
    std::size_t vocab_size;
    std::size_t hidden_size;
    std::size_t intermediate_size;
    float rms_norm_eps = kRmsNormEpsilon;
    float rope_theta = 10000.0f;
    std::size_t num_hidden_layers = 1;
    std::size_t num_attention_heads = 1;
    std::size_t num_key_value_heads = 1;
    std::size_t max_position_embeddings = 0;  // No fixed limit for the demo.
    bool tie_word_embeddings = false;
    std::optional<int> bos_token_id;
    std::optional<int> pad_token_id;
    std::vector<int> eos_token_ids;

    std::size_t head_dim() const { return hidden_size / num_attention_heads; }
    static ModelConfig load(const std::string& path);
};

enum class CacheMode { Disabled, Enabled };

// One state per sequence. An empty cache selects full-prefix evaluation.
class DecodeState {
    friend class Model;
    DecoderWorkspace work;
    std::vector<LayerKVCache> cache;
};

class Model {
public:
    // Tied checkpoints can omit lm_head and use the embedding table for both directions.
    Model(ModelConfig config, WeightMatrix embedding_weights,
          std::vector<DecoderLayerWeights> layers, std::vector<float> final_rmsnorm_scale,
          WeightMatrix lm_head);
    std::size_t vocab_size() const { return config_.vocab_size; }
    std::size_t context_limit() const { return config_.max_position_embeddings; }
    std::size_t hidden_size() const { return config_.hidden_size; }
    std::size_t intermediate_size() const { return config_.intermediate_size; }
    const DecoderLayer& layer(std::size_t index) const { return layers_.at(index); }
    std::vector<float> embed_tokens(const std::vector<int>& ids) const;

    // Keep the raw decoder output available before the final normalization.
    std::vector<float> forward(const std::vector<int>& ids) const;
    std::vector<float> final_rmsnorm(const std::vector<int>& ids) const;
    std::vector<float> logits(const std::vector<int>& ids) const;
    std::size_t greedy_next_token(const std::vector<int>& ids) const;
    DecodeState start_sequence() const;
    // Pass only new IDs when caching. The returned row lasts until the next state update.
    const std::vector<float>& next_logits(const std::vector<int>& ids, DecodeState& state) const;
    // Append up to new_tokens predictions, including the first generated EOS.
    // A full context returns the prompt unchanged. An oversized prompt is rejected.
    std::vector<int> generate(std::vector<int> ids, std::size_t new_tokens,
                              CacheMode mode = CacheMode::Enabled, SamplingConfig sampling = {}) const;
    // Emit each new token, including EOS. Returning false stops before the next prediction.
    void generate_stream(std::vector<int> ids, std::size_t new_tokens, SamplingConfig sampling,
                         const std::function<bool(int, bool)>& emit) const;

private:
    friend class Conversation;
    struct GenerationTiming {
        std::chrono::steady_clock::time_point prefill_start, first_token, last_token;
    };
    GenerationTiming generate_into(std::vector<int>& ids, std::size_t new_tokens,
                                   SamplingConfig sampling, DecodeState& state,
                                   std::size_t processed,
                                   const std::function<bool(int, bool)>& emit = {}) const;
    const WeightMatrix& output_weights() const {
        return config_.tie_word_embeddings ? embedding_weights_ : lm_head_;
    }
    void forward_into(const std::vector<int>& ids, DecodeState& state) const;

    ModelConfig config_;
    WeightMatrix embedding_weights_;
    std::vector<DecoderLayer> layers_;
    std::vector<float> final_rmsnorm_scale_;
    WeightMatrix lm_head_;
};

#include "model/model.h"
#include "ops/embedding.h"
#include "ops/linear.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

Model::Model(ModelConfig config, WeightMatrix embedding_weights,
             std::vector<DecoderLayerWeights> layers, std::vector<float> final_rmsnorm_scale,
             WeightMatrix lm_head)
    : config_(config), embedding_weights_(std::move(embedding_weights)),
      final_rmsnorm_scale_(std::move(final_rmsnorm_scale)), lm_head_(std::move(lm_head)) {
    const auto width = hidden_size();
    // Check for one complete row per vocabulary entry without risking overflow in vocab_size * width.
    if (width == 0 || config_.vocab_size == 0 || width % embedding_weights_.block_size() ||
        embedding_weights_.size() % width != 0 ||
        embedding_weights_.size() / width != config_.vocab_size) {
        throw std::invalid_argument("Embedding shape must match vocab_size and hidden_size");
    }
    if (config_.tie_word_embeddings) {
        if (!lm_head_.empty() && lm_head_.dense() != embedding_weights_.dense()) {
            throw std::invalid_argument("Tied lm_head.weight must match model.embed_tokens.weight");
        }
        lm_head_ = WeightMatrix{};
    } else if (width % lm_head_.block_size() || lm_head_.size() != embedding_weights_.size()) {
        throw std::invalid_argument("LM head shape must match vocab_size and hidden_size");
    }
    if (final_rmsnorm_scale_.size() != width) {
        throw std::invalid_argument("Final RMSNorm needs one scale per hidden feature");
    }
    if (layers.empty() || layers.size() != config_.num_hidden_layers) {
        throw std::invalid_argument("Decoder layer count must match num_hidden_layers");
    }
    // The model owns the embedding table. Each decoder layer takes ownership of its own weights.
    layers_.reserve(layers.size());
    for (auto& weights : layers) {
        layers_.emplace_back(std::move(weights), width, config_.intermediate_size,
                             config_.rms_norm_eps, config_.rope_theta,
                             config_.num_attention_heads, config_.num_key_value_heads);
    }
}

std::vector<float> Model::embed_tokens(const std::vector<int>& ids) const {
    return lookup_embeddings(embedding_weights_, hidden_size(), ids);
}

void Model::forward_into(const std::vector<int>& ids, DecodeState& state) const {
    auto& cache = state.cache;
    if (!cache.empty() && cache.size() != layers_.size()) {
        throw std::invalid_argument("Expected one KV cache per layer");
    }
    lookup_embeddings(embedding_weights_, hidden_size(), ids, state.work.hidden);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        layers_[i].forward_in_place(state.work, cache.empty() ? nullptr : &cache[i]);
    }
}

std::vector<float> Model::forward(const std::vector<int>& ids) const {
    DecodeState state;
    forward_into(ids, state);
    return std::move(state.work.hidden);
}

std::vector<float> Model::final_rmsnorm(const std::vector<int>& ids) const {
    // Normalize each token's last FFN residual once before vocabulary projection.
    auto hidden = forward(ids);
    rmsnorm(hidden, final_rmsnorm_scale_, config_.rms_norm_eps, hidden);
    return hidden;
}

std::vector<float> Model::logits(const std::vector<int>& ids) const {
    // Each normalized row dotted with LM head row v scores token v as the next token.
    // [positions, hidden_size] @ [hidden_size, vocab_size] -> [positions, vocab_size].
    return linear(final_rmsnorm(ids), output_weights(), hidden_size());
}

static std::size_t argmax(const std::vector<float>& scores) {
    // Softmax preserves rank. The first maximum gives the lowest token ID on ties.
    return std::max_element(scores.begin(), scores.end()) - scores.begin();
}

std::size_t Model::greedy_next_token(const std::vector<int>& ids) const {
    DecodeState state;
    return argmax(next_logits(ids, state));
}

DecodeState Model::start_sequence() const {
    DecodeState state;
    state.cache.resize(layers_.size());
    return state;
}

const std::vector<float>& Model::next_logits(const std::vector<int>& ids, DecodeState& state) const {
    if (ids.empty()) {
        throw std::invalid_argument("Next-token selection needs a nonempty prompt");
    }
    // Only the last hidden row predicts the next token, so project it to [1, vocab_size].
    forward_into(ids, state);
    auto& work = state.work;
    rmsnorm(work.hidden, final_rmsnorm_scale_, config_.rms_norm_eps, work.hidden);
    auto& scores = work.values;
    linear(work.hidden, output_weights(), hidden_size(), ids.size() - 1, scores);
    return scores;
}

std::vector<int> Model::generate(std::vector<int> ids, std::size_t new_tokens, CacheMode mode,
                                 SamplingConfig sampling) const {
    // A standalone single prediction has no later step to reuse its K/V.
    auto state = mode == CacheMode::Enabled && new_tokens > 1 ? start_sequence() : DecodeState{};
    generate_into(ids, new_tokens, sampling, state, 0);
    return ids;
}

void Model::generate_stream(std::vector<int> ids, std::size_t new_tokens, SamplingConfig sampling,
                            const std::function<bool(int, bool)>& emit) const {
    if (!emit) throw std::invalid_argument("Streaming needs a token callback");
    auto state = new_tokens > 1 ? start_sequence() : DecodeState{};
    generate_into(ids, new_tokens, sampling, state, 0, emit);
}

Model::GenerationTiming Model::generate_into(std::vector<int>& ids, std::size_t new_tokens,
                                             SamplingConfig sampling, DecodeState& state,
                                             std::size_t processed,
                                             const std::function<bool(int, bool)>& emit) const {
    Sampler sampler(sampling);
    const auto limit = config_.max_position_embeddings;
    if (limit != 0) {
        if (ids.size() > limit) throw std::invalid_argument("Prompt exceeds the model context limit");
        // Bound the budget before adding lengths or reserving the KV cache.
        new_tokens = std::min(new_tokens, limit - ids.size());
    }
    if (new_tokens == 0) return {};
    if (ids.empty()) throw std::invalid_argument("Next-token selection needs a nonempty prompt");
    if (new_tokens > ids.max_size() - ids.size()) {
        throw std::length_error("Generated sequence is too large");
    }
    // The last prediction reads every token except the one it will append.
    const auto tokens = ids.size() + new_tokens - 1;
    const auto wider = std::max(hidden_size(), intermediate_size());
    const bool cached = !state.cache.empty();
    auto& work = state.work;
    if (tokens > work.hidden.max_size() / wider) {
        throw std::length_error("Decoder workspace is too large");
    }
    ids.reserve(tokens + 1);
    const auto rows = cached ? ids.size() - processed : tokens;
    work.hidden.reserve(rows * hidden_size());
    work.normalized.reserve(std::max(rows * hidden_size(), tokens));
    work.queries.reserve(rows * wider);
    work.keys.reserve(rows * wider);
    work.values.reserve(std::max(rows * hidden_size(), vocab_size()));
    std::vector<int> chunk;
    if (cached) {
        if (processed) chunk.assign(ids.begin() + processed, ids.end());
        else chunk.resize(1);
        const auto kv_width = config_.num_key_value_heads * config_.head_dim();
        for (auto& layer : state.cache) {
            layer.keys.reserve(tokens * kv_width);
            layer.values.reserve(tokens * kv_width);
        }
    }

    // Prefill the prompt once. Later queries attend to cached rows plus their own K/V.
    const auto& eos = config_.eos_token_ids;
    GenerationTiming timing{};
    timing.prefill_start = std::chrono::steady_clock::now();
    for (std::size_t step = 0; step < new_tokens; ++step) {
        const auto& input = cached && (processed || step > 0) ? chunk : ids;
        const auto next = sampler.sample(next_logits(input, state));
        if (next > std::numeric_limits<int>::max()) {
            throw std::overflow_error("Predicted token ID does not fit in an int");
        }
        ids.push_back(static_cast<int>(next));
        if (step == 0) timing.first_token = std::chrono::steady_clock::now();
        // Prior chat turns may already contain EOS. Only a new prediction ends this turn.
        const bool is_eos = std::find(eos.begin(), eos.end(), ids.back()) != eos.end();
        const bool cancelled = emit && !emit(ids.back(), is_eos);
        if (cancelled || is_eos || step + 1 == new_tokens) {
            timing.last_token = step == 0 ? timing.first_token : std::chrono::steady_clock::now();
            break;
        }
        if (cached) chunk.assign(1, ids.back());
    }
    return timing;
}

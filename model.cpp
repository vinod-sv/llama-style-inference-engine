#include "model.h"
#include "embedding.h"
#include "linear.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

Model::Model(ModelConfig config, std::vector<float> embedding_weights,
             std::vector<DecoderLayerWeights> layers, std::vector<float> final_rmsnorm_scale,
             std::vector<float> lm_head)
    : config_(config), embedding_weights_(std::move(embedding_weights)),
      final_rmsnorm_scale_(std::move(final_rmsnorm_scale)), lm_head_(std::move(lm_head)) {
    const auto width = hidden_size();
    // Check for one complete row per vocabulary entry without risking overflow in vocab_size * width.
    if (width == 0 || config_.vocab_size == 0 || embedding_weights_.size() % width != 0 ||
        embedding_weights_.size() / width != config_.vocab_size) {
        throw std::invalid_argument("Embedding shape must match vocab_size and hidden_size");
    }
    if (lm_head_.size() != embedding_weights_.size()) {
        throw std::invalid_argument("LM head shape must match vocab_size and hidden_size");
    }
    if (final_rmsnorm_scale_.size() != width) {
        throw std::invalid_argument("Final RMSNorm needs one scale per hidden feature");
    }
    if (layers.empty()) {
        throw std::invalid_argument("Expected at least one decoder layer");
    }
    // The model owns the embedding table. Each decoder layer takes ownership of its own weights.
    layers_.reserve(layers.size());
    for (auto& weights : layers) {
        layers_.emplace_back(std::move(weights), width, config_.intermediate_size,
                             config_.rms_norm_eps, config_.rope_theta);
    }
}

std::vector<float> Model::embed_tokens(const std::vector<int>& ids) const {
    return lookup_embeddings(embedding_weights_, hidden_size(), ids);
}

void Model::forward_into(const std::vector<int>& ids, DecoderWorkspace& work) const {
    lookup_embeddings(embedding_weights_, hidden_size(), ids, work.hidden);
    for (const auto& layer : layers_) {
        layer.forward_in_place(work);
    }
}

std::vector<float> Model::forward(const std::vector<int>& ids) const {
    DecoderWorkspace work;
    forward_into(ids, work);
    return std::move(work.hidden);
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
    return linear(final_rmsnorm(ids), lm_head_, hidden_size());
}

std::size_t Model::greedy_next_token(const std::vector<int>& ids) const {
    DecoderWorkspace work;
    return greedy_next_token(ids, work);
}

std::size_t Model::greedy_next_token(const std::vector<int>& ids, DecoderWorkspace& work) const {
    if (ids.empty()) {
        throw std::invalid_argument("Next-token selection needs a nonempty prompt");
    }
    // Only the last hidden row predicts the next token, so project it to [1, vocab_size].
    forward_into(ids, work);
    rmsnorm(work.hidden, final_rmsnorm_scale_, config_.rms_norm_eps, work.hidden);
    auto& scores = work.values;
    linear(work.hidden, lm_head_, hidden_size(), ids.size() - 1, scores);
    // Softmax preserves rank. The first maximum gives the lowest token ID on ties.
    return std::max_element(scores.begin(), scores.end()) - scores.begin();
}

std::vector<int> Model::generate(std::vector<int> ids, std::size_t new_tokens) const {
    if (new_tokens == 0) return ids;
    if (ids.empty()) throw std::invalid_argument("Next-token selection needs a nonempty prompt");
    if (new_tokens > ids.max_size() - ids.size()) {
        throw std::length_error("Generated sequence is too large");
    }
    // The last prediction reads every token except the one it will append.
    const auto tokens = ids.size() + new_tokens - 1;
    const auto wider = std::max(hidden_size(), intermediate_size());
    DecoderWorkspace work;
    if (tokens > work.hidden.max_size() / wider) {
        throw std::length_error("Decoder workspace is too large");
    }
    ids.reserve(tokens + 1);
    work.hidden.reserve(tokens * hidden_size());
    work.normalized.reserve(tokens * hidden_size());
    work.queries.reserve(tokens * wider);
    work.keys.reserve(tokens * wider);
    work.values.reserve(std::max(tokens * hidden_size(), vocab_size()));

    // Without a KV cache, each step recomputes the entire growing prefix.
    for (std::size_t step = 0; step < new_tokens; ++step) {
        const auto next = greedy_next_token(ids, work);
        if (next > std::numeric_limits<int>::max()) {
            throw std::overflow_error("Predicted token ID does not fit in an int");
        }
        ids.push_back(static_cast<int>(next));
    }
    return ids;
}
